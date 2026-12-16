"""Closed-loop multi-scenario benchmark comparing Aegis-BEV v2 (6-DoF Lie EKF) vs. Ungated baseline."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import numpy as np
import torch

from ..subt_mrs.corruptions import PhysicalCorruptionCurriculum
from ..subt_mrs.dataset import SubtMrsShardDataset
from .lie_ekf import FixedDampingSE3Filter, SE3LieGroupEKF, compute_visual_grad_energy, se3_exp_np, se3_residual_deg_cm

SCENARIO_SPECS = (
    "knock_3deg_5cm",
    "knock_5deg_10cm",
    "sustained_smoke_and_blackout",
    "knock_then_blackout_then_clear",
    "mid_mission_knock_t10",
)


def _axis_angle_trans_twist(axis: list[float], deg: float, trans_m: list[float]) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    phi = math.radians(deg) * a
    rho = np.asarray(trans_m, dtype=np.float64)
    return np.concatenate([rho, phi])


@torch.no_grad()
def run_closed_loop_benchmark(
    ekf_model: torch.nn.Module,
    ungated_model: torch.nn.Module,
    test_shards_by_seq: dict[str, list[Path]],
    device: torch.device,
    out_dir: Path,
    num_steps: int = 30,
    num_trials_per_robot: int = 6,
    image_hw: tuple[int, int] = (480, 640),
) -> dict[str, dict[str, dict[str, float]]]:
    """Run closed-loop rollouts on real held-out test frames across 4 stress scenarios.

    Writes `ekf_vs_ungated_curves.csv` and `ekf_dof_covariance_trace.csv` into `out_dir`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ekf_model.eval()
    ungated_model.eval()

    axes = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]]
    tdirs = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]

    curve_rows: list[list[object]] = []
    cov_rows: list[list[object]] = []
    summary: dict[str, dict[str, dict[str, float]]] = {}

    datasets = {
        seq: SubtMrsShardDataset(shards, max_points=16384, image_hw=image_hw, curriculum=None, severity=0.0)
        for seq, shards in sorted(test_shards_by_seq.items())
        if len(shards) >= 2
    }

    for scenario in SCENARIO_SPECS:
        stats: dict[str, dict[int, list[float]]] = {
            "ekf_rot": {}, "ekf_trans": {}, "ungated_rot": {}, "ungated_trans": {},
            "ekf_occ_iou": {}, "ungated_occ_iou": {},
        }
        for seq, ds in datasets.items():
            eff_steps = min(num_steps, len(ds) - 1)
            n_trials = min(num_trials_per_robot, max(1, len(ds) - eff_steps))
            for trial in range(n_trials):
                start = int((len(ds) - eff_steps - 1) * trial / max(1, n_trials - 1)) if n_trials > 1 else 0
                ax = axes[trial % len(axes)]
                td = tdirs[trial % len(tdirs)]
                if scenario == "knock_5deg_10cm":
                    xi_err = _axis_angle_trans_twist(ax, 5.0, [0.10 * v for v in td])
                elif scenario in ("knock_3deg_5cm", "knock_then_blackout_then_clear"):
                    xi_err = _axis_angle_trans_twist(ax, 3.0, [0.05 * v for v in td])
                else:
                    xi_err = np.zeros(6, dtype=np.float64)

                s0 = ds[start]
                T_gt0 = s0["T_cam_from_lidar"].numpy().astype(np.float64)
                T_init = se3_exp_np(xi_err) @ T_gt0

                # Zero-oracle initialization: identical blind prior across every scenario
                filt_ekf = SE3LieGroupEKF(T_init)
                filt_ung = FixedDampingSE3Filter(T_init, alpha=0.25)

                for step in range(eff_steps + 1):
                    if scenario == "mid_mission_knock_t10" and step == 10:
                        K_mid = se3_exp_np(_axis_angle_trans_twist(ax, 4.0, [0.08 * v for v in td]))
                        filt_ekf.T = K_mid @ filt_ekf.T
                        filt_ung.T = K_mid @ filt_ung.T

                    sample = ds[start + step]
                    T_gt = sample["T_cam_from_lidar"].numpy().astype(np.float64)

                    er_e, et_e = se3_residual_deg_cm(filt_ekf.T, T_gt)
                    er_u, et_u = se3_residual_deg_cm(filt_ung.T, T_gt)
                    stats["ekf_rot"].setdefault(step, []).append(er_e)
                    stats["ekf_trans"].setdefault(step, []).append(et_e)
                    stats["ungated_rot"].setdefault(step, []).append(er_u)
                    stats["ungated_trans"].setdefault(step, []).append(et_u)

                    if step == eff_steps:
                        break

                    rgb = sample["rgb"].clone()
                    pts_in = sample["points_xyzi"]
                    mask_in = sample["point_valid_mask"]
                    gen = torch.Generator().manual_seed(7000 + trial * 100 + step)

                    if scenario == "sustained_smoke_and_blackout":
                        if 5 <= step < 15:
                            rgb = PhysicalCorruptionCurriculum.apply_mie_smoke_plume(rgb, generator=gen, optical_depth_peak=3.8)
                        elif 15 <= step < 25:
                            rgb.zero_()
                    elif scenario == "knock_then_blackout_then_clear":
                        if step < 15:
                            rgb.zero_()

                    rgb_dev = rgb.unsqueeze(0).to(device)
                    pts_dev = pts_in.unsqueeze(0).to(device)
                    mask_dev = mask_in.unsqueeze(0).to(device)
                    K_dev = sample["K_cam"].unsqueeze(0).to(device)

                    vis_g = compute_visual_grad_energy(rgb.numpy())

                    # 1) Aegis-BEV v2 forward + Lie-group EKF step
                    T_e_dev = torch.from_numpy(filt_ekf.T.astype(np.float32)).unsqueeze(0).to(device)
                    out_e = ekf_model(rgb_dev, pts_dev, mask_dev, T_e_dev, K_dev)
                    xi_e = out_e["pred_xi"][0].cpu().numpy()
                    lv_e = out_e["pred_xi_log_var"][0].cpu().numpy()
                    step_info = filt_ekf.step(xi_e, lv_e, visual_grad_energy=vis_g)

                    # 2) Ungated baseline forward + fixed-damping step
                    T_u_dev = torch.from_numpy(filt_ung.T.astype(np.float32)).unsqueeze(0).to(device)
                    out_u = ungated_model(rgb_dev, pts_dev, mask_dev, T_u_dev, K_dev)
                    xi_u = out_u["pred_xi"][0].cpu().numpy()
                    filt_ung.step(xi_u)

                    obs_m = sample["observed_mask"].to(device)
                    occ_gt = sample["occupancy"].to(device) > 0.5
                    pred_occ_e = (torch.sigmoid(out_e["occupancy_logits"][0, 0]) > 0.5) & obs_m
                    pred_occ_u = (torch.sigmoid(out_u["occupancy_logits"][0, 0]) > 0.5) & obs_m
                    gt_obs = occ_gt & obs_m
                    iou_e = float((pred_occ_e & gt_obs).sum().item()) / max(float((pred_occ_e | gt_obs).sum().item()), 1.0)
                    iou_u = float((pred_occ_u & gt_obs).sum().item()) / max(float((pred_occ_u | gt_obs).sum().item()), 1.0)
                    stats["ekf_occ_iou"].setdefault(step, []).append(iou_e)
                    stats["ungated_occ_iou"].setdefault(step, []).append(iou_u)

                    if trial == 0 and seq == sorted(datasets)[0]:
                        P_diag = step_info["P_diag"]
                        R_diag = step_info.get("R_diag", np.zeros(6))
                        K_diag = step_info["K_diag"]
                        cov_rows.append([
                            scenario, step,
                            round(er_e, 4), round(er_u, 4),
                            *[round(float(v), 6) for v in lv_e],
                            *[round(float(v), 5) for v in K_diag],
                            *[round(float(v), 6) for v in P_diag],
                            *[round(float(v), 6) for v in R_diag],
                        ])

        scen_summ: dict[str, dict[str, float]] = {}
        for s in sorted(stats["ekf_rot"]):
            er_l, et_l = stats["ekf_rot"][s], stats["ekf_trans"][s]
            ur_l, ut_l = stats["ungated_rot"][s], stats["ungated_trans"][s]
            eiou_l = stats["ekf_occ_iou"].get(s, stats["ekf_occ_iou"].get(s - 1, [0.0]))
            uiou_l = stats["ungated_occ_iou"].get(s, stats["ungated_occ_iou"].get(s - 1, [0.0]))
            curve_rows.append([
                scenario, s,
                round(float(np.mean(er_l)), 4), round(float(np.median(er_l)), 4),
                round(float(np.mean(et_l)), 4), round(float(np.median(et_l)), 4),
                round(float(np.mean(ur_l)), 4), round(float(np.median(ur_l)), 4),
                round(float(np.mean(ut_l)), 4), round(float(np.median(ut_l)), 4),
                round(float(np.mean(eiou_l)), 4), round(float(np.mean(uiou_l)), 4),
            ])
        first_s = min(stats["ekf_rot"])
        last_s = max(stats["ekf_rot"])
        peak_ekf_rot = max(float(np.mean(v)) for v in stats["ekf_rot"].values())
        peak_ung_rot = max(float(np.mean(v)) for v in stats["ungated_rot"].values())
        scen_summ["ekf_gated"] = {
            "init_rot_deg": round(float(np.mean(stats["ekf_rot"][first_s])), 4),
            "final_rot_deg": round(float(np.mean(stats["ekf_rot"][last_s])), 4),
            "final_trans_cm": round(float(np.mean(stats["ekf_trans"][last_s])), 4),
            "peak_rot_deg": round(peak_ekf_rot, 4),
        }
        scen_summ["ungated_lccnet"] = {
            "init_rot_deg": round(float(np.mean(stats["ungated_rot"][first_s])), 4),
            "final_rot_deg": round(float(np.mean(stats["ungated_rot"][last_s])), 4),
            "final_trans_cm": round(float(np.mean(stats["ungated_trans"][last_s])), 4),
            "peak_rot_deg": round(peak_ung_rot, 4),
        }
        summary[scenario] = scen_summ

    with open(out_dir / "ekf_vs_ungated_curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "scenario", "step",
            "ekf_rot_mean_deg", "ekf_rot_median_deg", "ekf_trans_mean_cm", "ekf_trans_median_cm",
            "ungated_rot_mean_deg", "ungated_rot_median_deg", "ungated_trans_mean_cm", "ungated_trans_median_cm",
            "ekf_occ_iou_mean", "ungated_occ_iou_mean",
        ])
        w.writerows(curve_rows)

    with open(out_dir / "ekf_dof_covariance_trace.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        dofs = ["tx", "ty", "tz", "rx", "ry", "rz"]
        w.writerow(
            ["scenario", "step", "ekf_rot_deg", "ungated_rot_deg"]
            + [f"log_var_{d}" for d in dofs]
            + [f"K_{d}" for d in dofs]
            + [f"P_{d}" for d in dofs]
            + [f"R_{d}" for d in dofs]
        )
        w.writerows(cov_rows)

    return summary
