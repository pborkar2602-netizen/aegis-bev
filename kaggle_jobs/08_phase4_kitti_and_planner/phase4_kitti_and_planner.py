"""Phase 4 Benchmark: SubT-MRS BEV A* Collision-Rate + KITTI Odometry vs CalibNet/LCCNet."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import sys
import time


def _ensure_pkg() -> None:
    if Path("/kaggle/input").exists():
        for p in Path("/kaggle/input").rglob("pyproject.toml"):
            py_root = str(p.parent / "python")
            if py_root not in sys.path:
                sys.path.insert(0, py_root)
            os.environ["PYTHONPATH"] = f"{py_root}:{os.environ.get('PYTHONPATH', '')}"
            return
    local_py = Path(__file__).resolve().parents[2] / "python"
    if local_py.exists() and str(local_py) not in sys.path:
        sys.path.insert(0, str(local_py))
        os.environ["PYTHONPATH"] = f"{local_py}:{os.environ.get('PYTHONPATH', '')}"


def _write_synthetic_smoke_data(root: Path) -> tuple[Path, Path]:
    import numpy as np
    from PIL import Image
    from aegis_bev.math_se3 import canonical_cam_rdf_from_lidar_flu

    subt_root = root / "subt"
    kitti_root = root / "kitti"
    T_cl = canonical_cam_rdf_from_lidar_flu().matrix.numpy().astype(np.float32)
    K_cam = np.array([[120.0, 0.0, 80.0], [0.0, 120.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    for s_idx, seq in enumerate(("Corridor01", "Floor01")):
        sdir = subt_root / seq
        sdir.mkdir(parents=True, exist_ok=True)
        for i in range(40):
            rng = np.random.default_rng(100 * s_idx + i)
            img = (rng.random((128, 160, 3)) * 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=85)
            pts = np.zeros((256, 4), dtype=np.float32)
            pts[:, 0] = rng.uniform(1.0, 18.0, 256)
            pts[:, 1] = rng.uniform(-8.0, 8.0, 256)
            pts[:, 2] = rng.uniform(-1.0, 1.2, 256)
            pts[:, 3] = rng.uniform(0.1, 1.0, 256)
            occ = np.zeros((256, 256), dtype=np.uint8)
            occ[160:170, 140:155] = 1
            trav = np.zeros((256, 256), dtype=np.uint8)
            trav[160:170, 140:155] = 2
            np.savez_compressed(
                sdir / f"frame_{i:06d}.npz",
                rgb_jpeg=np.frombuffer(buf.getvalue(), dtype=np.uint8),
                points_xyzi=pts,
                T_cam_from_lidar=T_cl,
                K_cam=K_cam,
                occupancy=occ,
                observed_mask=np.ones((256, 256), dtype=np.uint8),
                traversability=trav,
                elevation=np.zeros((256, 256), dtype=np.float16),
                elevation_mask=np.ones((256, 256), dtype=np.uint8),
            )

    for seq in ("00", "01"):
        sdir = kitti_root / "sequences" / seq
        (sdir / "image_2").mkdir(parents=True, exist_ok=True)
        (sdir / "velodyne").mkdir(parents=True, exist_ok=True)
        P2 = "7.18856e+02 0.0 6.071928e+02 4.538225e+01 0.0 7.18856e+02 1.852157e+02 -1.130887e-01 0.0 0.0 1.0 3.779761e-03"
        Tr = "4.276802e-04 -9.999672e-01 -8.084491e-03 -1.198459e-02 -7.210626e-03 8.081198e-03 -9.999413e-01 -5.403984e-02 9.999738e-01 4.859485e-04 -7.206933e-03 -2.921968e-01"
        (sdir / "calib.txt").write_text(f"P2: {P2}\nTr: {Tr}\n", encoding="utf-8")
        for i in range(8):
            rng = np.random.default_rng(500 + i)
            img = (rng.random((128, 256, 3)) * 255).astype(np.uint8)
            Image.fromarray(img).save(sdir / "image_2" / f"{i:06d}.png")
            pts = np.zeros((512, 4), dtype=np.float32)
            pts[:, 0] = rng.uniform(2.0, 24.0, 512)
            pts[:, 1] = rng.uniform(-12.0, 12.0, 512)
            pts[:, 2] = rng.uniform(-1.8, 1.5, 512)
            pts[:, 3] = rng.uniform(0.1, 1.0, 512)
            pts.tofile(sdir / "velodyne" / f"{i:06d}.bin")

    return subt_root, kitti_root


def run_astar_experiment(
    ekf_ckpt: Path | None,
    ung_ckpt: Path | None,
    shards_dir: Path | None,
    out_dir: Path,
    image_hw: tuple[int, int],
    max_frames_per_seq: int = 120,
) -> dict:
    import numpy as np
    import torch
    from aegis_bev.ekf_se3 import AegisBevV2Net, FixedDampingSE3Filter, SE3LieGroupEKF
    from aegis_bev.ekf_se3.lie_ekf import compute_visual_grad_energy
    from aegis_bev.models import AegisModelConfig
    from aegis_bev.planning import evaluate_bev_astar_safety, plan_bev_astar
    from aegis_bev.subt_mrs import PhysicalCorruptionCurriculum, SubtMrsShardDataset
    from aegis_bev.training import split_shards_per_sequence

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    shards = sorted((shards_dir if shards_dir and shards_dir.exists() else Path("/kaggle/input")).rglob("frame_*.npz"))
    split = split_shards_per_sequence(shards)

    ekf_m = AegisBevV2Net("ekf_gated", AegisModelConfig(fusion_mode="precision_gated")).to(device).eval()
    ung_m = AegisBevV2Net("ungated_lccnet", AegisModelConfig(fusion_mode="naive_concat")).to(device).eval()
    if ekf_ckpt and ekf_ckpt.exists():
        ekf_m.load_state_dict(torch.load(ekf_ckpt, map_location=device, weights_only=False)["model_state_dict"])
    if ung_ckpt and ung_ckpt.exists():
        ung_m.load_state_dict(torch.load(ung_ckpt, map_location=device, weights_only=False)["model_state_dict"])

    regimes = {
        "clean_calibrated": [],
        "uncalibrated_knock_4deg_8cm": [],
        "ungated_after_5steps": [],
        "ekf_gated_after_5steps": [],
        "ekf_gated_blackout_safe": [],
        "gt_oracle": [],
    }

    with torch.no_grad():
        for s_idx, (seq, s_paths) in enumerate(sorted(split.test.items())):
            ds = SubtMrsShardDataset(s_paths, max_points=16384, image_hw=image_hw, curriculum=None, severity=0.0)
            step_stride = max(1, (len(ds) - 6) // max_frames_per_seq)
            for idx in range(0, len(ds) - 6, step_stride):
                gen = torch.Generator().manual_seed(9000 + s_idx * 1000 + idx)
                s0 = ds[idx]
                T_gt0 = s0["T_cam_from_lidar"].numpy().astype(np.float64)
                T_knock, _ = PhysicalCorruptionCurriculum.inject_extrinsic_knock(
                    s0["T_cam_from_lidar"], max_rot_deg=4.0, max_trans_m=0.08, generator=gen
                )

                # 5-step closed-loop recovery for EKF vs Ungated
                f_ekf = SE3LieGroupEKF(T_knock.numpy().astype(np.float64))
                f_ung = FixedDampingSE3Filter(T_knock.numpy().astype(np.float64), alpha=0.25)
                for k in range(5):
                    sk = ds[idx + k]
                    rgb_k = sk["rgb"].unsqueeze(0).to(device)
                    pts_k = sk["points_xyzi"].unsqueeze(0).to(device)
                    msk_k = sk["point_valid_mask"].unsqueeze(0).to(device)
                    K_k = sk["K_cam"].unsqueeze(0).to(device)
                    oe = ekf_m(rgb_k, pts_k, msk_k, torch.from_numpy(f_ekf.T.astype(np.float32)).unsqueeze(0).to(device), K_k)
                    f_ekf.step(oe["pred_xi"][0].cpu().numpy(), oe["pred_xi_log_var"][0].cpu().numpy(), compute_visual_grad_energy(sk["rgb"].numpy()))
                    ou = ung_m(rgb_k, pts_k, msk_k, torch.from_numpy(f_ung.T.astype(np.float32)).unsqueeze(0).to(device), K_k)
                    f_ung.step(ou["pred_xi"][0].cpu().numpy())

                s_eval = ds[idx + 5]
                rgb_e = s_eval["rgb"].unsqueeze(0).to(device)
                pts_e = s_eval["points_xyzi"].unsqueeze(0).to(device)
                msk_e = s_eval["point_valid_mask"].unsqueeze(0).to(device)
                K_e = s_eval["K_cam"].unsqueeze(0).to(device)
                T_gt_e = s_eval["T_cam_from_lidar"].unsqueeze(0).to(device)
                T_uncal_e, _ = PhysicalCorruptionCurriculum.inject_extrinsic_knock(
                    s_eval["T_cam_from_lidar"], max_rot_deg=4.0, max_trans_m=0.08, generator=gen
                )
                gt_occ = s_eval["occupancy"].numpy()
                gt_obs = s_eval["observed_mask"].numpy().astype(np.float32)
                gt_trav = s_eval["traversability"].numpy()

                def _eval_pred(model, T_4x4, rgb_in=rgb_e):
                    out = model(rgb_in, pts_e, msk_e, T_4x4, K_e)
                    occ_p = torch.sigmoid(out["occupancy_logits"][0, 0]).cpu().numpy()
                    trav_c = torch.argmax(out["traversability_logits"][0], dim=0).cpu().numpy()
                    return plan_bev_astar(occ_p, trav_c, gt_occ, gt_obs)

                regimes["clean_calibrated"].append(_eval_pred(ekf_m, T_gt_e))
                regimes["uncalibrated_knock_4deg_8cm"].append(_eval_pred(ekf_m, T_uncal_e.unsqueeze(0).to(device)))
                regimes["ungated_after_5steps"].append(_eval_pred(ung_m, torch.from_numpy(f_ung.T.astype(np.float32)).unsqueeze(0).to(device)))
                regimes["ekf_gated_after_5steps"].append(_eval_pred(ekf_m, torch.from_numpy(f_ekf.T.astype(np.float32)).unsqueeze(0).to(device)))
                regimes["ekf_gated_blackout_safe"].append(_eval_pred(ekf_m, T_gt_e, rgb_in=torch.zeros_like(rgb_e)))
                regimes["gt_oracle"].append(plan_bev_astar(gt_occ, np.where(gt_trav == 255, 0, gt_trav), gt_occ, gt_obs))

    summary = {k: evaluate_bev_astar_safety(v) for k, v in regimes.items()}
    (out_dir / "astar_collision_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_kitti_benchmark(
    kitti_root: Path | None,
    out_dir: Path,
    epochs: int = 20,
    batch_size: int = 4,
    image_hw: tuple[int, int] = (256, 512),
    max_train_frames: int = 4000,
    max_test_frames: int = 1200,
) -> dict:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from aegis_bev.ekf_se3 import AegisBevV2Net, HeteroscedasticSE3Head, SE3LieGroupEKF
    from aegis_bev.kitti import KittiOdometryPairDataset, discover_kitti_sequences
    from aegis_bev.losses.multitask_loss import AegisMultiTaskLoss
    from aegis_bev.math_se3.lie import se3_exp, se3_inverse, se3_log
    from aegis_bev.models import AegisModelConfig

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seqs = discover_kitti_sequences(kitti_root)
    if not seqs:
        raise FileNotFoundError(f"No KITTI sequences found under {kitti_root or '/kaggle/input'}")

    test_dirs = [seqs["00"]] if "00" in seqs else [list(seqs.values())[0]]
    train_dirs = [d for k, d in sorted(seqs.items()) if k != "00"] or test_dirs

    cfg = AegisModelConfig(fusion_mode="precision_gated", pretrained_backbone=False)
    model = AegisBevV2Net("ekf_gated", cfg).to(device)
    # Replace SE(3) head bounds to cover full CalibNet/LCCNet +-20 deg, +-1.5 m range
    model.se3_head = HeteroscedasticSE3Head(channels=cfg.feat_channels, max_rot_rad=0.40, max_trans_m=1.60).to(device)

    weight_hits = list(Path("/kaggle/input").rglob("resnet18_imagenet.pth")) if Path("/kaggle/input").exists() else []
    if weight_hits:
        model.cam_backbone.load_state_dict(torch.load(weight_hits[0], map_location="cpu", weights_only=True), strict=False)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    for ep in range(epochs):
        sev = min(1.0, 0.25 + 0.75 * ((ep + 1) / max(1, epochs // 2)))
        ds_tr = KittiOdometryPairDataset(train_dirs, max_points=16384, image_hw=image_hw, max_rot_deg=20.0 * sev, max_trans_m=1.50 * sev, stride=max(1, 18000 // max_train_frames))
        if len(ds_tr) > max_train_frames:
            ds_tr = Subset(ds_tr, list(range(max_train_frames)))
        loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=2 if device.type == "cuda" else 0, pin_memory=(device.type == "cuda"))
        model.train()
        tot_l = 0.0
        steps = 0
        for b in loader:
            rgb = b["rgb"].to(device, non_blocking=True)
            pts = b["points_xyzi"].to(device, non_blocking=True)
            msk = b["point_valid_mask"].to(device, non_blocking=True)
            Tcl = b["T_cam_from_lidar"].to(device, non_blocking=True)
            K = b["K_cam"].to(device, non_blocking=True)
            xi_t = b["xi_target"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            out = model(rgb, pts, msk, Tcl, K)
            T_res = se3_exp(out["pred_xi"].float()) @ se3_inverse(se3_exp(xi_t.float()))
            xi_res = se3_log(T_res)
            l_t = torch.nn.functional.smooth_l1_loss(xi_res[:, :3], torch.zeros_like(xi_res[:, :3]), beta=0.01)
            l_r = torch.nn.functional.smooth_l1_loss(xi_res[:, 3:], torch.zeros_like(xi_res[:, 3:]), beta=0.003)
            lv = out["pred_xi_log_var"].float()
            r_sq = xi_res.detach() * xi_res.detach()
            nll = 0.5 * (torch.clamp(r_sq / torch.exp(lv), max=100.0) + (lv + 10.0)).mean()
            loss = 10.0 * l_t + 20.0 * l_r + 0.05 * nll
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot_l += float(loss.item())
            steps += 1
        sched.step()
        print(f"[KITTI EP {ep+1}/{epochs}] loss={tot_l/max(steps,1):.4f}", flush=True)

    # Evaluate on held-out KITTI Seq 00 under +-20 deg / +-1.5 m (5-iter EKF refinement) and +-5 deg / +-0.10 m
    model.eval()
    eval_results = {}
    for tag, r_deg, t_m, iters in [("kitti_20deg_1.5m_5iter", 20.0, 1.50, 5), ("kitti_5deg_0.1m_5iter", 5.0, 0.10, 5)]:
        ds_te = KittiOdometryPairDataset(test_dirs, max_points=16384, image_hw=image_hw, max_rot_deg=r_deg, max_trans_m=t_m, stride=max(1, 4541 // max_test_frames), deterministic_seed=42)
        if len(ds_te) > max_test_frames:
            ds_te = Subset(ds_te, list(range(max_test_frames)))
        t_errs, r_errs = [], []
        with torch.no_grad():
            for i in range(len(ds_te)):
                s = ds_te[i]
                T_gt = s["T_cam_from_lidar_gt"].numpy().astype(np.float64)
                ekf = SE3LieGroupEKF(s["T_cam_from_lidar"].numpy().astype(np.float64))
                ekf.reset_covariance_on_shock()
                rgb = s["rgb"].unsqueeze(0).to(device)
                pts = s["points_xyzi"].unsqueeze(0).to(device)
                msk = s["point_valid_mask"].unsqueeze(0).to(device)
                K = s["K_cam"].unsqueeze(0).to(device)
                for _ in range(iters):
                    Td = torch.from_numpy(ekf.T.astype(np.float32)).unsqueeze(0).to(device)
                    out = model(rgb, pts, msk, Td, K)
                    ekf.step(out["pred_xi"][0].cpu().numpy(), out["pred_xi_log_var"][0].cpu().numpy())
                T_err = T_gt @ np.linalg.inv(ekf.T)
                xi_err = se3_log(torch.from_numpy(T_err)).numpy()
                t_errs.append(np.abs(xi_err[:3]) * 100.0)
                r_errs.append(np.abs(np.degrees(xi_err[3:])))

        ta = np.asarray(t_errs)
        ra = np.asarray(r_errs)
        eval_results[tag] = {
            "num_frames": len(ds_te),
            "trans_abs_mean_cm": round(float(ta.mean()), 4),
            "trans_xyz_cm": [round(float(x), 4) for x in ta.mean(axis=0)],
            "rot_abs_mean_deg": round(float(ra.mean()), 4),
            "rot_rpy_deg": [round(float(x), 4) for x in ra.mean(axis=0)],
        }

    summary = {
        "train_sequences": sorted([k for k in seqs if k != "00"]),
        "test_sequence": "00" if "00" in seqs else list(seqs.keys())[0],
        "aegis_bev_v2_kitti": eval_results,
        "published_baselines_kitti_seq00": {
            "RegNet": {"trans_abs_mean_cm": 6.67, "rot_abs_mean_deg": 0.257, "source": "Schneider et al., IV 2017"},
            "CalibNet": {"trans_abs_mean_cm": 4.34, "rot_abs_mean_deg": 0.487, "source": "Iyer et al., IROS 2018"},
            "LCCNet_5iter": {"trans_abs_mean_cm": 0.297, "rot_abs_mean_deg": 0.017, "source": "Lv et al., CVPRW 2021"},
        },
    }
    (out_dir / "kitti_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    _ensure_pkg()
    parser = argparse.ArgumentParser(description="Phase 4: BEV A* Collision + KITTI Odometry Benchmark.")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/phase4_out"))
    parser.add_argument("--shards-dir", type=Path, default=None)
    parser.add_argument("--kitti-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--with-kitti", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.smoke_test:
        subt_s, kitti_s = _write_synthetic_smoke_data(args.out_dir / "_smoke")
        args.shards_dir = subt_s
        args.kitti_dir = kitti_s
        args.epochs = 1
        img_hw_subt = (128, 160)
        img_hw_kitti = (128, 256)
        max_astar, max_tr, max_te = 10, 4, 4
        ekf_ckpt = None
        ung_ckpt = None
    else:
        img_hw_subt = (480, 640)
        img_hw_kitti = (256, 512)
        max_astar, max_tr, max_te = 150, 4000, 1200
        ekf_hits = sorted(Path("/kaggle/input").rglob("ekf_gated_best.pt"), key=lambda p: ("aegis-bev-05" not in str(p), str(p)))
        ung_hits = sorted(Path("/kaggle/input").rglob("ungated_lccnet_best.pt"), key=lambda p: ("aegis-bev-05" not in str(p), str(p)))
        ekf_ckpt = ekf_hits[0] if ekf_hits else None
        ung_ckpt = ung_hits[0] if ung_hits else None

    astar = run_astar_experiment(ekf_ckpt, ung_ckpt, args.shards_dir, args.out_dir, img_hw_subt, max_frames_per_seq=max_astar)
    kitti = (
        run_kitti_benchmark(args.kitti_dir, args.out_dir, epochs=args.epochs, image_hw=img_hw_kitti, max_train_frames=max_tr, max_test_frames=max_te)
        if (args.smoke_test or args.with_kitti)
        else {"skipped": True, "note": "KITTI already evaluated in v4"}
    )
    done = {"elapsed_minutes": round((time.perf_counter() - t0) / 60.0, 2), "status": "complete", "astar": astar, "kitti": kitti}
    (args.out_dir / "phase4_kitti_astar_done.json").write_text(json.dumps(done, indent=2), encoding="utf-8")
    print("[PHASE4 DONE]", json.dumps({"elapsed_minutes": done["elapsed_minutes"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
