"""Milestone 2 Benchmark: Dense Multi-Keyframe Aegis-4D vs Standard 3DGS vs Pose-Opt 3DGS."""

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


def _write_smoke_data(root: Path) -> tuple[Path, Path]:
    import numpy as np
    from PIL import Image
    from aegis_bev.math_se3 import canonical_cam_rdf_from_lidar_flu

    subt_root = root / "subt"
    kitti_root = root / "kitti"
    T_cl = canonical_cam_rdf_from_lidar_flu().matrix.numpy().astype(np.float32)
    K_cam = np.array([[160.0, 0.0, 96.0], [0.0, 160.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    for seq in ("Corridor01", "Floor01"):
        sdir = subt_root / seq
        sdir.mkdir(parents=True, exist_ok=True)
        for i in range(12):
            img = np.full((128, 192, 3), 60, dtype=np.uint8)
            img[30:95, 55:135] = np.array([210, 130, 85], dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=90)
            rng = np.random.default_rng(i)
            pts = np.zeros((768, 4), dtype=np.float32)
            pts[:, 0] = rng.uniform(3.0, 12.0, 768)
            pts[:, 1] = rng.uniform(-3.0, 3.0, 768)
            pts[:, 2] = rng.uniform(-0.8, 1.0, 768)
            pts[:, 3] = 0.5
            np.savez_compressed(
                sdir / f"frame_{i:06d}.npz",
                rgb_jpeg=np.frombuffer(buf.getvalue(), dtype=np.uint8),
                points_xyzi=pts,
                T_cam_from_lidar=T_cl,
                K_cam=K_cam,
            )

    sdir = kitti_root / "sequences" / "00"
    (sdir / "image_2").mkdir(parents=True, exist_ok=True)
    (sdir / "velodyne").mkdir(parents=True, exist_ok=True)
    P2 = "7.18856e+02 0.0 6.071928e+02 4.538225e+01 0.0 7.18856e+02 1.852157e+02 -1.130887e-01 0.0 0.0 1.0 3.779761e-03"
    Tr = "4.276802e-04 -9.999672e-01 -8.084491e-03 -1.198459e-02 -7.210626e-03 8.081198e-03 -9.999413e-01 -5.403984e-02 9.999738e-01 4.859485e-04 -7.206933e-03 -2.921968e-01"
    (sdir / "calib.txt").write_text(f"P2: {P2}\nTr: {Tr}\n", encoding="utf-8")
    for i in range(12):
        img = np.full((128, 192, 3), 70, dtype=np.uint8)
        img[30:95, 55:135] = np.array([190, 120, 70], dtype=np.uint8)
        Image.fromarray(img).save(sdir / "image_2" / f"{i:06d}.png")
        rng = np.random.default_rng(100 + i)
        pts = np.zeros((768, 4), dtype=np.float32)
        pts[:, 0] = rng.uniform(3.0, 18.0, 768)
        pts[:, 1] = rng.uniform(-5.0, 5.0, 768)
        pts[:, 2] = rng.uniform(-1.2, 1.2, 768)
        pts[:, 3] = 0.5
        pts.tofile(sdir / "velodyne" / f"{i:06d}.bin")
    return subt_root, kitti_root


def _save_3way_panel(
    out_path: Path,
    rgb_gt: "np.ndarray",
    rgb_std: "np.ndarray",
    rgb_sota: "np.ndarray",
    rgb_aegis: "np.ndarray",
    t_std: str,
    t_sota: str,
    t_aegis: str,
) -> None:
    import numpy as np
    from PIL import Image, ImageDraw

    h, w = rgb_gt.shape[:2]
    pad = 26
    sep = 6
    grid = np.full((h * 2 + pad * 2 + sep, w * 2 + sep, 3), 18, dtype=np.uint8)
    grid[pad : pad + h, 0:w] = rgb_std
    grid[pad : pad + h, w + sep :] = rgb_sota
    grid[pad * 2 + h + sep : pad * 2 + h * 2 + sep, 0:w] = rgb_aegis
    grid[pad * 2 + h + sep : pad * 2 + h * 2 + sep, w + sep :] = rgb_gt

    im = Image.fromarray(grid)
    dr = ImageDraw.Draw(im)
    dr.text((8, 6), t_std, fill=(255, 110, 110))
    dr.text((w + sep + 8, 6), t_sota, fill=(255, 200, 100))
    dr.text((8, pad + h + sep + 6), t_aegis, fill=(90, 255, 160))
    dr.text((w + sep + 8, pad + h + sep + 6), "Ground Truth Camera", fill=(110, 210, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)


def _se3_err(T_a, T_b) -> tuple[float, float]:
    import torch

    T_e = T_a @ torch.linalg.inv(T_b)
    tr = torch.clamp((torch.trace(T_e[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
    return float(torch.rad2deg(torch.acos(tr)).item()), float(torch.linalg.norm(T_e[:3, 3]).item())


def _run_domain_benchmark(
    name: str,
    samples: list[tuple],
    device,
    predictor,
    out_dir: Path,
    synthetic_depth: bool,
    train_steps: int,
    max_gaussians: int,
) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from aegis_bev.math_se3 import se3_exp
    from aegis_bev.splat_4d import (
        GaussianMap,
        SplatPoseRefiner,
        build_dense_multiframe_gaussians,
        compute_psnr,
        compute_ssim,
        export_gaussian_ply,
        observability_gated_paint,
        photometric_gate_select,
        render_gaussians,
        train_gaussian_map,
    )
    from aegis_bev.zero_shot import ZeroShotOutlineAligner, extract_camera_geometry, extract_lidar_features

    # Build dense multi-keyframe map on clean frames
    gmap_raw, T_wl_list = build_dense_multiframe_gaussians(
        samples, device=device, max_gaussians=max_gaussians, per_frame_cap=2000
    )
    gmap_dense = train_gaussian_map(
        gmap_raw, samples, T_wl_list, steps=train_steps, lr=0.03, render_hw=(128, 256), max_gaussians_render=4500
    )

    aligner_small = ZeroShotOutlineAligner(coarse_rot_deg=6.0, coarse_trans_m=0.15, coarse_samples=192, fine_steps=30)
    aligner_wide = ZeroShotOutlineAligner(coarse_rot_deg=14.0, coarse_trans_m=0.40, coarse_samples=256, fine_steps=35)
    refiner = SplatPoseRefiner(steps=25, lr=0.015, render_hw=(96, 192), max_gaussians_render=4500)

    def _eval_knock(tag: str, rot_deg: float, trans_m: float, aligner) -> dict:
        rng = np.random.default_rng(42)
        r_std, r_sota, r_aegis = [], [], []
        p_std, p_sota, p_aegis = [], [], []
        s_aegis, gate_acc = [], []
        eval_n = min(10, len(samples))

        for idx in range(eval_n):
            rgb_u8, pts_xyzi, K_cam, T_cl = samples[idx]
            T_wl = T_wl_list[idx]
            T_cw_gt = torch.from_numpy(T_cl).to(device).float() @ torch.linalg.inv(T_wl)
            K_t = torch.from_numpy(K_cam).to(device).float()

            inv_ov = torch.full(rgb_u8.shape[:2], 0.4, dtype=torch.float32) if synthetic_depth else None
            cam = extract_camera_geometry(rgb_u8, K_cam, device=device, inv_depth_override=inv_ov, predictor=predictor)
            lidar = extract_lidar_features(pts_xyzi, device=device, max_points=6144)

            d_trans = rng.uniform(-trans_m, trans_m, size=3).astype(np.float32)
            d_rot = np.radians(rng.uniform(-rot_deg, rot_deg, size=3)).astype(np.float32)
            T_knock_cl = se3_exp(torch.from_numpy(np.concatenate([d_trans, d_rot])).unsqueeze(0).to(device))[0] @ torch.from_numpy(T_cl).to(device).float()
            T_knock_cw = T_knock_cl @ torch.linalg.inv(T_wl)

            # 1. Standard 3DGS (no pose healing)
            rs_std, _ = _se3_err(T_knock_cw, T_cw_gt)
            tgt_full = torch.from_numpy(rgb_u8).to(device).float().permute(2, 0, 1) / 255.0
            tgt_r = F.interpolate(tgt_full.unsqueeze(0), size=(96, 192), mode="bilinear", align_corners=False)[0]
            with torch.no_grad():
                im_std, _, a_std = render_gaussians(gmap_dense, K_t, T_knock_cw, (96, 192), rgb_u8.shape[:2], max_gaussians_render=4500)
                m_std = (a_std > 0.25).float()
                ps_std = compute_psnr(im_std, tgt_r, m_std) if float(m_std.sum().item()) >= 32.0 else 0.0

            # 2. Pose-Opt 3DGS alone
            res_sota = refiner.refine(gmap_dense, rgb_u8, K_t, T_knock_cw, cam.grad_energy)
            rs_sota, _ = _se3_err(res_sota.T_locked, T_cw_gt)

            # 3. Aegis-4D: Stage 1 + Photometric Gate + Stage 2
            res_s1 = aligner.align(lidar, cam, K_t, T_knock_cl, img_hw=rgb_u8.shape[:2], seed=idx)
            T_s1_cw = res_s1.T_healed @ torch.linalg.inv(T_wl)
            T_seed, used_s1 = photometric_gate_select(
                gmap_dense, rgb_u8, K_t, T_knock_cw, T_s1_cw, render_hw=(96, 192), max_gaussians_render=4500
            )
            res_aegis = refiner.refine(gmap_dense, rgb_u8, K_t, T_seed, cam.grad_energy)
            rs_ae, _ = _se3_err(res_aegis.T_locked, T_cw_gt)

            r_std.append(rs_std)
            r_sota.append(rs_sota)
            r_aegis.append(rs_ae)
            p_std.append(ps_std)
            p_sota.append(res_sota.psnr_after)
            p_aegis.append(res_aegis.psnr_after)
            s_aegis.append(res_aegis.ssim_after)
            gate_acc.append(1.0 if used_s1 else 0.0)

            if idx == 0:
                with torch.no_grad():
                    rh, rw = 192, 384
                    gt_v = F.interpolate(tgt_full.unsqueeze(0), size=(rh, rw), mode="bilinear", align_corners=False)[0]
                    v_std, _, _ = render_gaussians(gmap_dense, K_t, T_knock_cw, (rh, rw), rgb_u8.shape[:2], max_gaussians_render=4500)
                    v_sota, _, _ = render_gaussians(gmap_dense, K_t, res_sota.T_locked, (rh, rw), rgb_u8.shape[:2], max_gaussians_render=4500)
                    v_ae, _, _ = render_gaussians(gmap_dense, K_t, res_aegis.T_locked, (rh, rw), rgb_u8.shape[:2], max_gaussians_render=4500)
                    to_u8 = lambda x: (x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                    _save_3way_panel(
                        out_dir / "visuals" / f"{name}_{tag}_3way.png",
                        to_u8(gt_v),
                        to_u8(v_std),
                        to_u8(v_sota),
                        to_u8(v_ae),
                        f"Standard 3DGS ({rs_std:.2f} deg | {ps_std:.1f} dB)",
                        f"Pose-Opt 3DGS ({rs_sota:.2f} deg | {res_sota.psnr_after:.1f} dB)",
                        f"Aegis-4D ({rs_ae:.2f} deg | {res_aegis.psnr_after:.1f} dB)",
                    )

        return {
            "standard_3dgs": {"rot_mean_deg": float(np.mean(r_std)), "psnr_mean_db": float(np.mean(p_std))},
            "pose_opt_3dgs": {"rot_mean_deg": float(np.mean(r_sota)), "psnr_mean_db": float(np.mean(p_sota))},
            "aegis_4d": {
                "rot_mean_deg": float(np.mean(r_aegis)),
                "rot_median_deg": float(np.median(r_aegis)),
                "psnr_mean_db": float(np.mean(p_aegis)),
                "ssim_mean": float(np.mean(s_aegis)),
                "stage1_gate_accept_rate": float(np.mean(gate_acc)),
            },
        }

    # Scenario C: Sequential Mid-Mission Knock + 5-Frame Blackout Burst (tests map corruption!)
    n_seq = min(12, len(samples))
    knock_xi = torch.tensor([[0.08, -0.05, 0.05, math.radians(4.5), math.radians(-5.0), math.radians(3.5)]], device=device)
    T_knock_delta = se3_exp(knock_xi)[0]

    def _clone_map(gm: GaussianMap) -> GaussianMap:
        return GaussianMap(gm.xyz.clone(), gm.rgb.clone(), gm.scale.clone(), gm.opacity.clone(), gm.paint_obs.clone())

    map_std = _clone_map(gmap_dense)
    map_ae = _clone_map(gmap_dense)
    blackout_drift_ae = []

    T_cur_ae_cl = torch.from_numpy(samples[0][3]).to(device).float()
    for t in range(n_seq):
        rgb_u8, pts_xyzi, K_cam, T_gt_cl = samples[t]
        T_wl = T_wl_list[t]
        T_gt_cl_t = torch.from_numpy(T_gt_cl).to(device).float()
        K_t = torch.from_numpy(K_cam).to(device).float()

        # Apply sudden physical knock at t=2
        if t == 2:
            T_cur_ae_cl = T_knock_delta @ T_gt_cl_t
        elif t < 2:
            T_cur_ae_cl = T_gt_cl_t.clone()

        # Inject 5-frame camera blackout/smoke at t=4..8
        is_blackout = 4 <= t <= 8
        live_rgb = np.zeros_like(rgb_u8) if is_blackout else rgb_u8
        inv_ov = torch.full(rgb_u8.shape[:2], 0.4, dtype=torch.float32) if (synthetic_depth and not is_blackout) else None
        cam = extract_camera_geometry(live_rgb, K_cam, device=device, inv_depth_override=inv_ov, predictor=predictor)
        lidar = extract_lidar_features(pts_xyzi, device=device, max_points=6144)

        # Standard 3DGS blindly paints live_rgb (including black fog!)
        T_std_cw = (T_knock_delta @ T_gt_cl_t if t >= 2 else T_gt_cl_t) @ torch.linalg.inv(T_wl)
        map_std, _ = observability_gated_paint(map_std, live_rgb, K_cam, T_std_cw.detach().cpu().numpy(), grad_energy=1.0, grad_thresh=0.0)

        # Aegis-4D: tracks & gates both pose and map painting
        res_s1 = aligner_small.align(lidar, cam, K_t, T_cur_ae_cl, img_hw=live_rgb.shape[:2], seed=t)
        T_cur_cw = T_cur_ae_cl @ torch.linalg.inv(T_wl)
        T_s1_cw = res_s1.T_healed @ torch.linalg.inv(T_wl)
        T_seed_cw, _ = photometric_gate_select(map_ae, live_rgb, K_t, T_cur_cw, T_s1_cw, render_hw=(96, 192)) if not is_blackout else (T_cur_cw, False)
        res_ae = refiner.refine(map_ae, live_rgb, K_t, T_seed_cw, cam.grad_energy)
        if is_blackout:
            d_r, _ = _se3_err(res_ae.T_locked, T_cur_cw)
            blackout_drift_ae.append(d_r)
        T_cur_ae_cl = (res_ae.T_locked @ T_wl).detach()
        map_ae, _ = observability_gated_paint(map_ae, live_rgb, K_cam, res_ae.T_locked.detach().cpu().numpy(), grad_energy=cam.grad_energy)

    # Evaluate final map quality on clean recovery frame (t = n_seq - 1)
    rgb_last, _, K_last, T_last_cl = samples[n_seq - 1]
    T_last_cw = torch.from_numpy(T_last_cl).to(device).float() @ torch.linalg.inv(T_wl_list[n_seq - 1])
    K_last_t = torch.from_numpy(K_last).to(device).float()
    tgt_last = F.interpolate(
        (torch.from_numpy(rgb_last).to(device).float().permute(2, 0, 1).unsqueeze(0) / 255.0),
        size=(128, 256),
        mode="bilinear",
        align_corners=False,
    )[0]
    with torch.no_grad():
        im_mstd, _, a_mstd = render_gaussians(map_std, K_last_t, T_last_cw, (128, 256), rgb_last.shape[:2], max_gaussians_render=4500)
        im_mae, _, a_mae = render_gaussians(map_ae, K_last_t, T_last_cw, (128, 256), rgb_last.shape[:2], max_gaussians_render=4500)
        psnr_map_std = compute_psnr(im_mstd, tgt_last, (a_mstd > 0.25).float())
        psnr_map_ae = compute_psnr(im_mae, tgt_last, (a_mae > 0.25).float())

    export_gaussian_ply(map_ae, out_dir / "splats" / f"{name}_dense_healed.ply")

    return {
        "gaussians": int(gmap_dense.xyz.shape[0]),
        "knock_5deg_10cm": _eval_knock("5deg", 5.0, 0.10, aligner_small),
        "knock_12deg_35cm": _eval_knock("12deg", 12.0, 0.35, aligner_wide),
        "sequential_knock_and_blackout_episode": {
            "aegis4d_blackout_drift_mean_deg": float(np.mean(blackout_drift_ae)) if blackout_drift_ae else 0.0,
            "post_blackout_map_psnr_standard_3dgs_db": psnr_map_std,
            "post_blackout_map_psnr_aegis4d_db": psnr_map_ae,
        },
    }


def main() -> int:
    _ensure_pkg()
    import numpy as np
    from PIL import Image
    import torch
    from aegis_bev.kitti.kitti_dataset import discover_kitti_sequences, parse_kitti_calib
    from aegis_bev.zero_shot import DepthAnythingV2Predictor

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/aegis4d_bench_out"))
    parser.add_argument("--seq-frames", type=int, default=15)
    parser.add_argument("--train-steps", type=int, default=120)
    parser.add_argument("--max-gaussians", type=int, default=20000)
    parser.add_argument("--smoke-dir", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    synthetic_depth = args.smoke_dir is not None

    if args.smoke_dir is not None:
        subt_root, kitti_root = _write_smoke_data(args.smoke_dir)
        predictor = None
    else:
        subt_root = next(p.parent for p in Path("/kaggle/input").rglob("Corridor01") if p.is_dir())
        kitti_root = Path("/kaggle/input")
        predictor = DepthAnythingV2Predictor(device=device)

    domains: dict[str, list] = {}
    for seq in ("Corridor01", "Floor01"):
        files = sorted((subt_root / seq).glob("*.npz"))[: args.seq_frames]
        seq_list = []
        for f in files:
            d = np.load(f)
            rgb = np.array(Image.open(io.BytesIO(d["rgb_jpeg"].tobytes())).convert("RGB"))
            seq_list.append((rgb, d["points_xyzi"].astype(np.float32), d["K_cam"].astype(np.float32), d["T_cam_from_lidar"].astype(np.float32)))
        domains[f"subt_{seq.lower()}"] = seq_list

    kitti_seqs = discover_kitti_sequences(kitti_root)
    calib_p, img_dir, velo_dir = kitti_seqs["00"]
    K_kitti, T_kitti = parse_kitti_calib(calib_p)
    kitti_list = []
    for img_p in sorted(img_dir.glob("*.png"))[: args.seq_frames]:
        velo_p = velo_dir / f"{img_p.stem}.bin"
        if not velo_p.exists():
            continue
        rgb = np.array(Image.open(img_p).convert("RGB"))
        pts = np.fromfile(velo_p, dtype=np.float32).reshape(-1, 4)
        kitti_list.append((rgb, pts, K_kitti, T_kitti))
    domains["kitti_seq00"] = kitti_list

    summary = {"device": str(device), "training_samples_used": 0, "domains": {}}
    for dname, samples in domains.items():
        summary["domains"][dname] = _run_domain_benchmark(
            dname, samples, device, predictor, args.out_dir, synthetic_depth, args.train_steps, args.max_gaussians
        )

    out_json = args.out_dir / "aegis4d_benchmark_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
