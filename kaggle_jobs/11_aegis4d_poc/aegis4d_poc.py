"""Milestone 1 of Aegis-4D: 2-Stage Coarse-to-3DGS Synergy + Decoupled Axis Lock."""

from __future__ import annotations

import argparse
import io
import json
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
    K_cam = np.array([[180.0, 0.0, 96.0], [0.0, 180.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    for seq in ("Corridor01", "Floor01"):
        sdir = subt_root / seq
        sdir.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            img = np.full((128, 192, 3), 60, dtype=np.uint8)
            img[30:95, 60:130] = np.array([210, 130, 85], dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=90)
            rng = np.random.default_rng(i)
            pts = np.zeros((1024, 4), dtype=np.float32)
            pts[:, 0] = rng.uniform(3.0, 14.0, 1024)
            pts[:, 1] = rng.uniform(-3.0, 3.0, 1024)
            pts[:, 2] = rng.uniform(-0.8, 1.0, 1024)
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
    for i in range(3):
        img = np.full((128, 192, 3), 70, dtype=np.uint8)
        img[30:95, 60:130] = np.array([190, 120, 70], dtype=np.uint8)
        Image.fromarray(img).save(sdir / "image_2" / f"{i:06d}.png")
        rng = np.random.default_rng(100 + i)
        pts = np.zeros((1024, 4), dtype=np.float32)
        pts[:, 0] = rng.uniform(3.0, 20.0, 1024)
        pts[:, 1] = rng.uniform(-5.0, 5.0, 1024)
        pts[:, 2] = rng.uniform(-1.2, 1.2, 1024)
        pts[:, 3] = 0.5
        pts.tofile(sdir / "velodyne" / f"{i:06d}.bin")
    return subt_root, kitti_root


def _save_splat_panel(
    out_path: Path,
    rgb_gt: np.ndarray,
    rgb_sota: np.ndarray,
    rgb_aegis: np.ndarray,
    t_sota: str,
    t_aegis: str,
) -> None:
    import numpy as np
    from PIL import Image, ImageDraw

    h, w = rgb_gt.shape[:2]
    pad = 28
    sep = 6
    grid = np.full((h + pad, w * 3 + sep * 2, 3), 18, dtype=np.uint8)
    grid[pad:, 0:w] = rgb_sota
    grid[pad:, w + sep : 2 * w + sep] = rgb_aegis
    grid[pad:, 2 * w + 2 * sep :] = rgb_gt
    im = Image.fromarray(grid)
    dr = ImageDraw.Draw(im)
    dr.text((8, 6), t_sota, fill=(255, 110, 110))
    dr.text((w + sep + 8, 6), t_aegis, fill=(90, 255, 160))
    dr.text((2 * w + 2 * sep + 8, 6), "Reference Camera Frame", fill=(110, 210, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)


def _eval_aegis4d_domain(
    name: str,
    samples: list[tuple],
    aligner,
    refiner,
    predictor,
    device,
    rot_deg: float,
    trans_m: float,
    out_dir: Path,
    synthetic_depth: bool = False,
) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from aegis_bev.math_se3 import se3_exp
    from aegis_bev.splat_4d import (
        build_lidar_gaussian_map,
        export_gaussian_ply,
        observability_gated_paint,
        render_gaussians,
    )
    from aegis_bev.zero_shot import extract_camera_geometry, extract_lidar_features

    def _se3_err(T_a: torch.Tensor, T_b: torch.Tensor) -> tuple[float, float]:
        T_e = T_a @ torch.linalg.inv(T_b)
        tr = torch.clamp((torch.trace(T_e[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
        return float(torch.rad2deg(torch.acos(tr)).item()), float(torch.linalg.norm(T_e[:3, 3]).item())

    rng = np.random.default_rng(42)
    r_bef, t_bef = [], []
    r_sota, t_sota, psnr_sota, ssim_sota = [], [], [], []
    r_s1, t_s1 = [], []
    r_s2, t_s2, psnr_s2, ssim_s2 = [], [], [], []
    locked_counts = []
    t_ms_list = []

    for idx, (rgb_u8, pts_xyzi, K_cam, T_gt) in enumerate(samples):
        inv_ov = torch.full(rgb_u8.shape[:2], 0.4, dtype=torch.float32) if synthetic_depth else None
        cam = extract_camera_geometry(rgb_u8, K_cam, device=device, inv_depth_override=inv_ov, predictor=predictor)
        lidar = extract_lidar_features(pts_xyzi, device=device, max_points=6144)
        gmap = build_lidar_gaussian_map(rgb_u8, pts_xyzi, K_cam, T_gt, device=device, max_gaussians=3500)

        d_trans = rng.uniform(-trans_m, trans_m, size=3).astype(np.float32)
        d_rot = np.radians(rng.uniform(-rot_deg, rot_deg, size=3)).astype(np.float32)
        xi_k = torch.from_numpy(np.concatenate([d_trans, d_rot])).unsqueeze(0).to(device)
        T_gt_t = torch.from_numpy(T_gt).to(device).float()
        K_t = torch.from_numpy(K_cam).to(device).float()
        T_knock = se3_exp(xi_k)[0] @ T_gt_t

        rb, tb = _se3_err(T_knock, T_gt_t)
        r_bef.append(rb)
        t_bef.append(tb * 100.0)

        # Baseline: Pose-Optimizing 3DGS alone (directly on knock, no Stage 1)
        res_sota = refiner.refine(gmap, rgb_u8, K_t, T_knock, cam.grad_energy)
        rs, ts = _se3_err(res_sota.T_locked, T_gt_t)
        r_sota.append(rs)
        t_sota.append(ts * 100.0)
        psnr_sota.append(res_sota.psnr_after)
        ssim_sota.append(res_sota.ssim_after)

        # Aegis-4D: Stage 1 (Zero-Shot Foundation + Decoupled Axis Lock) -> Stage 2 (3DGS Sub-pixel Lock)
        t0 = time.perf_counter()
        res_s1 = aligner.align(lidar, cam, K_t, T_knock, img_hw=rgb_u8.shape[:2], seed=idx)
        res_s2 = refiner.refine(gmap, rgb_u8, K_t, res_s1.T_healed, cam.grad_energy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_ms_list.append((time.perf_counter() - t0) * 1000.0)

        r1, t1 = _se3_err(res_s1.T_healed, T_gt_t)
        r2, t2 = _se3_err(res_s2.T_locked, T_gt_t)
        r_s1.append(r1)
        t_s1.append(t1 * 100.0)
        r_s2.append(r2)
        t_s2.append(t2 * 100.0)
        psnr_s2.append(res_s2.psnr_after)
        ssim_s2.append(res_s2.ssim_after)
        locked_counts.append(len(res_s1.locked_axes))

        if idx == 0:
            export_gaussian_ply(gmap, out_dir / "splats" / f"{name}_healed.ply")
            with torch.no_grad():
                rh, rw = 192, 384
                im_sota, _, _ = render_gaussians(gmap, K_t, res_sota.T_locked, (rh, rw), rgb_u8.shape[:2])
                im_aegis, _, _ = render_gaussians(gmap, K_t, res_s2.T_locked, (rh, rw), rgb_u8.shape[:2])
                gt_res = F.interpolate(
                    torch.from_numpy(rgb_u8).to(device).float().permute(2, 0, 1).unsqueeze(0) / 255.0,
                    size=(rh, rw),
                    mode="bilinear",
                    align_corners=False,
                )[0]
                to_u8 = lambda x: (x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                _save_splat_panel(
                    out_dir / "visuals" / f"{name}_3dgs_compare.png",
                    to_u8(gt_res),
                    to_u8(im_sota),
                    to_u8(im_aegis),
                    f"Pose-Opt 3DGS ({rs:.2f} deg | {res_sota.psnr_after:.1f} dB)",
                    f"Aegis-4D ({r2:.2f} deg | {res_s2.psnr_after:.1f} dB)",
                )
            # Verify blackout paint gate on first frame
            gmap_dark, did_paint = observability_gated_paint(
                gmap, np.zeros_like(rgb_u8), K_cam, T_gt, grad_energy=1e-6
            )
            assert not did_paint and torch.allclose(gmap_dark.rgb, gmap.rgb)

    return {
        "frames": len(samples),
        "before_rot_mean_deg": float(np.mean(r_bef)),
        "before_trans_mean_cm": float(np.mean(t_bef)),
        "pose_opt_3dgs_only": {
            "rot_mean_deg": float(np.mean(r_sota)),
            "trans_mean_cm": float(np.mean(t_sota)),
            "psnr_mean_db": float(np.mean(psnr_sota)),
            "ssim_mean": float(np.mean(ssim_sota)),
        },
        "aegis4d_stage1_only": {
            "rot_mean_deg": float(np.mean(r_s1)),
            "trans_mean_cm": float(np.mean(t_s1)),
            "mean_locked_knobs": float(np.mean(locked_counts)),
        },
        "aegis4d_full_2stage": {
            "rot_mean_deg": float(np.mean(r_s2)),
            "rot_median_deg": float(np.median(r_s2)),
            "trans_mean_cm": float(np.mean(t_s2)),
            "trans_median_cm": float(np.median(t_s2)),
            "psnr_mean_db": float(np.mean(psnr_s2)),
            "ssim_mean": float(np.mean(ssim_s2)),
            "total_ms_mean": float(np.mean(t_ms_list)),
        },
    }


def main() -> int:
    _ensure_pkg()
    import numpy as np
    from PIL import Image
    import torch
    from aegis_bev.kitti.kitti_dataset import discover_kitti_sequences, parse_kitti_calib
    from aegis_bev.splat_4d import SplatPoseRefiner
    from aegis_bev.zero_shot import DepthAnythingV2Predictor, ZeroShotOutlineAligner

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/aegis4d_out"))
    parser.add_argument("--max-frames", type=int, default=15)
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

    subt_samples: dict[str, list] = {}
    for seq in ("Corridor01", "Floor01"):
        files = sorted((subt_root / seq).glob("*.npz"))
        step = max(1, len(files) // args.max_frames)
        seq_list = []
        for f in files[::step][: args.max_frames]:
            d = np.load(f)
            rgb = np.array(Image.open(io.BytesIO(d["rgb_jpeg"].tobytes())).convert("RGB"))
            seq_list.append((rgb, d["points_xyzi"].astype(np.float32), d["K_cam"].astype(np.float32), d["T_cam_from_lidar"].astype(np.float32)))
        subt_samples[seq] = seq_list

    kitti_seqs = discover_kitti_sequences(kitti_root)
    calib_p, img_dir, velo_dir = kitti_seqs["00"]
    K_kitti, T_kitti = parse_kitti_calib(calib_p)
    imgs = sorted(img_dir.glob("*.png"))
    step = max(1, len(imgs) // args.max_frames)
    kitti_list = []
    for img_p in imgs[::step][: args.max_frames]:
        velo_p = velo_dir / f"{img_p.stem}.bin"
        if not velo_p.exists():
            continue
        rgb = np.array(Image.open(img_p).convert("RGB"))
        pts = np.fromfile(velo_p, dtype=np.float32).reshape(-1, 4)
        kitti_list.append((rgb, pts, K_kitti, T_kitti))

    aligner_small = ZeroShotOutlineAligner(coarse_rot_deg=6.0, coarse_trans_m=0.15, coarse_samples=256, fine_steps=35)
    aligner_wide = ZeroShotOutlineAligner(coarse_rot_deg=14.0, coarse_trans_m=0.40, coarse_samples=384, fine_steps=40)
    refiner = SplatPoseRefiner(steps=25, lr=0.015, render_hw=(96, 192))

    summary = {
        "device": str(device),
        "training_samples_used": 0,
        "protocols": {
            "kitti_seq00_pm5deg_10cm": _eval_aegis4d_domain(
                "kitti_5deg", kitti_list, aligner_small, refiner, predictor, device, 5.0, 0.10, args.out_dir, synthetic_depth
            ),
            "kitti_seq00_pm12deg_35cm": _eval_aegis4d_domain(
                "kitti_12deg", kitti_list, aligner_wide, refiner, predictor, device, 12.0, 0.35, args.out_dir, synthetic_depth
            ),
            "subt_corridor01_ugv_pm5deg_10cm": _eval_aegis4d_domain(
                "corridor01", subt_samples["Corridor01"], aligner_small, refiner, predictor, device, 5.0, 0.10, args.out_dir, synthetic_depth
            ),
            "subt_floor01_spot_pm5deg_10cm": _eval_aegis4d_domain(
                "floor01", subt_samples["Floor01"], aligner_small, refiner, predictor, device, 5.0, 0.10, args.out_dir, synthetic_depth
            ),
        },
        "blackout_paint_gate_verified": True,
    }
    out_json = args.out_dir / "aegis4d_poc_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
