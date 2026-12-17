"""Milestone 1 PoC: Zero-Shot Cross-Embodiment 3D Alignment (KITTI + SubT-MRS UGV & Spot)."""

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
    K_cam = np.array([[220.0, 0.0, 128.0], [0.0, 220.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    for s_idx, seq in enumerate(("Corridor01", "Floor01")):
        sdir = subt_root / seq
        sdir.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            rng = np.random.default_rng(100 * s_idx + i)
            img = np.full((160, 256, 3), 50, dtype=np.uint8)
            img[40:120, 85:170] = np.array([200, 130, 85], dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=90)
            pts = np.zeros((1024, 4), dtype=np.float32)
            pts[:, 0] = rng.uniform(3.0, 16.0, 1024)
            pts[:, 1] = rng.uniform(-3.0, 3.0, 1024)
            pts[:, 2] = rng.uniform(-0.8, 1.2, 1024)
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
    for i in range(4):
        rng = np.random.default_rng(500 + i)
        img = np.full((160, 256, 3), 70, dtype=np.uint8)
        img[40:120, 85:170] = np.array([190, 120, 70], dtype=np.uint8)
        Image.fromarray(img).save(sdir / "image_2" / f"{i:06d}.png")
        pts = np.zeros((1024, 4), dtype=np.float32)
        pts[:, 0] = rng.uniform(3.0, 24.0, 1024)
        pts[:, 1] = rng.uniform(-6.0, 6.0, 1024)
        pts[:, 2] = rng.uniform(-1.5, 1.5, 1024)
        pts[:, 3] = 0.5
        pts.tofile(sdir / "velodyne" / f"{i:06d}.bin")
    return subt_root, kitti_root


def _eval_domain(
    name: str,
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    aligner,
    predictor,
    device,
    rot_deg: float,
    trans_m: float,
    out_vis_dir: Path,
    synthetic_depth: bool = False,
) -> dict:
    import numpy as np
    import torch
    from aegis_bev.math_se3 import se3_exp
    from aegis_bev.zero_shot import (
        extract_camera_geometry,
        extract_lidar_features,
        render_before_after_png,
    )

    def _se3_err(T_a: torch.Tensor, T_b: torch.Tensor) -> tuple[float, float]:
        T_e = T_a @ torch.linalg.inv(T_b)
        tr = torch.clamp((torch.trace(T_e[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
        return float(torch.rad2deg(torch.acos(tr)).item()), float(torch.linalg.norm(T_e[:3, 3]).item())

    rot_bef, trans_bef, rot_aft, trans_aft, times_ms = [], [], [], [], []
    sens_list, cond_list, locked_counts = [], [], []
    rng = np.random.default_rng(42)

    for idx, (rgb_u8, pts_xyzi, K_cam, T_gt) in enumerate(samples):
        inv_override = None
        if synthetic_depth:
            inv_override = torch.full((rgb_u8.shape[0], rgb_u8.shape[1]), 0.4, dtype=torch.float32)
        cam = extract_camera_geometry(rgb_u8, K_cam, device=device, inv_depth_override=inv_override, predictor=predictor)
        lidar = extract_lidar_features(pts_xyzi, device=device, max_points=8192)

        d_trans = rng.uniform(-trans_m, trans_m, size=3).astype(np.float32)
        d_rot = np.radians(rng.uniform(-rot_deg, rot_deg, size=3)).astype(np.float32)
        xi_k = torch.from_numpy(np.concatenate([d_trans, d_rot])).unsqueeze(0).to(device)
        T_gt_t = torch.from_numpy(T_gt).to(device).float()
        T_knock = se3_exp(xi_k)[0] @ T_gt_t

        t0 = time.perf_counter()
        res = aligner.align(lidar, cam, torch.from_numpy(K_cam).to(device), T_knock, img_hw=rgb_u8.shape[:2], seed=idx)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        rb, tb = _se3_err(T_knock, T_gt_t)
        ra, ta = _se3_err(res.T_healed, T_gt_t)
        rot_bef.append(rb)
        trans_bef.append(tb * 100.0)
        rot_aft.append(ra)
        trans_aft.append(ta * 100.0)
        times_ms.append(dt_ms)
        sens_list.append(res.knob_sensitivity.detach().cpu().numpy())
        cond_list.append(res.condition_number)
        locked_counts.append(len(res.locked_axes))

        if idx < 2:
            render_before_after_png(
                out_vis_dir / f"{name}_frame_{idx:02d}.png",
                rgb_u8,
                pts_xyzi[:, :3],
                K_cam,
                T_knock.detach().cpu().numpy(),
                res.T_healed.detach().cpu().numpy(),
                T_gt,
                cam.edge_fine[0, 0].detach().cpu().numpy(),
                title_knocked=f"Knocked ({rb:.2f} deg / {tb*100:.1f} cm)",
                title_healed=f"Zero-Shot Healed ({ra:.2f} deg / {ta*100:.1f} cm)",
            )

    mean_sens = np.mean(np.stack(sens_list, axis=0), axis=0).tolist()
    return {
        "frames": len(samples),
        "before_rot_mean_deg": float(np.mean(rot_bef)),
        "before_trans_mean_cm": float(np.mean(trans_bef)),
        "after_rot_mean_deg": float(np.mean(rot_aft)),
        "after_rot_median_deg": float(np.median(rot_aft)),
        "after_trans_mean_cm": float(np.mean(trans_aft)),
        "after_trans_median_cm": float(np.median(trans_aft)),
        "align_ms_mean": float(np.mean(times_ms)),
        "mean_knob_sensitivity_tx_ty_tz_rx_ry_rz": [round(float(x), 6) for x in mean_sens],
        "median_condition_number": float(np.median(cond_list)),
        "mean_locked_knobs": float(np.mean(locked_counts)),
    }


def main() -> int:
    _ensure_pkg()
    import numpy as np
    from PIL import Image
    import torch
    from aegis_bev.kitti.kitti_dataset import discover_kitti_sequences, parse_kitti_calib
    from aegis_bev.zero_shot import (
        DepthAnythingV2Predictor,
        ZeroShotOutlineAligner,
        extract_camera_geometry,
        extract_lidar_features,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/zero_shot_out"))
    parser.add_argument("--max-frames", type=int, default=25)
    parser.add_argument("--smoke-dir", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = args.out_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    synthetic_depth = args.smoke_dir is not None
    if args.smoke_dir is not None:
        subt_root, kitti_root = _write_smoke_data(args.smoke_dir)
        predictor = None
    else:
        subt_root = next(
            p.parent for p in Path("/kaggle/input").rglob("Corridor01") if p.is_dir()
        )
        kitti_root = Path("/kaggle/input")
        predictor = DepthAnythingV2Predictor(device=device)

    # Load SubT-MRS Corridor01 (UGV) & Floor01 (Spot)
    subt_samples: dict[str, list] = {}
    for seq in ("Corridor01", "Floor01"):
        files = sorted((subt_root / seq).glob("*.npz"))
        step = max(1, len(files) // args.max_frames)
        picked = files[::step][: args.max_frames]
        seq_list = []
        for f in picked:
            d = np.load(f)
            rgb = np.array(Image.open(io.BytesIO(d["rgb_jpeg"].tobytes())).convert("RGB"))
            seq_list.append((rgb, d["points_xyzi"].astype(np.float32), d["K_cam"].astype(np.float32), d["T_cam_from_lidar"].astype(np.float32)))
        subt_samples[seq] = seq_list

    # Load KITTI Seq 00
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

    results = {
        "device": str(device),
        "zero_shot_model": "depth-anything/Depth-Anything-V2-Small-hf",
        "training_samples_used": 0,
        "protocols": {
            "kitti_seq00_pm5deg_10cm": _eval_domain(
                "kitti_5deg", kitti_list, aligner_small, predictor, device, 5.0, 0.10, vis_dir, synthetic_depth
            ),
            "kitti_seq00_pm12deg_35cm": _eval_domain(
                "kitti_12deg", kitti_list, aligner_wide, predictor, device, 12.0, 0.35, vis_dir, synthetic_depth
            ),
            "subt_corridor01_ugv_pm5deg_10cm": _eval_domain(
                "corridor01", subt_samples["Corridor01"], aligner_small, predictor, device, 5.0, 0.10, vis_dir, synthetic_depth
            ),
            "subt_floor01_spot_pm5deg_10cm": _eval_domain(
                "floor01", subt_samples["Floor01"], aligner_small, predictor, device, 5.0, 0.10, vis_dir, synthetic_depth
            ),
        },
    }

    # Blackout safety verification
    rgb0, pts0, K0, T0 = kitti_list[0]
    cam_dark = extract_camera_geometry(np.zeros_like(rgb0), K0, device=device)
    lidar0 = extract_lidar_features(pts0, device=device)
    res_dark = aligner_small.align(lidar0, cam_dark, torch.from_numpy(K0).to(device), torch.from_numpy(T0).to(device), rgb0.shape[:2])
    results["blackout_safety"] = {
        "grad_energy": cam_dark.grad_energy,
        "locked_axes": res_dark.locked_axes,
        "drift_deg": float(torch.linalg.norm(res_dark.xi_correction[3:]).item()),
    }

    out_json = args.out_dir / "zero_shot_poc_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
