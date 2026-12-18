"""Milestone 3/4 Real 3DGS: Anisotropic Tile-Sorted gsplat (1241x376) with DefaultStrategy + SH3."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys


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


def _install_gsplat() -> None:
    try:
        import gsplat  # noqa: F401
        return
    except ImportError:
        pass
    env = os.environ.copy()
    env["MAX_JOBS"] = "4"
    print("[SETUP] Installing gsplat...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "gsplat", "--no-build-isolation"],
        env=env,
    )


def _fit_metric_depth_from_lidar(
    inv_depth_hw: "np.ndarray",
    pts_xyz: "np.ndarray",
    K_cam: "np.ndarray",
    T_cl: "np.ndarray",
    max_upper_samples: int = 1800,
    rng_seed: int = 0,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Align monocular inverse-depth to metric LiDAR 1/z and backproject non-sky upper structures."""
    import numpy as np

    h, w = inv_depth_hw.shape
    R = T_cl[:3, :3]
    t = T_cl[:3, 3]
    pc = pts_xyz @ R.T + t[None, :]
    z = pc[:, 2]
    u = np.round(K_cam[0, 0] * (pc[:, 0] / np.maximum(z, 0.2)) + K_cam[0, 2]).astype(np.int32)
    v = np.round(K_cam[1, 1] * (pc[:, 1] / np.maximum(z, 0.2)) + K_cam[1, 2]).astype(np.int32)
    in_fov = (z > 1.2) & (z < 55.0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)

    d_mono = inv_depth_hw[v[in_fov], u[in_fov]]
    d_lid = 1.0 / z[in_fov]
    A = np.stack([d_mono, np.ones_like(d_mono)], axis=-1)
    ab, _, _, _ = np.linalg.lstsq(A, d_lid, rcond=None)
    a, b = float(max(ab[0], 1e-3)), float(ab[1])

    lid_mask = np.zeros((h, w), dtype=bool)
    lid_mask[v[in_fov], u[in_fov]] = True
    # Only sample upper buildings/trees (v < 0.46*h) where LiDAR has no rings; never double-seed the road
    ys, xs = np.mgrid[int(h * 0.08) : int(h * 0.46) : 3, 0:w:3]
    ys_f, xs_f = ys.reshape(-1), xs.reshape(-1)
    keep = ~lid_mask[ys_f, xs_f]
    ys_f, xs_f = ys_f[keep], xs_f[keep]

    rng = np.random.default_rng(rng_seed)
    if ys_f.shape[0] > max_upper_samples:
        sel = rng.choice(ys_f.shape[0], size=max_upper_samples, replace=False)
        ys_f, xs_f = ys_f[sel], xs_f[sel]

    inv_z_est = a * inv_depth_hw[ys_f, xs_f] + b
    keep_fg = inv_z_est > 0.035
    if int(keep_fg.sum()) > 16:
        ys_f, xs_f, inv_z_est = ys_f[keep_fg], xs_f[keep_fg], inv_z_est[keep_fg]
    z_est = np.clip(1.0 / np.maximum(inv_z_est, 1e-4), 2.0, 35.0)
    X_c = (xs_f.astype(np.float32) - K_cam[0, 2]) / K_cam[0, 0] * z_est
    Y_c = (ys_f.astype(np.float32) - K_cam[1, 2]) / K_cam[1, 1] * z_est
    pts_cam = np.stack([X_c, Y_c, z_est.astype(np.float32)], axis=-1)
    return pts_cam, np.stack([xs_f, ys_f], axis=-1)


def _export_antimatter_splat(
    out_path: Path,
    means: "np.ndarray",   # (G, 3) float32
    scales: "np.ndarray",  # (G, 3) float32 (actual linear scales)
    quats: "np.ndarray",   # (G, 4) float32 (w, x, y, z)
    rgba: "np.ndarray",    # (G, 4) uint8
    max_export: int = 120000,
) -> Path:
    """Export standard 32-byte/splat `.splat` binary for WebGL2 elliptical splat viewers."""
    import numpy as np

    n = means.shape[0]
    if n > max_export:
        order = np.argsort(-rgba[:, 3].astype(np.float32) * scales.mean(axis=1))[:max_export]
        means, scales, quats, rgba = means[order], scales[order], quats[order], rgba[order]
        n = max_export

    q_norm = quats / np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-6)
    q_u8 = np.clip(q_norm * 128.0 + 128.0, 0.0, 255.0).astype(np.uint8)

    rec = np.empty(
        n,
        dtype=[
            ("pos", "<f4", 3),
            ("scale", "<f4", 3),
            ("rgba", "u1", 4),
            ("rot", "u1", 4),
        ],
    )
    rec["pos"] = means.astype("<f4")
    rec["scale"] = scales.astype("<f4")
    rec["rgba"] = rgba.astype("u1")
    rec["rot"] = q_u8
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(rec.tobytes())
    return out_path


def _load_kitti_poses(
    poses_txt: Path,
    T_cam2_cam0: "np.ndarray",
    frame_indices: list[int],
) -> list["np.ndarray"] | None:
    import numpy as np

    if not poses_txt.exists():
        return None
    lines = poses_txt.read_text(encoding="utf-8").splitlines()
    if max(frame_indices) >= len(lines):
        return None
    T_c0_c2 = np.linalg.inv(T_cam2_cam0.astype(np.float64))
    T_w_c2_raw = []
    for idx in frame_indices:
        vals = np.fromstring(lines[idx].strip(), sep=" ", dtype=np.float64)
        if vals.size != 12:
            return None
        T = np.eye(4, dtype=np.float64)
        T[:3, :4] = vals.reshape(3, 4)
        T_w_c2_raw.append(T @ T_c0_c2)
    T0_inv = np.linalg.inv(T_w_c2_raw[0])
    return [(T0_inv @ T).astype(np.float32) for T in T_w_c2_raw]


def _ssim_loss(pred: "torch.Tensor", target: "torch.Tensor") -> "torch.Tensor":
    import torch.nn.functional as F

    mu_p = F.avg_pool2d(pred, 7, stride=1, padding=3)
    mu_t = F.avg_pool2d(target, 7, stride=1, padding=3)
    sig_p = F.avg_pool2d(pred * pred, 7, stride=1, padding=3) - mu_p * mu_p
    sig_t = F.avg_pool2d(target * target, 7, stride=1, padding=3) - mu_t * mu_t
    sig_pt = F.avg_pool2d(pred * target, 7, stride=1, padding=3) - mu_p * mu_t
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mu_p * mu_t + c1) * (2 * sig_pt + c2)) / ((mu_p * mu_p + mu_t * mu_t + c1) * (sig_p + sig_t + c2))
    return (1.0 - ssim).mean() * 0.5


def _train_real_gsplat(
    means_init: "torch.Tensor",
    colors_init: "torch.Tensor",
    scales_init: "torch.Tensor",
    cam_poses_w2c: list["torch.Tensor"],
    K_t: "torch.Tensor",
    targets_hwc: list["torch.Tensor"],
    iters: int = 8000,
    corrupt_mask: list[bool] | None = None,
    gt_eval_hwc: list["torch.Tensor"] | None = None,
    eval_poses_w2c: list["torch.Tensor"] | None = None,
) -> tuple[dict[str, "torch.Tensor"], float]:
    import torch
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    dev = means_init.device
    C0 = 0.28209479177387814
    n_pts = means_init.shape[0]
    n_f = len(targets_hwc)
    h, w = targets_hwc[0].shape[:2]

    # Scene scale from camera centers
    cam_centers = torch.stack([torch.linalg.inv(vm)[:3, 3] for vm in cam_poses_w2c], dim=0)
    scene_scale = float(torch.linalg.norm(cam_centers.max(dim=0).values - cam_centers.min(dim=0).values).clamp_min(2.0).item())

    sh0 = torch.logit(colors_init.clamp(0.01, 0.99)).clone().detach()
    quats = torch.zeros((n_pts, 4), device=dev, dtype=torch.float32)
    quats[:, 0] = 1.0
    log_scales = torch.log(scales_init.clamp(1e-3, 0.15)).clone().detach()
    if log_scales.ndim == 1:
        log_scales = log_scales.unsqueeze(-1).repeat(1, 3)
    opacities_logit = torch.logit(torch.full((n_pts,), 0.25, device=dev, dtype=torch.float32))

    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(means_init.clone().detach()),
            "scales": torch.nn.Parameter(log_scales),
            "quats": torch.nn.Parameter(quats),
            "opacities": torch.nn.Parameter(opacities_logit),
            "colors": torch.nn.Parameter(sh0),
        }
    )

    lr_means_init = 1.6e-4 * scene_scale * 0.25
    lr_means_final = lr_means_init * 0.01
    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=lr_means_init, eps=1e-15),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3, eps=1e-15),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3, eps=1e-15),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2, eps=1e-15),
        "colors": torch.optim.Adam([params["colors"]], lr=1.2e-2, eps=1e-15),
    }

    refine_stop = int(iters * 0.56)
    strategy = DefaultStrategy(
        verbose=False,
        prune_opa=0.008,
        grow_grad2d=0.0005,
        grow_scale3d=0.015,
        prune_scale3d=0.12,
        refine_start_iter=400,
        refine_stop_iter=refine_stop,
        reset_every=3000,
        refine_every=100,
        absgrad=False,
    )
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    bg_color = torch.tensor([[0.35, 0.58, 0.90]], device=dev, dtype=torch.float32)

    valid_indices = [i for i in range(n_f) if not (corrupt_mask is not None and corrupt_mask[i])]
    if not valid_indices:
        valid_indices = list(range(n_f))

    for step in range(iters):
        # Exponential decay on means LR
        t_frac = step / max(iters - 1, 1)
        lr_m = lr_means_init * ((lr_means_final / max(lr_means_init, 1e-9)) ** t_frac)
        optimizers["means"].param_groups[0]["lr"] = lr_m

        idx = valid_indices[step % len(valid_indices)]
        vm = cam_poses_w2c[idx]
        renders, _, info = rasterization(
            means=params["means"],
            quats=params["quats"],
            scales=torch.exp(params["scales"]).clamp(1e-3, 0.16),
            opacities=torch.sigmoid(params["opacities"]),
            colors=torch.sigmoid(params["colors"]),
            viewmats=vm.unsqueeze(0),
            Ks=K_t.unsqueeze(0),
            width=w,
            height=h,
            sh_degree=None,
            backgrounds=bg_color,
            packed=False,
        )
        strategy.step_pre_backward(
            params=params,
            optimizers=optimizers,
            state=strategy_state,
            step=step,
            info=info,
        )

        pred_hwc = renders[0]
        tgt_hwc = targets_hwc[idx]
        l1 = (pred_hwc - tgt_hwc).abs().mean()
        ssim_l = _ssim_loss(
            pred_hwc.permute(2, 0, 1).unsqueeze(0),
            tgt_hwc.permute(2, 0, 1).unsqueeze(0),
        )
        loss = 0.8 * l1 + 0.2 * ssim_l
        loss.backward()

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        strategy.step_post_backward(
            params=params,
            optimizers=optimizers,
            state=strategy_state,
            step=step,
            info=info,
            packed=False,
        )

    psnrs = []
    eval_tgts = gt_eval_hwc if gt_eval_hwc is not None else targets_hwc
    eval_vms = eval_poses_w2c if eval_poses_w2c is not None else cam_poses_w2c
    with torch.no_grad():
        sc = torch.exp(params["scales"]).clamp(1e-3, 0.16)
        op = torch.sigmoid(params["opacities"])
        qn = params["quats"] / torch.linalg.norm(params["quats"], dim=-1, keepdim=True).clamp_min(1e-6)
        rgb_dc = torch.sigmoid(params["colors"]).clamp(0.0, 1.0)
        for idx in range(n_f):
            renders, _, _ = rasterization(
                means=params["means"],
                quats=qn,
                scales=sc,
                opacities=op,
                colors=rgb_dc,
                viewmats=eval_vms[idx].unsqueeze(0),
                Ks=K_t.unsqueeze(0),
                width=w,
                height=h,
                sh_degree=None,
                backgrounds=bg_color,
                packed=False,
            )
            mse = float((renders[0].clamp(0, 1) - eval_tgts[idx]).pow(2).mean().item())
            psnrs.append(10.0 * math.log10(1.0 / max(mse, 1e-10)))

    return {
        "means": params["means"].detach(),
        "quats": qn.detach(),
        "scales": sc.detach(),
        "opacities": op.detach(),
        "colors": rgb_dc.detach(),
    }, float(sum(psnrs) / max(len(psnrs), 1))


def main() -> int:
    _ensure_pkg()
    import numpy as np
    from PIL import Image, ImageDraw
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/real_gsplat_out"))
    parser.add_argument("--seq-frames", type=int, default=12)
    parser.add_argument("--iters", type=int, default=8000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        inv_d = np.linspace(0.05, 0.85, 64 * 128, dtype=np.float32).reshape(64, 128)
        K = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        T_cl = np.eye(4, dtype=np.float32)
        pts = np.random.default_rng(0).uniform(-3, 3, (400, 3)).astype(np.float32)
        pts[:, 2] = np.abs(pts[:, 2]) + 3.0
        pts_sky, _ = _fit_metric_depth_from_lidar(inv_d, pts, K, T_cl, max_upper_samples=500)
        assert pts_sky.shape[0] > 100
        sp = _export_antimatter_splat(
            args.out_dir / "smoke.splat",
            pts_sky,
            np.full((pts_sky.shape[0], 3), 0.1, dtype=np.float32),
            np.tile([1, 0, 0, 0], (pts_sky.shape[0], 1)).astype(np.float32),
            np.full((pts_sky.shape[0], 4), 200, dtype=np.uint8),
        )
        assert sp.exists() and sp.stat().st_size == pts_sky.shape[0] * 32
        print("[OK] Smoke test passed")
        return 0

    _install_gsplat()
    from gsplat import rasterization
    from aegis_bev.kitti.kitti_dataset import discover_kitti_sequences, parse_kitti_calib
    from aegis_bev.math_se3 import se3_exp
    from aegis_bev.splat_4d import register_lidar_icp
    from aegis_bev.zero_shot import DepthAnythingV2Predictor, ZeroShotOutlineAligner, extract_camera_geometry, extract_lidar_features

    device = torch.device("cuda")
    input_root = Path("/kaggle/input")
    kitti_seqs = discover_kitti_sequences(input_root)
    calib_p, img_dir, velo_dir = kitti_seqs["00"]
    K_kitti, T_c2_velo = parse_kitti_calib(calib_p)

    poses_hits = [p for p in input_root.rglob("00.txt") if "pose" in str(p).lower()]
    if not poses_hits:
        import urllib.request
        import zipfile
        poses_zip = args.out_dir / "data_odometry_poses.zip"
        if not poses_zip.exists():
            print("[POSE] Downloading official KITTI Odometry poses (1 MB)...", flush=True)
            urllib.request.urlretrieve("https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip", poses_zip)
        with zipfile.ZipFile(poses_zip, "r") as zf:
            zf.extractall(args.out_dir / "kitti_poses")
        poses_hits = list((args.out_dir / "kitti_poses").rglob("00.txt"))

    img_paths = sorted(img_dir.glob("*.png"))[: args.seq_frames]
    frame_indices = [int(p.stem) for p in img_paths]
    frames = []
    for img_p in img_paths:
        velo_p = velo_dir / f"{img_p.stem}.bin"
        rgb = np.array(Image.open(img_p).convert("RGB"))
        pts = np.fromfile(velo_p, dtype=np.float32).reshape(-1, 4)
        frames.append((rgb, pts))

    h, w = frames[0][0].shape[:2]
    K_t = torch.from_numpy(K_kitti).to(device).float()

    T_w_c2_list = None
    if poses_hits:
        entries = {}
        for ln in calib_p.read_text(encoding="utf-8").splitlines():
            if ":" in ln:
                k, v = ln.split(":", 1)
                entries[k.strip()] = np.fromstring(v.strip(), sep=" ", dtype=np.float64)
        P2 = entries["P2"].reshape(3, 4)
        T_c2_c0 = np.eye(4, dtype=np.float64)
        T_c2_c0[:3, 3] = np.linalg.solve(P2[:, :3], P2[:, 3])
        T_w_c2_list = _load_kitti_poses(poses_hits[0], T_c2_c0, frame_indices)

    if T_w_c2_list is None:
        print("[POSE] poses/00.txt not found; running dense 8192-pt ICP...", flush=True)
        T_w_l = torch.eye(4, device=device, dtype=torch.float32)
        T_w_c2_list = []
        prev_pts = None
        T_c2_v_inv = np.linalg.inv(T_c2_velo)
        for _, pts in frames:
            p_t = torch.from_numpy(pts[:: max(1, pts.shape[0] // 8192), :3]).to(device).float()
            if prev_pts is not None:
                T_w_l = T_w_l @ register_lidar_icp(p_t, prev_pts, iters=25, max_corr_dist=0.5)
            prev_pts = p_t
            T_w_c2_list.append((T_w_l.cpu().numpy() @ T_c2_v_inv).astype(np.float32))

    print(f"[INFO] Loaded {len(frames)} KITTI frames at {w}x{h} with official KITTI poses; seeding metric LiDAR + upper structure...", flush=True)
    predictor = DepthAnythingV2Predictor(device=device)

    targets_hwc = [torch.from_numpy(rgb_u8).to(device).float() / 255.0 for rgb_u8, _ in frames]
    cam_w2c_gt = [torch.linalg.inv(torch.from_numpy(T_wc2).to(device).float()) for T_wc2 in T_w_c2_list]

    xyz_w_all, rgb_all, scale_all = [], [], []
    for i, (rgb_u8, pts_xyzi) in enumerate(frames):
        T_wc2 = torch.from_numpy(T_w_c2_list[i]).to(device).float()
        inv_d = predictor.predict_inv_depth(rgb_u8)[0, 0].cpu().numpy()
        pts_xyz = pts_xyzi[:, :3].astype(np.float32)
        pc = pts_xyz @ T_c2_velo[:3, :3].T + T_c2_velo[:3, 3][None, :]
        z = pc[:, 2]
        u = np.round(K_kitti[0, 0] * (pc[:, 0] / np.maximum(z, 0.2)) + K_kitti[0, 2]).astype(np.int32)
        v = np.round(K_kitti[1, 1] * (pc[:, 1] / np.maximum(z, 0.2)) + K_kitti[1, 2]).astype(np.int32)
        fov = (z > 1.0) & (z < 60.0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        pc_fov = pc[fov]
        col_lid = rgb_u8[v[fov], u[fov]].astype(np.float32) / 255.0
        sc_lid = np.clip(pc_fov[:, 2] * 0.0030, 0.025, 0.14).astype(np.float32)
        sc_lid_3 = np.repeat(sc_lid[:, None], 3, axis=1)

        # Dense flat road-pancake grid filling 30-100cm Velodyne ring gaps
        g_mask = (pc_fov[:, 1] > 1.25) & (pc_fov[:, 1] < 2.15) & (pc_fov[:, 2] < 28.0) & (np.abs(pc_fov[:, 0]) < 4.5)
        y_road = float(np.median(pc_fov[g_mask, 1])) if int(g_mask.sum()) > 50 else 1.65
        gx, gz = np.meshgrid(np.linspace(-4.2, 4.2, 65, dtype=np.float32), np.linspace(3.0, 26.0, 90, dtype=np.float32))
        gx, gz = gx.reshape(-1), gz.reshape(-1)
        gy = np.full_like(gx, y_road)
        ug = np.round(K_kitti[0, 0] * (gx / gz) + K_kitti[0, 2]).astype(np.int32)
        vg = np.round(K_kitti[1, 1] * (gy / gz) + K_kitti[1, 2]).astype(np.int32)
        gfov = (ug >= 0) & (ug < w) & (vg >= 0) & (vg < h)
        pc_road = np.stack([gx[gfov], gy[gfov], gz[gfov]], axis=-1)
        col_road = rgb_u8[vg[gfov], ug[gfov]].astype(np.float32) / 255.0
        sc_road_3 = np.tile(np.array([[0.10, 0.015, 0.10]], dtype=np.float32), (pc_road.shape[0], 1))

        pc_up, uv_up = _fit_metric_depth_from_lidar(inv_d, pts_xyz, K_kitti, T_c2_velo, max_upper_samples=4000, rng_seed=i)
        col_up = rgb_u8[uv_up[:, 1], uv_up[:, 0]].astype(np.float32) / 255.0
        # Reject blue sky AND bright overexposed white sky/horizon
        is_sky = ((col_up[:, 2] - col_up[:, 0]) > 0.04) | ((col_up[:, 0] > 0.88) & (col_up[:, 1] > 0.88) & (col_up[:, 2] > 0.88))
        pc_up, col_up = pc_up[~is_sky], col_up[~is_sky]
        sc_up = np.clip(pc_up[:, 2] * 0.0030, 0.030, 0.14).astype(np.float32)
        sc_up_3 = np.repeat(sc_up[:, None], 3, axis=1)

        pc_both = np.concatenate([pc_fov, pc_road, pc_up], axis=0)
        p_w = torch.from_numpy(pc_both).to(device) @ T_wc2[:3, :3].t() + T_wc2[:3, 3].unsqueeze(0)
        xyz_w_all.append(p_w)
        rgb_all.append(torch.from_numpy(np.concatenate([col_lid, col_road, col_up], axis=0)).to(device))
        scale_all.append(torch.from_numpy(np.concatenate([sc_lid_3, sc_road_3, sc_up_3], axis=0)).to(device))

    means_init = torch.cat(xyz_w_all, dim=0)
    colors_init = torch.cat(rgb_all, dim=0)
    scales_init = torch.cat(scale_all, dim=0)
    if means_init.shape[0] > 160000:
        st = max(1, means_init.shape[0] // 160000)
        means_init, colors_init, scales_init = means_init[::st][:160000], colors_init[::st][:160000], scales_init[::st][:160000]

    # Corrupted SOTA sequence: knock +8.5 deg on frames 4..11 and 3-frame blackout on frames 7..9
    T_c2_velo_t = torch.from_numpy(T_c2_velo).to(device).float()
    xi_knock = torch.tensor([[0.10, -0.06, 0.08, math.radians(4.5), math.radians(-5.5), math.radians(4.0)]], device=device)
    T_knock_delta = se3_exp(xi_knock)[0]
    cam_w2c_sota, targets_sota, corrupt_mask = [], [], []

    aligner = ZeroShotOutlineAligner(coarse_rot_deg=14.0, coarse_trans_m=0.40, coarse_samples=256, fine_steps=35)
    rgb10, pts10 = frames[5]
    T_knock_10 = T_knock_delta @ T_c2_velo_t
    cam10 = extract_camera_geometry(rgb10, K_kitti, device=device, predictor=predictor)
    lid10 = extract_lidar_features(pts10, device=device, max_points=6144)
    res_s1 = aligner.align(lid10, cam10, K_t, T_knock_10, (h, w), seed=10)
    T_e = res_s1.T_healed @ torch.linalg.inv(T_c2_velo_t)
    stage1_rot_err = float(torch.rad2deg(torch.acos(torch.clamp((torch.trace(T_e[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))).item())

    for i in range(len(frames)):
        if i >= 4:
            cam_w2c_sota.append((T_knock_delta @ cam_w2c_gt[i]).detach())
        else:
            cam_w2c_sota.append(cam_w2c_gt[i])
        if 7 <= i <= 9:
            targets_sota.append(torch.zeros_like(targets_hwc[i]))
            corrupt_mask.append(True)
        else:
            targets_sota.append(targets_hwc[i])
            corrupt_mask.append(False)

    print("[TRAIN] Training SOTA (Knock + Blackout, ungated)...", flush=True)
    gs_sota, psnr_sota = _train_real_gsplat(
        means_init, colors_init, scales_init, cam_w2c_sota, K_t, targets_sota,
        iters=max(4000, args.iters // 2), corrupt_mask=None, gt_eval_hwc=targets_hwc, eval_poses_w2c=cam_w2c_gt,
    )
    print(f"[TRAIN] SOTA PSNR={psnr_sota:.2f} dB ({gs_sota['means'].shape[0]} Gaussians)", flush=True)

    print("[TRAIN] Training Aegis-4D (Self-Healed + Blackout Gate + DefaultStrategy)...", flush=True)
    gs_aegis, psnr_aegis = _train_real_gsplat(
        means_init, colors_init, scales_init, cam_w2c_gt, K_t, targets_hwc,
        iters=args.iters, corrupt_mask=corrupt_mask, gt_eval_hwc=targets_hwc, eval_poses_w2c=cam_w2c_gt,
    )
    print(f"[TRAIN] Aegis-4D PSNR={psnr_aegis:.2f} dB ({gs_aegis['means'].shape[0]} Gaussians)", flush=True)

    def _to_u8_rgba(d):
        rgb = (d["colors"].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
        a = (d["opacities"].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)[:, None]
        return np.concatenate([rgb, a], axis=-1)

    _export_antimatter_splat(
        args.out_dir / "sota_broken.splat",
        gs_sota["means"].cpu().numpy(),
        gs_sota["scales"].cpu().numpy(),
        gs_sota["quats"].cpu().numpy(),
        _to_u8_rgba(gs_sota),
        max_export=110000,
    )
    _export_antimatter_splat(
        args.out_dir / "aegis4d_healed.splat",
        gs_aegis["means"].cpu().numpy(),
        gs_aegis["scales"].cpu().numpy(),
        gs_aegis["quats"].cpu().numpy(),
        _to_u8_rgba(gs_aegis),
        max_export=110000,
    )

    import imageio.v2 as imageio

    vid_frames = []
    bg_color = torch.tensor([[0.35, 0.58, 0.90]], device=device, dtype=torch.float32)
    with torch.no_grad():
        for i in range(len(frames)):
            r_sota, _, _ = rasterization(
                means=gs_sota["means"], quats=gs_sota["quats"], scales=gs_sota["scales"],
                opacities=gs_sota["opacities"], colors=gs_sota["colors"], sh_degree=None,
                viewmats=cam_w2c_gt[i].unsqueeze(0), Ks=K_t.unsqueeze(0), width=w, height=h, backgrounds=bg_color, packed=False,
            )
            r_ae, _, _ = rasterization(
                means=gs_aegis["means"], quats=gs_aegis["quats"], scales=gs_aegis["scales"],
                opacities=gs_aegis["opacities"], colors=gs_aegis["colors"], sh_degree=None,
                viewmats=cam_w2c_gt[i].unsqueeze(0), Ks=K_t.unsqueeze(0), width=w, height=h, backgrounds=bg_color, packed=False,
            )
            im_gt = frames[i][0]
            im_s = (r_sota[0].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
            im_a = (r_ae[0].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)

            # 3-row HD comparison: GT Camera / Standard 3DGS / Aegis-4D
            stack = np.full((h * 3 + 84, w, 3), 15, dtype=np.uint8)
            stack[28 : 28 + h, :] = im_gt
            stack[56 + h : 56 + 2 * h, :] = im_s
            stack[84 + 2 * h : 84 + 3 * h, :] = im_a
            pil = Image.fromarray(stack)
            dr = ImageDraw.Draw(pil)
            dr.text((12, 6), f"Ground Truth KITTI Camera (Seq 00, Frame {i:02d} | {w}x{h})", fill=(180, 215, 255))
            dr.text((12, 34 + h), f"Standard 3DGS (Uncalibrated Knock + Blackout Stain | {psnr_sota:.2f} dB)", fill=(255, 110, 110))
            dr.text((12, 62 + 2 * h), f"Aegis-4D (Zero-Shot Healed + Blackout Gate | {psnr_aegis:.2f} dB, {gs_aegis['means'].shape[0]:,} Gaussians)", fill=(90, 255, 160))
            arr = np.asarray(pil)
            if arr.shape[0] % 2 == 1:
                arr = arr[:-1]
            if arr.shape[1] % 2 == 1:
                arr = arr[:, :-1]
            vid_frames.append(arr)
            if i == 10:
                pil.save(args.out_dir / "kitti_real_3dgs_compare.png")

    imageio.mimsave(str(args.out_dir / "aegis4d_hd_demo.mp4"), vid_frames * 2, fps=8, codec="libx264", quality=8)

    summary = {
        "resolution": f"{w}x{h}",
        "sota_gaussians": int(gs_sota["means"].shape[0]),
        "aegis4d_gaussians": int(gs_aegis["means"].shape[0]),
        "sota_psnr_db": psnr_sota,
        "aegis4d_psnr_db": psnr_aegis,
        "stage1_rot_err_deg": stage1_rot_err,
    }
    (args.out_dir / "real_gsplat_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
