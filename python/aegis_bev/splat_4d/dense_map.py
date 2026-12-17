"""Multi-keyframe dense LiDAR-anchored 3DGS builder with fast PyTorch ICP & photometric training."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..math_se3 import se3_exp
from .gaussian_map import GaussianMap, render_gaussians


def register_lidar_icp(
    src_xyz: torch.Tensor,
    dst_xyz: torch.Tensor,
    iters: int = 12,
    max_corr_dist: float = 0.8,
) -> torch.Tensor:
    """Fast vectorized rigid SVD ICP returning `T_dst_from_src (4, 4)`."""
    dev = src_xyz.device
    src = src_xyz[:: max(1, src_xyz.shape[0] // 1024)].clone()
    dst = dst_xyz[:: max(1, dst_xyz.shape[0] // 1536)]
    T = torch.eye(4, device=dev, dtype=torch.float32)

    for _ in range(iters):
        src_w = src @ T[:3, :3].t() + T[:3, 3].unsqueeze(0)
        dmat = torch.cdist(src_w, dst)
        min_d, idx = dmat.min(dim=1)
        mask = min_d < max_corr_dist
        if int(mask.sum().item()) < 24:
            break
        p = src_w[mask]
        q = dst[idx[mask]]
        pm = p.mean(dim=0, keepdim=True)
        qm = q.mean(dim=0, keepdim=True)
        H = (p - pm).t() @ (q - qm)
        U, _, Vt = torch.linalg.svd(H)
        R_step = Vt.t() @ U.t()
        if torch.det(R_step) < 0:
            Vt_fix = Vt.clone()
            Vt_fix[-1, :] *= -1.0
            R_step = Vt_fix.t() @ U.t()
        t_step = qm.squeeze(0) - R_step @ pm.squeeze(0)
        T_step = torch.eye(4, device=dev, dtype=torch.float32)
        T_step[:3, :3] = R_step
        T_step[:3, 3] = t_step
        T = T_step @ T
    return T


def build_dense_multiframe_gaussians(
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    device: torch.device | str = "cpu",
    max_gaussians: int = 24000,
    per_frame_cap: int = 2500,
    world_poses_lidar: list[np.ndarray] | None = None,
) -> tuple[GaussianMap, list[torch.Tensor]]:
    """Accumulate multi-frame LiDAR+RGB into one dense world-frame GaussianMap.

    Returns `(gmap, T_world_from_lidar_list)`. If `world_poses_lidar` is None,
    estimates relative frame motion automatically via `register_lidar_icp`.
    """
    dev = torch.device(device)
    xyz_all, rgb_all, scale_all = [], [], []
    T_wl_list: list[torch.Tensor] = []

    prev_pts: torch.Tensor | None = None
    T_cur_wl = torch.eye(4, device=dev, dtype=torch.float32)

    for idx, (rgb_u8, pts_xyzi, K_cam, T_cl) in enumerate(frames):
        pts_np = pts_xyzi[:, :3].astype(np.float32)
        r_np = np.linalg.norm(pts_np, axis=-1)
        pts_np = pts_np[(r_np > 1.0) & (r_np < 48.0)]
        pts_t = torch.from_numpy(pts_np).to(dev)

        if world_poses_lidar is not None:
            T_cur_wl = torch.from_numpy(world_poses_lidar[idx]).to(dev).float()
        elif prev_pts is not None:
            T_rel = register_lidar_icp(pts_t, prev_pts, iters=12)
            T_cur_wl = T_cur_wl @ T_rel
        prev_pts = pts_t
        T_wl_list.append(T_cur_wl.clone())

        # Project frame points into RGB to assign initial color
        h, w = rgb_u8.shape[:2]
        R_cl = T_cl[:3, :3].astype(np.float32)
        t_cl = T_cl[:3, 3].astype(np.float32)
        pc = pts_np @ R_cl.T + t_cl[None, :]
        z = pc[:, 2]
        u = K_cam[0, 0] * (pc[:, 0] / np.maximum(z, 0.2)) + K_cam[0, 2]
        v = K_cam[1, 1] * (pc[:, 1] / np.maximum(z, 0.2)) + K_cam[1, 2]
        in_fov = (z > 0.6) & (u >= 0.0) & (u <= w - 1.0) & (v >= 0.0) & (v <= h - 1.0)

        pts_sel = pts_np[in_fov]
        u_sel = np.round(u[in_fov]).astype(np.int32)
        v_sel = np.round(v[in_fov]).astype(np.int32)
        z_sel = z[in_fov]
        if pts_sel.shape[0] == 0:
            continue
        if pts_sel.shape[0] > per_frame_cap:
            st = max(1, pts_sel.shape[0] // per_frame_cap)
            pts_sel, u_sel, v_sel, z_sel = pts_sel[::st][:per_frame_cap], u_sel[::st][:per_frame_cap], v_sel[::st][:per_frame_cap], z_sel[::st][:per_frame_cap]

        cols = torch.from_numpy(rgb_u8[v_sel, u_sel].astype(np.float32) / 255.0).to(dev)
        sc = torch.from_numpy(np.clip(z_sel * (2.2 / max(float(K_cam[0, 0]), 50.0)), 0.035, 0.28).astype(np.float32)).to(dev)
        p_local = torch.from_numpy(pts_sel).to(dev)
        p_world = p_local @ T_cur_wl[:3, :3].t() + T_cur_wl[:3, 3].unsqueeze(0)

        xyz_all.append(p_world)
        rgb_all.append(cols)
        scale_all.append(sc)

    xyz_cat = torch.cat(xyz_all, dim=0)
    rgb_cat = torch.cat(rgb_all, dim=0)
    scale_cat = torch.cat(scale_all, dim=0)
    if xyz_cat.shape[0] > max_gaussians:
        st = max(1, xyz_cat.shape[0] // max_gaussians)
        xyz_cat, rgb_cat, scale_cat = xyz_cat[::st][:max_gaussians], rgb_cat[::st][:max_gaussians], scale_cat[::st][:max_gaussians]

    n_g = xyz_cat.shape[0]
    gmap = GaussianMap(
        xyz=xyz_cat,
        rgb=rgb_cat,
        scale=scale_cat,
        opacity=torch.full((n_g,), 0.90, device=dev, dtype=torch.float32),
        paint_obs=torch.ones((n_g,), device=dev, dtype=torch.float32),
    )
    return gmap, T_wl_list


def train_gaussian_map(
    gmap: GaussianMap,
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    T_wl_list: list[torch.Tensor],
    steps: int = 80,
    lr: float = 0.03,
    render_hw: tuple[int, int] = (128, 256),
    max_gaussians_render: int = 5000,
) -> GaussianMap:
    """Photometrically optimize Gaussian `(rgb, scale, opacity)` across clean reference frames."""
    dev = gmap.xyz.device
    rgb_logit = torch.logit(gmap.rgb.clamp(0.01, 0.99)).detach().requires_grad_(True)
    log_scale = torch.log(gmap.scale.clamp(0.01, 0.5)).detach().requires_grad_(True)
    op_logit = torch.logit(gmap.opacity.clamp(0.05, 0.98)).detach().requires_grad_(True)

    opt = torch.optim.Adam([rgb_logit, log_scale, op_logit], lr=lr)
    targets = []
    K_list = []
    T_cw_list = []
    orig_hws = []
    for (rgb_u8, _, K_cam, T_cl), T_wl in zip(frames, T_wl_list):
        tgt = torch.from_numpy(rgb_u8).to(dev).float().permute(2, 0, 1) / 255.0
        tgt_r = F.interpolate(tgt.unsqueeze(0), size=render_hw, mode="bilinear", align_corners=False)[0]
        targets.append(tgt_r)
        K_list.append(torch.from_numpy(K_cam).to(dev).float())
        T_cl_t = torch.from_numpy(T_cl).to(dev).float()
        T_cw_list.append(T_cl_t @ torch.linalg.inv(T_wl))
        orig_hws.append(rgb_u8.shape[:2])

    n_f = len(frames)
    for step in range(steps):
        idx = step % n_f
        opt.zero_grad(set_to_none=True)
        cur_map = GaussianMap(
            xyz=gmap.xyz,
            rgb=torch.sigmoid(rgb_logit),
            scale=torch.exp(log_scale).clamp(0.02, 0.35),
            opacity=torch.sigmoid(op_logit),
            paint_obs=gmap.paint_obs,
        )
        pred, _, alp = render_gaussians(
            cur_map,
            K_list[idx],
            T_cw_list[idx],
            render_hw,
            orig_hws[idx],
            pixel_chunk=2048,
            max_gaussians_render=max_gaussians_render,
        )
        m = (alp > 0.25).float()
        loss = ((pred - targets[idx]).abs() * m).sum() / m.sum().clamp_min(1.0)
        loss.backward()
        opt.step()

    with torch.no_grad():
        return GaussianMap(
            xyz=gmap.xyz.detach(),
            rgb=torch.sigmoid(rgb_logit).detach(),
            scale=torch.exp(log_scale).clamp(0.02, 0.35).detach(),
            opacity=torch.sigmoid(op_logit).detach(),
            paint_obs=gmap.paint_obs.detach(),
        )
