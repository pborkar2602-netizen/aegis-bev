"""Differentiable LiDAR-anchored 3D Gaussian Splatting map, renderer, and PLY exporter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class GaussianMap:
    """World/sensor-frame 3D Gaussians initialized on IMU-deskewed LiDAR geometry."""

    xyz: torch.Tensor            # (G, 3) float32
    rgb: torch.Tensor            # (G, 3) float32 in [0, 1]
    scale: torch.Tensor          # (G,) float32 isotropic radius in meters
    opacity: torch.Tensor        # (G,) float32 in [0, 1]
    paint_obs: torch.Tensor      # (G,) float32 accumulated visual observability weight


def build_lidar_gaussian_map(
    rgb_u8: np.ndarray,
    pts_xyzi: np.ndarray,
    K_cam: np.ndarray,
    T_cam_from_lidar: np.ndarray,
    device: torch.device | str = "cpu",
    max_gaussians: int = 4096,
) -> GaussianMap:
    """Anchor 3D Gaussians on LiDAR points visible in a reference frame."""
    dev = torch.device(device)
    h, w = rgb_u8.shape[:2]
    pts = pts_xyzi[:, :3].astype(np.float32)
    r = np.linalg.norm(pts, axis=-1)
    pts = pts[(r > 1.0) & (r < 50.0)]

    R = T_cam_from_lidar[:3, :3].astype(np.float32)
    t = T_cam_from_lidar[:3, 3].astype(np.float32)
    pc = pts @ R.T + t[None, :]
    z = pc[:, 2]
    u = K_cam[0, 0] * (pc[:, 0] / np.maximum(z, 0.2)) + K_cam[0, 2]
    v = K_cam[1, 1] * (pc[:, 1] / np.maximum(z, 0.2)) + K_cam[1, 2]
    in_fov = (z > 0.6) & (u >= 0.0) & (u <= w - 1.0) & (v >= 0.0) & (v <= h - 1.0)

    pts = pts[in_fov]
    u = np.round(u[in_fov]).astype(np.int32)
    v = np.round(v[in_fov]).astype(np.int32)
    z = z[in_fov]

    if pts.shape[0] > max_gaussians:
        stride = max(1, pts.shape[0] // max_gaussians)
        pts, u, v, z = pts[::stride][:max_gaussians], u[::stride][:max_gaussians], v[::stride][:max_gaussians], z[::stride][:max_gaussians]

    cols = rgb_u8[v, u].astype(np.float32) / 255.0
    # Scale proportional to footprint at depth z so splats tile cleanly
    scale = np.clip(z * (1.8 / max(float(K_cam[0, 0]), 50.0)), 0.025, 0.22).astype(np.float32)
    opacity = np.full((pts.shape[0],), 0.90, dtype=np.float32)
    obs = np.ones((pts.shape[0],), dtype=np.float32)

    return GaussianMap(
        xyz=torch.from_numpy(pts).to(dev),
        rgb=torch.from_numpy(cols).to(dev),
        scale=torch.from_numpy(scale).to(dev),
        opacity=torch.from_numpy(opacity).to(dev),
        paint_obs=torch.from_numpy(obs).to(dev),
    )


def observability_gated_paint(
    gmap: GaussianMap,
    rgb_u8: np.ndarray,
    K_cam: np.ndarray,
    T_cam_from_lidar: np.ndarray,
    grad_energy: float,
    blend_alpha: float = 0.35,
    grad_thresh: float = 5e-4,
) -> tuple[GaussianMap, bool]:
    """Update Gaussian colors ONLY when visual observability is verified (`grad_energy >= thresh`).

    Returns `(updated_map, did_paint)`. Under smoke/blackout (`did_paint=False`),
    3D Gaussian colors are frozen so black fog never corrupts the 3D map.
    """
    if grad_energy < grad_thresh or gmap.xyz.shape[0] == 0:
        return gmap, False

    dev = gmap.xyz.device
    h, w = rgb_u8.shape[:2]
    T_t = torch.from_numpy(T_cam_from_lidar).to(dev).float() if isinstance(T_cam_from_lidar, np.ndarray) else T_cam_from_lidar.to(dev).float()
    K_t = torch.from_numpy(K_cam).to(dev).float() if isinstance(K_cam, np.ndarray) else K_cam.to(dev).float()

    pc = gmap.xyz @ T_t[:3, :3].t() + T_t[:3, 3].unsqueeze(0)
    z = pc[:, 2]
    u = K_t[0, 0] * (pc[:, 0] / z.clamp_min(0.2)) + K_t[0, 2]
    v = K_t[1, 1] * (pc[:, 1] / z.clamp_min(0.2)) + K_t[1, 2]
    in_fov = (z > 0.6) & (u >= 1.0) & (u <= w - 2.0) & (v >= 1.0) & (v <= h - 2.0)

    rgb_t = torch.from_numpy(rgb_u8).to(dev).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    gx = (u / max(w - 1, 1)) * 2.0 - 1.0
    gy = (v / max(h - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
    sampled_rgb = F.grid_sample(rgb_t, grid, mode="bilinear", padding_mode="border", align_corners=True).view(3, -1).t()

    new_rgb = torch.where(
        in_fov[:, None],
        (1.0 - blend_alpha) * gmap.rgb + blend_alpha * sampled_rgb,
        gmap.rgb,
    )
    new_obs = gmap.paint_obs + in_fov.float()
    return GaussianMap(
        xyz=gmap.xyz,
        rgb=new_rgb,
        scale=gmap.scale,
        opacity=gmap.opacity,
        paint_obs=new_obs,
    ), True


def render_gaussians(
    gmap: GaussianMap,
    K_cam: torch.Tensor,
    T_cam_from_lidar: torch.Tensor,
    render_hw: tuple[int, int],
    orig_hw: tuple[int, int],
    pixel_chunk: int = 2048,
    max_gaussians_render: int = 2500,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiably render `(rgb (3, H, W), depth (1, H, W), alpha (1, H, W))`.

    Uses front-to-back alpha compositing over Gaussians within FoV; gradients flow cleanly
    into `T_cam_from_lidar` (`R`, `t`) as well as Gaussian attributes.
    """
    dev = gmap.xyz.device
    rh, rw = render_hw
    oh, ow = orig_hw
    sx = rw / float(ow)
    sy = rh / float(oh)
    fx = K_cam[0, 0] * sx
    fy = K_cam[1, 1] * sy
    cx = K_cam[0, 2] * sx
    cy = K_cam[1, 2] * sy

    pc = gmap.xyz @ T_cam_from_lidar[:3, :3].t() + T_cam_from_lidar[:3, 3].unsqueeze(0)
    z = pc[:, 2]
    u = fx * (pc[:, 0] / z.clamp_min(0.2)) + cx
    v = fy * (pc[:, 1] / z.clamp_min(0.2)) + cy

    in_fov = (z > 0.5) & (u >= -8.0) & (u <= rw + 8.0) & (v >= -8.0) & (v <= rh + 8.0)
    idx = torch.nonzero(in_fov, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return (
            torch.zeros((3, rh, rw), device=dev, dtype=torch.float32),
            torch.zeros((1, rh, rw), device=dev, dtype=torch.float32),
            torch.zeros((1, rh, rw), device=dev, dtype=torch.float32),
        )

    if idx.numel() > max_gaussians_render:
        stride = max(1, idx.numel() // max_gaussians_render)
        idx = idx[::stride][:max_gaussians_render]

    # Sort front-to-back by camera Z
    z_sel = z[idx]
    order = torch.argsort(z_sel)
    idx = idx[order]

    ug = u[idx]
    vg = v[idx]
    zg = z[idx]
    sigma_px = (gmap.scale[idx] * fx / zg.clamp_min(0.5)).clamp(0.85, 6.5)
    inv_2var = 0.5 / (sigma_px * sigma_px)
    alpha_g = gmap.opacity[idx].clamp(0.05, 0.98)
    rgb_g = gmap.rgb[idx]  # (G, 3)

    ys, xs = torch.meshgrid(
        torch.arange(rh, device=dev, dtype=torch.float32),
        torch.arange(rw, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    px = xs.reshape(-1)
    py = ys.reshape(-1)
    n_pix = px.numel()

    out_rgb = []
    out_dep = []
    out_alp = []
    for s in range(0, n_pix, pixel_chunk):
        e = min(n_pix, s + pixel_chunk)
        dx = px[s:e, None] - ug[None, :]  # (P, G)
        dy = py[s:e, None] - vg[None, :]
        d2 = dx * dx + dy * dy
        w_pg = torch.exp(-d2 * inv_2var[None, :]) * alpha_g[None, :]
        # Soft-normalized splat compositing (differentiable, order-stable, zero underflow)
        w_sum = w_pg.sum(dim=-1, keepdim=True)
        norm = w_sum.clamp_min(1e-6)
        alpha_p = (1.0 - torch.exp(-w_sum)).clamp(0.0, 1.0)
        rgb_p = ((w_pg @ rgb_g) / norm) * alpha_p
        dep_p = ((w_pg @ zg[:, None]) / norm) * alpha_p
        out_rgb.append(rgb_p)
        out_dep.append(dep_p)
        out_alp.append(alpha_p)

    rgb_img = torch.cat(out_rgb, dim=0).view(rh, rw, 3).permute(2, 0, 1)
    dep_img = torch.cat(out_dep, dim=0).view(1, rh, rw)
    alp_img = torch.cat(out_alp, dim=0).view(1, rh, rw)
    return rgb_img, dep_img, alp_img


def export_gaussian_ply(gmap: GaussianMap, out_path: Path) -> Path:
    """Export GaussianMap to standard ASCII/binary PLY for 3D WebGL viewers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xyz = gmap.xyz.detach().cpu().numpy()
    rgb = (np.clip(gmap.rgb.detach().cpu().numpy(), 0.0, 1.0) * 255.0).astype(np.uint8)
    n = xyz.shape[0]
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    lines = [header]
    for i in range(n):
        lines.append(f"{xyz[i,0]:.4f} {xyz[i,1]:.4f} {xyz[i,2]:.4f} {rgb[i,0]} {rgb[i,1]} {rgb[i,2]}\n")
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path
