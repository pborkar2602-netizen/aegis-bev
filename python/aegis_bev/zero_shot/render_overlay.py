"""Render crisp Before / After / Edge-Map comparison PNGs for visual inspection."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def _jet_color(norm_val: np.ndarray) -> np.ndarray:
    """Simple fast depth colormap (near=warm yellow/red, mid=green/cyan, far=blue)."""
    v = np.clip(norm_val, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def project_lidar_overlay(
    rgb_u8: np.ndarray,
    pts_xyz: np.ndarray,
    K_cam: np.ndarray,
    T_cam_from_lidar: np.ndarray,
    point_radius: int = 1,
) -> np.ndarray:
    """Project 3D LiDAR points onto `rgb_u8` colored by depth."""
    canvas = rgb_u8.copy()
    h, w = canvas.shape[:2]
    R = T_cam_from_lidar[:3, :3]
    t = T_cam_from_lidar[:3, 3]
    pc = pts_xyz @ R.T + t[None, :]
    z = pc[:, 2]
    valid = z > 0.5
    pc = pc[valid]
    z = z[valid]

    u = np.round(K_cam[0, 0] * (pc[:, 0] / z) + K_cam[0, 2]).astype(np.int32)
    v = np.round(K_cam[1, 1] * (pc[:, 1] / z) + K_cam[1, 2]).astype(np.int32)
    in_fov = (u >= point_radius) & (u < w - point_radius) & (v >= point_radius) & (v < h - point_radius)
    u, v, z = u[in_fov], v[in_fov], z[in_fov]

    # Sort far-to-near so foreground points draw cleanly on top
    order = np.argsort(-z)
    u, v, z = u[order], v[order], z[order]
    cols = _jet_color(1.0 - np.clip((z - 2.0) / 32.0, 0.0, 1.0))

    for dy in range(-point_radius, point_radius + 1):
        for dx in range(-point_radius, point_radius + 1):
            canvas[v + dy, u + dx] = cols
    return canvas


def render_before_after_png(
    out_path: Path,
    rgb_u8: np.ndarray,
    pts_xyz: np.ndarray,
    K_cam: np.ndarray,
    T_knocked: np.ndarray,
    T_healed: np.ndarray,
    T_gt: np.ndarray,
    edge_map_2d: np.ndarray,
    title_knocked: str,
    title_healed: str,
    title_gt: str = "Ground Truth + Mono Depth Edges",
) -> Path:
    """Save a 3-panel visual comparison PNG (Before Knock | Zero-Shot Healed | GT+Edges)."""
    p1 = project_lidar_overlay(rgb_u8, pts_xyz, K_cam, T_knocked, point_radius=1)
    p2 = project_lidar_overlay(rgb_u8, pts_xyz, K_cam, T_healed, point_radius=1)
    p3_base = project_lidar_overlay(rgb_u8, pts_xyz, K_cam, T_gt, point_radius=1)

    # Blend subtle cyan edge highlight on panel 3 so user can see what the aligner snapped onto
    e = np.clip(edge_map_2d, 0.0, 1.0)[..., None]
    edge_tint = np.zeros_like(p3_base, dtype=np.float32)
    edge_tint[..., 1] = 220.0
    edge_tint[..., 2] = 255.0
    p3 = np.clip(p3_base.astype(np.float32) * (1.0 - 0.35 * e) + edge_tint * (0.35 * e), 0, 255).astype(np.uint8)

    h, w = rgb_u8.shape[:2]
    pad_top = 28
    sep = 6
    grid = np.full((h + pad_top, w * 3 + sep * 2, 3), 18, dtype=np.uint8)
    grid[pad_top:, 0:w] = p1
    grid[pad_top:, w + sep : 2 * w + sep] = p2
    grid[pad_top:, 2 * w + 2 * sep :] = p3

    img = Image.fromarray(grid)
    draw = ImageDraw.Draw(img)
    draw.text((8, 6), title_knocked, fill=(255, 110, 110))
    draw.text((w + sep + 8, 6), title_healed, fill=(90, 255, 160))
    draw.text((2 * w + 2 * sep + 8, 6), title_gt, fill=(110, 210, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path
