"""Analytical MEI Omnidirectional-to-Pinhole image rectifier for SubT-MRS cameras.

SubT-MRS `intrinsics.yaml` specifies `model_type: MEI` (mirror parameter xi, radial-tangential
distortion k1, k2, p1, p2, and generalized focal/principal gamma1, gamma2, u0, v0).
Precomputing the exact (H, W) -> (H, W) bilinear remap grid allows rectifying every RGB
frame to an undistorted pinhole camera `K_rect` so TensorRT's pinhole projection is exact.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def build_mei_to_pinhole_remap_grid(
    image_hw: tuple[int, int],
    xi: float,
    k1: float,
    k2: float,
    p1: float,
    p2: float,
    gamma1: float,
    gamma2: float,
    u0: float,
    v0: float,
    pinhole_fx: float = 320.0,
    pinhole_fy: float = 320.0,
    pinhole_cx: float | None = None,
    pinhole_cy: float | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Compute PyTorch `grid_sample` normalized sampling grid (1, H, W, 2) and pinhole K_rect (3, 3)."""
    H, W = image_hw
    cx = float(pinhole_cx if pinhole_cx is not None else (W * 0.5))
    cy = float(pinhole_cy if pinhole_cy is not None else (H * 0.5))

    K_rect = np.array(
        [[pinhole_fx, 0.0, cx], [0.0, pinhole_fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )

    vs, us = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    # Normalized pinhole ray (X, Y, 1) -> unit sphere ray (Xs, Ys, Zs)
    rx = (us - cx) / float(pinhole_fx)
    ry = (vs - cy) / float(pinhole_fy)
    rz = np.ones_like(rx)
    norm = np.sqrt(rx * rx + ry * ry + rz * rz)
    xs = rx / norm
    ys = ry / norm
    zs = rz / norm

    # MEI projection onto normalized mirror plane: (xs / (zs + xi), ys / (zs + xi))
    denom = np.maximum(zs + float(xi), 1e-6)
    mx = xs / denom
    my = ys / denom

    # Apply radial-tangential distortion
    r2 = mx * mx + my * my
    r4 = r2 * r2
    rad = 1.0 + k1 * r2 + k2 * r4
    dx = 2.0 * p1 * mx * my + p2 * (r2 + 2.0 * mx * mx)
    dy = p1 * (r2 + 2.0 * my * my) + 2.0 * p2 * mx * my
    mx_d = mx * rad + dx
    my_d = my * rad + dy

    u_src = gamma1 * mx_d + u0
    v_src = gamma2 * my_d + v0

    # Normalize to [-1, 1] for F.grid_sample(..., align_corners=True)
    u_norm = 2.0 * (u_src / max(W - 1, 1)) - 1.0
    v_norm = 2.0 * (v_src / max(H - 1, 1)) - 1.0
    grid = np.stack([u_norm, v_norm], axis=-1).astype(np.float32)[None, ...]  # (1, H, W, 2)
    return torch.from_numpy(grid), K_rect


def rectify_image_with_grid(rgb_hwc_uint8: np.ndarray, remap_grid: torch.Tensor) -> np.ndarray:
    """Rectify an (H, W, 3) uint8 image using precomputed `remap_grid` -> (H, W, 3) uint8."""
    t = torch.from_numpy(rgb_hwc_uint8).permute(2, 0, 1).unsqueeze(0).float()
    rect = F.grid_sample(t, remap_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return rect.squeeze(0).permute(1, 2, 0).clamp(0.0, 255.0).byte().numpy()
