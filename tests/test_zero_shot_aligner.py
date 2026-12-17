"""Unit tests for zero-shot 3D outline & surface alignment."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np
import torch

PY_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from aegis_bev.math_se3 import canonical_cam_rdf_from_lidar_flu, se3_exp


def _se3_err(T_a: torch.Tensor, T_b: torch.Tensor) -> tuple[float, float]:
    T_e = T_a @ torch.linalg.inv(T_b)
    tr = torch.clamp((torch.trace(T_e[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
    rot_deg = float(torch.rad2deg(torch.acos(tr)).item())
    trans_m = float(torch.linalg.norm(T_e[:3, 3]).item())
    return rot_deg, trans_m
from aegis_bev.zero_shot import (
    ZeroShotOutlineAligner,
    extract_camera_geometry,
    extract_lidar_features,
    render_before_after_png,
)


def _make_synthetic_box_scene() -> tuple[np.ndarray, torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    """Create a 3D box + ground scene with consistent RGB, inv_depth, and LiDAR cloud."""
    h, w = 160, 256
    K = np.array([[220.0, 0.0, 128.0], [0.0, 220.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    T_gt = canonical_cam_rdf_from_lidar_flu().matrix.numpy().astype(np.float32)

    # Depth map: background at 18m, foreground box at 6m in center, ground slope below
    depth = np.full((h, w), 18.0, dtype=np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    ground_mask = ys > 105
    depth[ground_mask] = np.clip(18.0 - (ys[ground_mask] - 105) * 0.22, 3.0, 18.0)
    box_mask = (xs >= 88) & (xs <= 168) & (ys >= 42) & (ys <= 122)
    depth[box_mask] = 6.0
    pillar_mask = (xs >= 32) & (xs <= 56) & (ys >= 30) & (ys <= 135)
    depth[pillar_mask] = 2.8

    inv_depth = (1.0 / depth - 1.0 / 18.0) / (1.0 / 2.8 - 1.0 / 18.0)
    inv_depth = np.clip(inv_depth, 0.0, 1.0).astype(np.float32)

    rgb = np.full((h, w, 3), 65, dtype=np.uint8)
    rgb[ground_mask] = np.array([95, 95, 100], dtype=np.uint8)
    rgb[box_mask] = np.array([210, 130, 80], dtype=np.uint8)
    rgb[pillar_mask] = np.array([80, 190, 210], dtype=np.uint8)

    # Backproject dense pixels in camera RDF and transform to LiDAR FLU
    Z = depth[::2, ::2].reshape(-1)
    u = xs[::2, ::2].reshape(-1).astype(np.float32)
    v = ys[::2, ::2].reshape(-1).astype(np.float32)
    X = (u - K[0, 2]) / K[0, 0] * Z
    Y = (v - K[1, 2]) / K[1, 1] * Z
    pts_cam = np.stack([X, Y, Z, np.ones_like(Z)], axis=-1)
    T_lc = np.linalg.inv(T_gt)
    pts_lidar = (pts_cam @ T_lc.T)[:, :3]
    pts_xyzi = np.concatenate([pts_lidar, np.ones((pts_lidar.shape[0], 1), dtype=np.float32)], axis=-1)
    return rgb, torch.from_numpy(inv_depth), K, T_gt, pts_xyzi


def test_zero_shot_aligner_recovers_knock_and_locks_blackout(tmp_path: Path) -> None:
    rgb, inv_depth, K, T_gt, pts_xyzi = _make_synthetic_box_scene()
    cam = extract_camera_geometry(rgb, K, device="cpu", inv_depth_override=inv_depth)
    lidar = extract_lidar_features(pts_xyzi, device="cpu", max_points=4096)

    # Inject a 6-deg / 18-cm knock
    xi_knock = torch.tensor([[0.12, -0.09, 0.10, math.radians(3.5), math.radians(-4.0), math.radians(2.5)]])
    T_knock = (se3_exp(xi_knock)[0] @ torch.from_numpy(T_gt)).float()

    aligner = ZeroShotOutlineAligner(coarse_rot_deg=8.0, coarse_trans_m=0.25, coarse_samples=192, fine_steps=30)
    res = aligner.align(lidar, cam, torch.from_numpy(K), T_knock, img_hw=rgb.shape[:2], seed=7)

    rot_before, trans_before = _se3_err(T_knock, torch.from_numpy(T_gt))
    rot_after, trans_after = _se3_err(res.T_healed, torch.from_numpy(T_gt))
    assert rot_after < rot_before * 0.45
    assert trans_after < trans_before * 0.75

    # Visual comparison PNG generation
    out_png = render_before_after_png(
        tmp_path / "poc_compare.png",
        rgb,
        pts_xyzi[:, :3],
        K,
        T_knock.numpy(),
        res.T_healed.numpy(),
        T_gt,
        cam.edge_fine[0, 0].numpy(),
        f"Before ({rot_before:.1f} deg)",
        f"After ({rot_after:.2f} deg)",
    )
    assert out_png.exists() and out_png.stat().st_size > 5000

    # Total blackout must lock all 6 knobs with zero drift
    cam_dark = extract_camera_geometry(np.zeros_like(rgb), K, device="cpu")
    res_dark = aligner.align(lidar, cam_dark, torch.from_numpy(K), T_knock, img_hw=rgb.shape[:2])
    assert len(res_dark.locked_axes) == 6
    assert torch.allclose(res_dark.T_healed, T_knock)
