"""Unit tests for Aegis-4D LiDAR-anchored 3DGS, Stage 2 sub-pixel refiner, and paint gate."""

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
from aegis_bev.splat_4d import (
    SplatPoseRefiner,
    build_lidar_gaussian_map,
    export_gaussian_ply,
    observability_gated_paint,
    render_gaussians,
)


def _se3_err(T_a: torch.Tensor, T_b: torch.Tensor) -> tuple[float, float]:
    T_e = T_a @ torch.linalg.inv(T_b)
    tr = torch.clamp((torch.trace(T_e[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
    return float(torch.rad2deg(torch.acos(tr)).item()), float(torch.linalg.norm(T_e[:3, 3]).item())


def test_aegis4d_stage2_refiner_and_blackout_paint_gate(tmp_path: Path) -> None:
    h, w = 128, 192
    K = np.array([[180.0, 0.0, 96.0], [0.0, 180.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    T_gt = canonical_cam_rdf_from_lidar_flu().matrix.numpy().astype(np.float32)

    ys, xs = np.mgrid[0:h, 0:w]
    depth = np.full((h, w), 14.0, dtype=np.float32)
    box = (xs >= 55) & (xs <= 135) & (ys >= 30) & (ys <= 105)
    depth[box] = 5.0
    rgb = np.full((h, w, 3), 45, dtype=np.uint8)
    rgb[:, :, 2] = 90
    rgb[box] = np.array([230, 120, 40], dtype=np.uint8)
    rgb[(xs >= 75) & (xs <= 115) & (ys >= 48) & (ys <= 85)] = np.array([40, 220, 160], dtype=np.uint8)

    Z = depth[::2, ::2].reshape(-1)
    u = xs[::2, ::2].reshape(-1).astype(np.float32)
    v = ys[::2, ::2].reshape(-1).astype(np.float32)
    X = (u - K[0, 2]) / K[0, 0] * Z
    Y = (v - K[1, 2]) / K[1, 1] * Z
    pts_cam = np.stack([X, Y, Z, np.ones_like(Z)], axis=-1)
    pts_lid = (pts_cam @ np.linalg.inv(T_gt).T)[:, :3]
    pts_xyzi = np.concatenate([pts_lid, np.ones((pts_lid.shape[0], 1), dtype=np.float32)], axis=-1)

    gmap = build_lidar_gaussian_map(rgb, pts_xyzi, K, T_gt, device="cpu", max_gaussians=1200)
    assert gmap.xyz.shape[0] > 500

    # Stage 1 handoff residual (~1.8 deg / 6 cm)
    xi_s1 = torch.tensor([[0.04, -0.03, 0.03, math.radians(1.1), math.radians(-1.2), math.radians(0.8)]])
    T_s1 = (se3_exp(xi_s1)[0] @ torch.from_numpy(T_gt)).float()

    refiner = SplatPoseRefiner(steps=20, lr=0.02, render_hw=(64, 96))
    res = refiner.refine(gmap, rgb, torch.from_numpy(K), T_s1, grad_energy=0.05)

    r_bef, t_bef = _se3_err(T_s1, torch.from_numpy(T_gt))
    r_aft, t_aft = _se3_err(res.T_locked, torch.from_numpy(T_gt))
    assert r_aft < r_bef * 0.50
    assert res.psnr_after > res.psnr_before + 1.0

    # Observability-gated paint must freeze RGB under total blackout
    gmap_dark, did_paint = observability_gated_paint(
        gmap, np.zeros_like(rgb), K, T_gt, grad_energy=1e-6
    )
    assert not did_paint
    assert torch.allclose(gmap_dark.rgb, gmap.rgb)

    ply_path = export_gaussian_ply(gmap, tmp_path / "test_splat.ply")
    assert ply_path.exists() and ply_path.stat().st_size > 1000
