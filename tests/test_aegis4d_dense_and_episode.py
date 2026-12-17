"""Unit tests for Milestone 2 multi-keyframe dense 3DGS, ICP, and photometric gate."""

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
    build_dense_multiframe_gaussians,
    compute_psnr,
    photometric_gate_select,
    register_lidar_icp,
    render_gaussians,
    train_gaussian_map,
)


def test_icp_dense_map_training_and_photometric_gate() -> None:
    rng = np.random.default_rng(7)
    # 3D cloud with non-planar structure
    pts_a = rng.uniform(-4.0, 4.0, (512, 3)).astype(np.float32)
    pts_a[:, 0] += 8.0
    xi_true = torch.tensor([[0.15, -0.08, 0.04, 0.0, 0.0, math.radians(3.0)]])
    T_true = se3_exp(xi_true)[0]
    pts_b = (torch.from_numpy(pts_a) @ T_true[:3, :3].t() + T_true[:3, 3]).numpy()

    T_est = register_lidar_icp(torch.from_numpy(pts_a), torch.from_numpy(pts_b), iters=18)
    t_err = float(torch.linalg.norm(T_est[:3, 3] - T_true[:3, 3]).item())
    assert t_err < 0.05

    # Multi-frame dense Gaussian map + photometric training
    h, w = 96, 144
    K = np.array([[140.0, 0.0, 72.0], [0.0, 140.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    T_cl = canonical_cam_rdf_from_lidar_flu().matrix.numpy().astype(np.float32)
    frames = []
    world_poses = []
    for i in range(3):
        img = np.full((h, w, 3), 50, dtype=np.uint8)
        img[24:72, 42:102] = np.array([220, 110, 50], dtype=np.uint8)
        pts = np.zeros((768, 4), dtype=np.float32)
        pts[:, 0] = rng.uniform(3.5, 10.0, 768)
        pts[:, 1] = rng.uniform(-2.5, 2.5, 768)
        pts[:, 2] = rng.uniform(-0.8, 1.0, 768)
        pts[:, 3] = 0.5
        frames.append((img, pts, K, T_cl))
        Tw = np.eye(4, dtype=np.float32)
        Tw[0, 3] = 0.1 * i
        world_poses.append(Tw)

    gmap, T_wl = build_dense_multiframe_gaussians(frames, device="cpu", max_gaussians=900, world_poses_lidar=world_poses)
    tgt = torch.from_numpy(frames[0][0]).float().permute(2, 0, 1) / 255.0
    rgb0, _, _ = render_gaussians(gmap, torch.from_numpy(K), torch.from_numpy(T_cl), (h, w), (h, w))
    psnr0 = compute_psnr(rgb0, tgt)

    gmap_tr = train_gaussian_map(gmap, frames, T_wl, steps=12, lr=0.05, render_hw=(h, w), max_gaussians_render=900)
    rgb1, _, _ = render_gaussians(gmap_tr, torch.from_numpy(K), torch.from_numpy(T_cl), (h, w), (h, w))
    psnr1 = compute_psnr(rgb1, tgt)
    assert psnr1 >= psnr0 - 0.1

    # Photometric gate: must reject a bad 20-deg Stage 1 jump relative to GT
    T_gt_t = torch.from_numpy(T_cl)
    T_bad = se3_exp(torch.tensor([[0.0, 0.0, 0.0, math.radians(20.0), 0.0, 0.0]]))[0] @ T_gt_t
    T_sel, accepted = photometric_gate_select(gmap_tr, frames[0][0], torch.from_numpy(K), T_gt_t, T_bad, render_hw=(48, 72))
    assert not accepted
    assert torch.allclose(T_sel, T_gt_t)
