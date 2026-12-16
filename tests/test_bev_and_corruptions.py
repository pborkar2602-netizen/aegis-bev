"""Tests for multi-scan raycast BEV supervision and physical sensor corruption curriculum."""

from __future__ import annotations

import numpy as np
import torch

from aegis_bev.math_se3 import canonical_cam_rdf_from_lidar_flu, se3_exp
from aegis_bev.subt_mrs import (
    BevConfig,
    PhysicalCorruptionCurriculum,
    accumulate_pose_registered_submap,
    build_mei_to_pinhole_remap_grid,
    build_raycast_bev_targets,
    decode_vlp16_packets,
    rectify_image_with_grid,
)


def test_raycast_bev_marks_free_obstacle_and_occluded_shadow() -> None:
    """Verify raycasting labels corridor free space (0), wall/boulder hazard (2), and occluded shadow (255)."""
    cfg = BevConfig()

    # Create flat traversable floor out to x = 15m across y in [-3m, +3m]
    xs = torch.linspace(0.6, 15.0, 90)
    ys = torch.linspace(-3.0, 3.0, 40)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    floor_pts = torch.stack([gx.reshape(-1), gy.reshape(-1), torch.full((gx.numel(),), -0.8)], dim=-1)

    # Place a solid 0.8m tall rigid hazard wall at x = 6.0m across y in [-0.6m, +0.6m]
    wy = torch.linspace(-0.6, 0.6, 20)
    wz = torch.linspace(-0.8, 0.2, 15)
    gwy, gwz = torch.meshgrid(wy, wz, indexing="ij")
    wall_pts = torch.stack([torch.full((gwy.numel(),), 6.0), gwy.reshape(-1), gwz.reshape(-1)], dim=-1)

    # Remove floor hits behind the wall shadow (x > 6.2m, |y| < 0.4m) as a real occluded LiDAR would
    behind_wall = (floor_pts[:, 0] > 6.2) & (floor_pts[:, 1].abs() < 0.5)
    visible_floor = floor_pts[~behind_wall]
    scan0 = torch.cat([visible_floor, wall_pts], dim=0)

    # Register two frames shifted by 1.0m in world X
    T_w_0 = torch.eye(4)
    T_w_1 = se3_exp(torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    scan1_in_1 = scan0.clone()
    scan1_in_1[:, 0] -= 1.0  # Same world geometry observed 1m forward

    submap = accumulate_pose_registered_submap([scan0, scan1_in_1], [T_w_0, T_w_1], ref_idx=0)
    targets = build_raycast_bev_targets(submap, cfg=cfg)

    # Check cell in front of wall (x = 3.0m, y = 0.0m) -> Safe Traversable (0)
    ix_free = int((3.0 - cfg.x_min) / cfg.resolution)
    iy_mid = int((0.0 - cfg.y_min) / cfg.resolution)
    assert int(targets["traversability"][ix_free, iy_mid].item()) == 0
    assert bool(targets["observed_mask"][ix_free, iy_mid].item()) is True

    # Check wall cell (x = 6.0m, y = 0.0m) -> Rigid Hazard (2) & Occupancy (1.0)
    ix_wall = int((6.0 - cfg.x_min) / cfg.resolution)
    assert int(targets["traversability"][ix_wall, iy_mid].item()) == 2
    assert float(targets["occupancy"][ix_wall, iy_mid].item()) == 1.0

    # Check occluded shadow behind wall (x = 10.0m, y = 0.0m) -> Unobserved (255)
    ix_occ = int((10.0 - cfg.x_min) / cfg.resolution)
    assert int(targets["traversability"][ix_occ, iy_mid].item()) == 255
    assert bool(targets["observed_mask"][ix_occ, iy_mid].item()) is False


def test_physical_corruption_curriculum_exact_se3_knock_and_bounds() -> None:
    curriculum = PhysicalCorruptionCurriculum()
    gen = torch.Generator().manual_seed(42)

    rgb = torch.rand((3, 128, 160), generator=gen)
    pts = torch.randn((512, 4), generator=gen)
    pts[:, 3] = pts[:, 3].sigmoid()
    T_gt = canonical_cam_rdf_from_lidar_flu().matrix

    T_pert, xi_target = curriculum.inject_extrinsic_knock(
        T_gt, max_rot_deg=5.0, max_trans_m=0.10, generator=gen
    )
    T_recovered = se3_exp(xi_target) @ T_pert
    assert torch.allclose(T_recovered, T_gt, atol=1e-5)

    for step in range(10):
        sample = curriculum(rgb, pts, T_gt, severity=1.0, generator=gen)
        assert sample.rgb.shape == (3, 128, 160)
        assert float(sample.rgb.min().item()) >= 0.0
        assert float(sample.rgb.max().item()) <= 1.0
        assert torch.isfinite(sample.points).all()
        assert torch.allclose(se3_exp(sample.xi_target) @ sample.T_cam_from_lidar_pert, T_gt, atol=1e-5)
        assert step >= 0


def test_vlp16_packet_decoder_and_mei_rectifier() -> None:
    """Verify VLP-16 packet decoding geometry/timing and MEI-to-pinhole rectification."""
    pkt = bytearray(1206)
    # Block 0: 0xFF 0xEE, azimuth = 90.00 deg (9000 = 0x2328)
    pkt[0], pkt[1] = 0xFF, 0xEE
    pkt[2], pkt[3] = 0x28, 0x23
    # Channel 0 (elev=-15 deg): distance = 10.0m -> 5000 (0x1388), intensity = 200
    pkt[4], pkt[5], pkt[6] = 0x88, 0x13, 200
    # Block 1: azimuth = 90.20 deg (9020 = 0x233C)
    pkt[100], pkt[101] = 0xFF, 0xEE
    pkt[102], pkt[103] = 0x3C, 0x23

    pts = decode_vlp16_packets([bytes(pkt)], packet_rel_times_sec=[0.01])
    assert pts.shape[0] == 1 and pts.shape[1] == 5
    # At az=90 deg, elev=-15 deg, range=10m: x = 10*cos(-15), y ~= 0, z = 10*sin(-15)
    assert abs(float(pts[0, 0]) - 10.0 * float(np.cos(np.deg2rad(-15.0)))) < 1e-2
    assert abs(float(pts[0, 1])) < 1e-2
    assert abs(float(pts[0, 2]) - 10.0 * float(np.sin(np.deg2rad(-15.0)))) < 1e-2
    assert float(pts[0, 4]) >= 0.01 - 1e-6

    grid, K_rect = build_mei_to_pinhole_remap_grid(
        image_hw=(120, 160),
        xi=1.59,
        k1=-0.047,
        k2=0.28,
        p1=0.0004,
        p2=-0.00015,
        gamma1=771.6,
        gamma2=688.8,
        u0=80.0,
        v0=60.0,
        pinhole_fx=160.0,
        pinhole_fy=160.0,
    )
    assert K_rect.shape == (3, 3)
    img = np.full((120, 160, 3), 128, dtype=np.uint8)
    rect = rectify_image_with_grid(img, grid)
    assert rect.shape == (120, 160, 3)
    assert rect.dtype == np.uint8
