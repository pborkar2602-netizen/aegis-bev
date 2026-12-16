"""Unit and analytical Jacobian verification tests for SO(3)/SE(3), coordinate frames, and IMU deskewing."""

from __future__ import annotations

import math
import pytest
import torch

from aegis_bev.math_se3 import (
    FrameId,
    TaggedSE3,
    canonical_cam_rdf_from_lidar_flu,
    damped_se3_update,
    deskew_lidar_sweep_cpu,
    project_lidar_to_image,
    se3_adjoint,
    se3_exp,
    se3_hat,
    se3_inverse,
    se3_log,
    se3_vee,
    so3_exp,
    so3_hat,
    so3_log,
    so3_vee,
)


def test_so3_se3_roundtrip_across_singularities() -> None:
    """Verify exp/log roundtrips at exact 0, Taylor regime (1e-7), moderate angles, and near pi."""
    angles_vecs = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1e-7, -2e-7, 1.5e-7],
            [3e-5, 1e-5, -4e-5],
            [0.35, -0.42, 0.28],
            [(math.pi - 2e-4), 0.0, 0.0],
            [0.0, -(math.pi - 3e-4), 0.0],
        ],
        dtype=torch.float64,
    )
    R = so3_exp(angles_vecs)
    # Check orthogonality R @ R^T = I and det(R) = +1
    eye3 = torch.eye(3, dtype=torch.float64).expand_as(R)
    assert torch.allclose(R @ R.transpose(-1, -2), eye3, atol=1e-10)
    assert torch.allclose(torch.linalg.det(R), torch.ones(R.shape[0], dtype=torch.float64), atol=1e-10)

    phi_rec = so3_log(R)
    R_rec = so3_exp(phi_rec)
    assert torch.allclose(R_rec, R, atol=1e-7)

    rho = torch.linspace(-0.25, 0.25, steps=angles_vecs.shape[0] * 3, dtype=torch.float64).view(-1, 3)
    xi = torch.cat([rho, angles_vecs], dim=-1)
    T = se3_exp(xi)
    xi_rec = se3_log(T)
    T_rec = se3_exp(xi_rec)
    assert torch.allclose(T_rec, T, atol=1e-7)
    assert torch.allclose(se3_vee(se3_hat(xi)), xi, atol=1e-12)
    assert torch.allclose(so3_vee(so3_hat(angles_vecs)), angles_vecs, atol=1e-12)


def test_se3_exp_autograd_gradcheck_at_zero_and_nonzero() -> None:
    """Analytical Jacobian via autograd must match central finite differences even at identity xi = 0."""
    xi_zero = torch.zeros((2, 6), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(se3_exp, (xi_zero,), eps=1e-6, atol=1e-5, rtol=1e-4)

    xi_tiny = torch.tensor([[0.05, -0.02, 0.01, 2e-5, -3e-5, 1e-5]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(se3_exp, (xi_tiny,), eps=1e-6, atol=1e-5, rtol=1e-4)

    xi_reg = torch.tensor([[0.12, -0.08, 0.04, 0.25, -0.18, 0.31]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(se3_exp, (xi_reg,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_se3_adjoint_identity() -> None:
    """Verify Lie-group Adjoint identity: exp((Ad(T) @ xi)^) == T @ exp(xi^) @ T^{-1}."""
    T = se3_exp(torch.tensor([0.3, -0.2, 0.5, 0.4, -0.25, 0.15], dtype=torch.float64))
    xi = torch.tensor([-0.08, 0.11, -0.04, -0.12, 0.22, -0.09], dtype=torch.float64)

    lhs = se3_exp(se3_adjoint(T) @ xi)
    rhs = T @ se3_exp(xi) @ se3_inverse(T)
    assert torch.allclose(lhs, rhs, atol=1e-9)


def test_online_damped_se3_convergence_under_3deg_knock() -> None:
    """Simulate a 3.5-deg mount knock and verify damped online SE(3) updates converge in ~15 frames."""
    T_gt = canonical_cam_rdf_from_lidar_flu(translation_cam_m=(0.05, -0.04, 0.12)).matrix
    deg35 = 3.5 * (math.pi / 180.0)
    xi_knock = torch.tensor([0.06, -0.04, 0.03, deg35, -deg35, 0.5 * deg35], dtype=torch.float32)
    T_curr = se3_exp(xi_knock) @ T_gt

    for _ in range(18):
        # Residual twist that ideal alignment head predicts on current decalibrated T_curr
        xi_pred = se3_log(T_gt @ se3_inverse(T_curr))
        T_curr = damped_se3_update(T_curr, xi_pred, alpha=0.25)

    res_xi = se3_log(T_gt @ se3_inverse(T_curr))
    rot_err_deg = float(torch.linalg.norm(res_xi[3:]).item() * (180.0 / math.pi))
    trans_err_cm = float(torch.linalg.norm(res_xi[:3]).item() * 100.0)
    assert rot_err_deg < 0.05
    assert trans_err_cm < 0.10
    assert abs(float(torch.linalg.det(T_curr[:3, :3]).item()) - 1.0) < 1e-5


def test_strict_coordinate_frame_chain_and_projection() -> None:
    """Verify RDF <-> FLU axis conventions and compile/runtime rejection of invalid frame chains."""
    T_cl = canonical_cam_rdf_from_lidar_flu()
    pts_lidar = torch.tensor(
        [
            [10.0, 0.0, 0.0],   # 10m straight ahead -> optical center (cx, cy), depth=10m
            [10.0, 2.0, 0.0],   # 2m left -> u < cx
            [10.0, 0.0, 1.5],   # 1.5m up -> v < cy
            [-5.0, 0.0, 0.0],   # Behind sensor -> invalid
        ],
        dtype=torch.float32,
    )
    pts_cam = T_cl.transform_points(pts_lidar, frame=FrameId.LIDAR_FLU)
    assert torch.allclose(pts_cam[0], torch.tensor([0.0, 0.0, 10.0]))
    assert torch.allclose(pts_cam[1], torch.tensor([-2.0, 0.0, 10.0]))
    assert torch.allclose(pts_cam[2], torch.tensor([0.0, -1.5, 10.0]))

    # Attempting to compose mismatched frames must raise ValueError immediately
    T_bad = TaggedSE3(matrix=torch.eye(4), dst=FrameId.WORLD, src=FrameId.IMU_BODY)
    with pytest.raises(ValueError, match="Coordinate frame chain mismatch"):
        _ = T_cl @ T_bad

    K = torch.tensor([[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]])
    uv, depth, valid = project_lidar_to_image(pts_lidar, T_cl.matrix, K, image_hw=(480, 640))
    assert valid.tolist() == [True, True, True, False]
    assert torch.allclose(uv[0], torch.tensor([320.0, 240.0]), atol=1e-4)
    assert uv[1, 0] < 320.0 and uv[2, 1] < 240.0
    assert float(depth[0].item()) == pytest.approx(10.0)


def test_continuous_time_imu_deskewing_eliminates_motion_smear() -> None:
    """Simulate a 100ms sweep in a tunnel under 2.5 rad/s yaw + forward motion + lever arm."""
    dt_sweep = 0.10
    num_imu = 21  # 200 Hz over 100 ms -> 5 ms steps
    imu_times = torch.linspace(0.0, dt_sweep, num_imu, dtype=torch.float64)

    wz = 2.5  # rad/s aggressive yaw turn
    vx = 3.0  # m/s forward constant body speed -> centripetal accel a_y = wz * vx
    imu_omega = torch.tensor([[0.0, 0.0, wz]], dtype=torch.float64).repeat(num_imu, 1)
    # In rotating body frame with constant body velocity v_b = [vx, 0, 0]^T, world accel is:
    # a_body = dv_b/dt + omega x v_b = [0, wz * vx, 0]^T (gravity already compensated)
    imu_accel = torch.tensor([[0.0, wz * vx, 0.0]], dtype=torch.float64).repeat(num_imu, 1)
    v0_imu = torch.tensor([vx, 0.0, 0.0], dtype=torch.float64)

    # Non-trivial lever arm between IMU and LiDAR
    T_imu_from_lidar = se3_exp(torch.tensor([0.12, -0.05, 0.08, 0.05, -0.03, 0.10], dtype=torch.float64))
    T_lidar_from_imu = se3_inverse(T_imu_from_lidar)

    # True static world wall points along y_world = 3.0m
    N = 400
    pts_world = torch.stack(
        [
            torch.linspace(2.0, 14.0, N, dtype=torch.float64),
            torch.full((N,), 3.0, dtype=torch.float64),
            torch.linspace(-0.5, 1.0, N, dtype=torch.float64),
        ],
        dim=-1,
    )
    point_times = torch.linspace(0.0, dt_sweep, N, dtype=torch.float64)

    # Exact analytical world pose T_{world <- imu(t)} for constant body twist xi_b = [vx,0,0, 0,0,wz]
    xi_body_rate = torch.tensor([vx, 0.0, 0.0, 0.0, 0.0, wz], dtype=torch.float64)
    T_w_imu_tau = se3_exp(point_times.unsqueeze(-1) * xi_body_rate.unsqueeze(0))  # (N, 4, 4)
    T_w_lidar_tau = T_w_imu_tau @ T_imu_from_lidar
    T_lidar_tau_w = se3_inverse(T_w_lidar_tau)

    # Raw smeared points measured by spinning LiDAR at each point's capture timestamp tau_i
    raw_smeared = torch.bmm(
        T_lidar_tau_w[:, :3, :3], pts_world.unsqueeze(-1)
    ).squeeze(-1) + T_lidar_tau_w[:, :3, 3]

    # Ground-truth points expressed in sweep-end LiDAR frame t_end
    T_w_lidar_end = se3_exp(dt_sweep * xi_body_rate) @ T_imu_from_lidar
    T_lidar_end_w = se3_inverse(T_w_lidar_end)
    gt_end = pts_world @ T_lidar_end_w[:3, :3].T + T_lidar_end_w[:3, 3]

    raw_err_m = float(torch.linalg.norm(raw_smeared - gt_end, dim=-1).max().item())
    assert raw_err_m > 0.80  # Raw scan smears by > 80 cm!

    deskewed = deskew_lidar_sweep_cpu(
        points_xyz=raw_smeared.float(),
        point_times=point_times.float(),
        imu_times=imu_times.float(),
        imu_omega=imu_omega.float(),
        imu_accel=imu_accel.float(),
        T_imu_from_lidar=T_imu_from_lidar.float(),
        initial_vel_imu0=v0_imu.float(),
    )
    deskew_err_m = float(torch.linalg.norm(deskewed.double() - gt_end, dim=-1).max().item())
    assert deskew_err_m < 2e-3  # Undistorted error < 2 millimeters!
    assert T_lidar_from_imu.shape == (4, 4)
