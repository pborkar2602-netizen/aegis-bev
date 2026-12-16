"""Continuous-time CPU reference implementation of IMU preintegration and LiDAR point deskewing.

This module defines the exact mathematical specification for `csrc/kernels/imu_deskew.cu`:
1. Preintegrate 200 Hz IMU samples over sweep window [t_start, t_end] into knot states
   (t_k, R_{0<-k}, v_{0<-k}, p_{0<-k}) relative to the sweep start IMU frame.
2. For each raw LiDAR point p_i captured at timestamp tau_i in [t_start, t_end], binary-search
   the bounding IMU knots, interpolate pose T_{0<-tau_i} via SO(3) SLERP + kinematic position
   interpolation, and transform p_i into the sweep-end LiDAR frame t_end.
"""

from __future__ import annotations

import torch

from .lie import se3_inverse, so3_exp, so3_slerp


def preintegrate_imu_knots(
    imu_times: torch.Tensor,
    imu_omega: torch.Tensor,
    imu_accel: torch.Tensor,
    initial_vel_imu0: torch.Tensor | None = None,
    gravity_imu0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preintegrate IMU angular velocity and specific force over a single ~100 ms LiDAR sweep.

    Args:
        imu_times: (K,) monotonically increasing timestamps [s] covering [t_start, t_end].
        imu_omega: (K, 3) bias-corrected angular velocity in IMU body frame [rad/s].
        imu_accel: (K, 3) bias-corrected linear acceleration in IMU body frame [m/s^2].
        initial_vel_imu0: Optional (3,) initial velocity at t_0 expressed in IMU(t_0) frame [m/s].
        gravity_imu0: Optional (3,) gravity vector expressed in IMU(t_0) frame [m/s^2].
                      If None, assumes `imu_accel` already has gravity compensated (or 0-g short-horizon).

    Returns:
        R_0_from_k: (K, 3, 3) rotation mapping IMU(t_k) -> IMU(t_0).
        v_0_k:      (K, 3) velocity at t_k expressed in IMU(t_0) [m/s].
        p_0_from_k: (K, 3) position of IMU(t_k) origin expressed in IMU(t_0) [m].
    """
    if imu_times.ndim != 1 or imu_times.numel() < 2:
        raise ValueError("imu_times must be 1D with at least 2 samples covering the sweep")

    K = imu_times.numel()
    device = imu_times.device
    dtype = torch.float64  # Reference integration runs in FP64 for ground-truth parity

    times = imu_times.to(dtype)
    omega = imu_omega.to(dtype)
    accel = imu_accel.to(dtype)

    R_list = [torch.eye(3, dtype=dtype, device=device)]
    v_curr = (
        initial_vel_imu0.to(dtype=dtype, device=device).clone()
        if initial_vel_imu0 is not None
        else torch.zeros(3, dtype=dtype, device=device)
    )
    g_vec = (
        gravity_imu0.to(dtype=dtype, device=device)
        if gravity_imu0 is not None
        else torch.zeros(3, dtype=dtype, device=device)
    )
    p_curr = torch.zeros(3, dtype=dtype, device=device)

    v_list = [v_curr.clone()]
    p_list = [p_curr.clone()]

    for k in range(K - 1):
        dt = times[k + 1] - times[k]
        if dt < 0:
            raise ValueError("imu_times must be monotonically non-decreasing")
        # Midpoint angular velocity and linear acceleration over [t_k, t_{k+1}]
        w_mid = 0.5 * (omega[k] + omega[k + 1])
        R_curr = R_list[-1]
        dR = so3_exp(w_mid * dt)
        R_next = R_curr @ dR

        a_0_start = R_curr @ accel[k] + g_vec
        a_0_end = R_next @ accel[k + 1] + g_vec
        a_mid = 0.5 * (a_0_start + a_0_end)

        p_next = p_curr + v_curr * dt + 0.5 * a_mid * (dt * dt)
        v_next = v_curr + a_mid * dt

        R_list.append(R_next)
        v_list.append(v_next)
        p_list.append(p_next)
        v_curr = v_next
        p_curr = p_next

    out_dtype = imu_omega.dtype if imu_omega.dtype in (torch.float32, torch.float64) else torch.float32
    return (
        torch.stack(R_list, dim=0).to(out_dtype),
        torch.stack(v_list, dim=0).to(out_dtype),
        torch.stack(p_list, dim=0).to(out_dtype),
    )


def deskew_lidar_sweep_cpu(
    points_xyz: torch.Tensor,
    point_times: torch.Tensor,
    imu_times: torch.Tensor,
    imu_omega: torch.Tensor,
    imu_accel: torch.Tensor,
    T_imu_from_lidar: torch.Tensor | None = None,
    initial_vel_imu0: torch.Tensor | None = None,
    gravity_imu0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Undistort raw LiDAR sweep points (N, 3) to the sweep-end LiDAR frame (t_end = imu_times[-1]).

    Matches the shared-memory knot binary-search + SO(3) SLERP interpolation kernel design
    for `csrc/kernels/imu_deskew.cu`.
    """
    if points_xyz.numel() == 0:
        return points_xyz.clone()

    work_dtype = torch.float64
    device = points_xyz.device

    pts = points_xyz.to(work_dtype)
    p_times = point_times.to(work_dtype)
    k_times = imu_times.to(work_dtype)

    R_0_k, _, p_0_k = preintegrate_imu_knots(
        k_times,
        imu_omega.to(work_dtype),
        imu_accel.to(work_dtype),
        initial_vel_imu0=initial_vel_imu0,
        gravity_imu0=gravity_imu0,
    )

    # Clamp point timestamps safely inside [t_start, t_end]
    p_times_clamped = torch.clamp(p_times, min=float(k_times[0]), max=float(k_times[-1]))

    # Binary search knot interval [idx0, idx1] for every point
    idx1 = torch.searchsorted(k_times, p_times_clamped, right=True)
    idx1 = torch.clamp(idx1, min=1, max=k_times.numel() - 1)
    idx0 = idx1 - 1

    t0 = k_times[idx0]
    t1 = k_times[idx1]
    denom = torch.clamp(t1 - t0, min=1e-9)
    alpha = ((p_times_clamped - t0) / denom).clamp(0.0, 1.0)  # (N,)

    R0 = R_0_k[idx0]  # (N, 3, 3)
    R1 = R_0_k[idx1]  # (N, 3, 3)
    R_0_tau = so3_slerp(R0, R1, alpha)  # (N, 3, 3)
    p_0_tau = (1.0 - alpha.unsqueeze(-1)) * p_0_k[idx0] + alpha.unsqueeze(-1) * p_0_k[idx1]  # (N, 3)

    # Pose at sweep end t_end (last knot)
    R_0_end = R_0_k[-1]  # (3, 3)
    p_0_end = p_0_k[-1]  # (3,)
    R_end_0 = R_0_end.transpose(-1, -2)

    if T_imu_from_lidar is None:
        T_il = torch.eye(4, dtype=work_dtype, device=device)
    else:
        T_il = T_imu_from_lidar.to(device=device, dtype=work_dtype)
    T_li = se3_inverse(T_il)

    R_il, t_il = T_il[:3, :3], T_il[:3, 3]
    R_li, t_li = T_li[:3, :3], T_li[:3, 3]

    # Step 1: LiDAR(tau_i) -> IMU(tau_i)
    pts_imu_tau = pts @ R_il.transpose(-1, -2) + t_il
    # Step 2: IMU(tau_i) -> IMU(t_0)
    pts_imu_0 = torch.bmm(R_0_tau, pts_imu_tau.unsqueeze(-1)).squeeze(-1) + p_0_tau
    # Step 3: IMU(t_0) -> IMU(t_end)
    pts_imu_end = (pts_imu_0 - p_0_end) @ R_end_0.transpose(-1, -2)
    # Step 4: IMU(t_end) -> LiDAR(t_end)
    pts_lidar_end = pts_imu_end @ R_li.transpose(-1, -2) + t_li

    return pts_lidar_end.to(points_xyz.dtype)
