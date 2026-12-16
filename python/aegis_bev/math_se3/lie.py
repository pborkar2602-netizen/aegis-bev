"""Differentiable SO(3) and SE(3) Lie algebra / Lie group operations in PyTorch.

Twist convention: xi = [rho, phi]^T in R^6, where:
  - rho in R^3 is the translational Lie algebra component
  - phi in R^3 is the rotational axis-angle vector in so(3)

All functions are arbitrarily batchable on leading dimensions and use smooth
4th-order Taylor expansions near ||phi|| -> 0 so both forward values and
analytical autograd Jacobians remain finite and exact at identity.
"""

from __future__ import annotations

import math
import torch

_SMALL_ANGLE_EPS = 1e-4


def so3_hat(phi: torch.Tensor) -> torch.Tensor:
    """Map axis-angle vector phi (..., 3) -> skew-symmetric matrix Phi (..., 3, 3)."""
    if phi.shape[-1] != 3:
        raise ValueError(f"Expected (..., 3) vector for so3_hat, got {phi.shape}")
    wx, wy, wz = phi.unbind(dim=-1)
    zeros = torch.zeros_like(wx)
    row0 = torch.stack([zeros, -wz, wy], dim=-1)
    row1 = torch.stack([wz, zeros, -wx], dim=-1)
    row2 = torch.stack([-wy, wx, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_vee(Phi: torch.Tensor) -> torch.Tensor:
    """Map skew-symmetric matrix Phi (..., 3, 3) -> vector phi (..., 3)."""
    if Phi.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (..., 3, 3) matrix for so3_vee, got {Phi.shape}")
    wx = 0.5 * (Phi[..., 2, 1] - Phi[..., 1, 2])
    wy = 0.5 * (Phi[..., 0, 2] - Phi[..., 2, 0])
    wz = 0.5 * (Phi[..., 1, 0] - Phi[..., 0, 1])
    return torch.stack([wx, wy, wz], dim=-1)


def _taylor_rodrigues_coeffs(theta_sq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (A, B, C) coefficients for SO(3)/SE(3) exp and left Jacobian safely for all theta."""
    # Safe non-zero denominator branch
    theta_safe = torch.sqrt(torch.clamp(theta_sq, min=_SMALL_ANGLE_EPS * _SMALL_ANGLE_EPS))
    theta_sq_safe = theta_safe * theta_safe

    A_std = torch.sin(theta_safe) / theta_safe
    B_std = (1.0 - torch.cos(theta_safe)) / theta_sq_safe
    C_std = (1.0 - A_std) / theta_sq_safe

    # 4th-order Taylor series in theta^2 around 0
    t2 = theta_sq
    t4 = t2 * t2
    A_tay = 1.0 - t2 / 6.0 + t4 / 120.0
    B_tay = 0.5 - t2 / 24.0 + t4 / 720.0
    C_tay = 1.0 / 6.0 - t2 / 120.0 + t4 / 5040.0

    small = theta_sq < (_SMALL_ANGLE_EPS * _SMALL_ANGLE_EPS)
    A = torch.where(small, A_tay, A_std)
    B = torch.where(small, B_tay, B_std)
    C = torch.where(small, C_tay, C_std)
    return A, B, C


def so3_exp(phi: torch.Tensor) -> torch.Tensor:
    """Exponential map exp(phi^) : R^3 -> SO(3) with smooth small-angle Taylor series."""
    orig_dtype = phi.dtype
    phi_f = phi.float() if orig_dtype in (torch.float16, torch.bfloat16) else phi

    theta_sq = (phi_f * phi_f).sum(dim=-1, keepdim=True).unsqueeze(-1)  # (..., 1, 1)
    A, B, _ = _taylor_rodrigues_coeffs(theta_sq)

    K = so3_hat(phi_f)
    K2 = K @ K
    eye = torch.eye(3, dtype=phi_f.dtype, device=phi_f.device).expand_as(K)
    R = eye + A * K + B * K2
    return R.to(orig_dtype)


def so3_left_jacobian(phi: torch.Tensor) -> torch.Tensor:
    """Left Jacobian V(phi) of SO(3) used in SE(3) exponential map: t = V(phi) @ rho."""
    orig_dtype = phi.dtype
    phi_f = phi.float() if orig_dtype in (torch.float16, torch.bfloat16) else phi

    theta_sq = (phi_f * phi_f).sum(dim=-1, keepdim=True).unsqueeze(-1)
    _, B, C = _taylor_rodrigues_coeffs(theta_sq)

    K = so3_hat(phi_f)
    K2 = K @ K
    eye = torch.eye(3, dtype=phi_f.dtype, device=phi_f.device).expand_as(K)
    V = eye + B * K + C * K2
    return V.to(orig_dtype)


def so3_left_jacobian_inv(phi: torch.Tensor) -> torch.Tensor:
    """Inverse left Jacobian V^{-1}(phi) of SO(3) used in SE(3) logarithm map."""
    orig_dtype = phi.dtype
    phi_f = phi.float() if orig_dtype in (torch.float16, torch.bfloat16) else phi

    theta_sq = (phi_f * phi_f).sum(dim=-1, keepdim=True).unsqueeze(-1)
    small = theta_sq < (_SMALL_ANGLE_EPS * _SMALL_ANGLE_EPS)

    theta_safe = torch.sqrt(torch.clamp(theta_sq, min=_SMALL_ANGLE_EPS * _SMALL_ANGLE_EPS))
    theta_sq_safe = theta_safe * theta_safe
    half_theta = 0.5 * theta_safe
    cot_half = torch.cos(half_theta) / torch.clamp(torch.sin(half_theta), min=1e-7)
    D_std = (1.0 - theta_safe * 0.5 * cot_half) / theta_sq_safe

    t2 = theta_sq
    t4 = t2 * t2
    D_tay = (1.0 / 12.0) + t2 / 720.0 + t4 / 30240.0
    D = torch.where(small, D_tay, D_std)

    K = so3_hat(phi_f)
    K2 = K @ K
    eye = torch.eye(3, dtype=phi_f.dtype, device=phi_f.device).expand_as(K)
    V_inv = eye - 0.5 * K + D * K2
    return V_inv.to(orig_dtype)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Logarithm map log(R)^vee : SO(3) -> R^3, safe at both theta -> 0 and theta -> pi."""
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (..., 3, 3) rotation matrix, got {R.shape}")
    orig_dtype = R.dtype
    R_f = R.float() if orig_dtype in (torch.float16, torch.bfloat16) else R

    trace = R_f[..., 0, 0] + R_f[..., 1, 1] + R_f[..., 2, 2]
    cos_theta = torch.clamp(0.5 * (trace - 1.0), min=-1.0, max=1.0)

    # 0.5 * (R - R^T) = sin(theta) * u^, so so3_vee(0.5 * (R - R^T)) = sin(theta) * u
    vee_skew = so3_vee(0.5 * (R_f - R_f.transpose(-1, -2)))
    # Use atan2 instead of acos so backward is bounded everywhere (acos'(+-1) = -inf -> NaN)
    sin_norm = torch.sqrt((vee_skew * vee_skew).sum(dim=-1) + 1e-24)
    theta = torch.atan2(sin_norm, cos_theta)  # (...,) in [0, pi]
    sin_theta = torch.sin(theta)

    # Branch 1: Small angle (theta < 1e-4): theta / sin(theta) ~= 1 + theta^2 / 6 + 7 * theta^4 / 360
    t2 = theta * theta
    scale_small = 1.0 + t2 / 6.0 + (7.0 / 360.0) * (t2 * t2)
    scale_regular = theta / torch.clamp(sin_theta, min=1e-7)
    scale = torch.where(theta < _SMALL_ANGLE_EPS, scale_small, scale_regular)
    phi_reg = scale.unsqueeze(-1) * vee_skew

    # Branch 2: Near pi (theta > pi - 1e-3) where sin(theta) -> 0
    near_pi = theta > (math.pi - 1e-3)
    if near_pi.any():
        # Extract axis magnitude from diagonal of 0.5 * (R + I) = cos^2(theta/2) I + sin^2(theta/2) u u^T
        diag = torch.stack([R_f[..., 0, 0], R_f[..., 1, 1], R_f[..., 2, 2]], dim=-1)
        one_minus_cos = torch.clamp(1.0 - cos_theta.unsqueeze(-1), min=1e-7)
        axis_abs = torch.sqrt(torch.clamp((diag - cos_theta.unsqueeze(-1)) / one_minus_cos, min=0.0))

        # Determine consistent signs relative to largest diagonal component
        max_idx = torch.argmax(axis_abs, dim=-1, keepdim=True)  # (..., 1)
        # Off-diagonal symmetric sums R_ij + R_ji = 2 * (1 - cos(theta)) * u_i * u_j
        s01 = R_f[..., 0, 1] + R_f[..., 1, 0]
        s02 = R_f[..., 0, 2] + R_f[..., 2, 0]
        s12 = R_f[..., 1, 2] + R_f[..., 2, 1]

        # Build sign vectors assuming largest component is positive, then align with skew sign if available
        sign_from_0 = torch.stack([torch.ones_like(s01), torch.where(s01 >= 0, 1.0, -1.0), torch.where(s02 >= 0, 1.0, -1.0)], dim=-1)
        sign_from_1 = torch.stack([torch.where(s01 >= 0, 1.0, -1.0), torch.ones_like(s01), torch.where(s12 >= 0, 1.0, -1.0)], dim=-1)
        sign_from_2 = torch.stack([torch.where(s02 >= 0, 1.0, -1.0), torch.where(s12 >= 0, 1.0, -1.0), torch.ones_like(s01)], dim=-1)

        signs = torch.where(max_idx == 0, sign_from_0, torch.where(max_idx == 1, sign_from_1, sign_from_2))
        axis = axis_abs * signs
        axis = axis / torch.clamp(torch.linalg.norm(axis, dim=-1, keepdim=True), min=1e-8)

        # Match sign to vee_skew if sin(theta) is slightly positive
        dot_skew = (axis * vee_skew).sum(dim=-1, keepdim=True)
        axis = torch.where(dot_skew < -1e-7, -axis, axis)
        phi_pi = theta.unsqueeze(-1) * axis
        phi_reg = torch.where(near_pi.unsqueeze(-1), phi_pi, phi_reg)

    return phi_reg.to(orig_dtype)


def so3_slerp(R0: torch.Tensor, R1: torch.Tensor, alpha: torch.Tensor | float) -> torch.Tensor:
    """Geodesic SLERP on SO(3): R(alpha) = R0 @ exp(alpha * log(R0^T @ R1))."""
    dR = R0.transpose(-1, -2) @ R1
    dphi = so3_log(dR)
    if isinstance(alpha, torch.Tensor):
        while alpha.ndim < dphi.ndim:
            alpha = alpha.unsqueeze(-1)
    return R0 @ so3_exp(alpha * dphi)


def se3_hat(xi: torch.Tensor) -> torch.Tensor:
    """Map twist xi = [rho, phi]^T (..., 6) -> 4x4 se(3) matrix (..., 4, 4)."""
    if xi.shape[-1] != 6:
        raise ValueError(f"Expected (..., 6) twist for se3_hat, got {xi.shape}")
    rho = xi[..., :3]
    phi = xi[..., 3:]
    Phi = so3_hat(phi)
    top = torch.cat([Phi, rho.unsqueeze(-1)], dim=-1)  # (..., 3, 4)
    bottom = torch.zeros((*xi.shape[:-1], 1, 4), dtype=xi.dtype, device=xi.device)
    return torch.cat([top, bottom], dim=-2)


def se3_vee(Xi: torch.Tensor) -> torch.Tensor:
    """Map 4x4 se(3) matrix (..., 4, 4) -> twist xi = [rho, phi]^T (..., 6)."""
    if Xi.shape[-2:] != (4, 4):
        raise ValueError(f"Expected (..., 4, 4) matrix for se3_vee, got {Xi.shape}")
    rho = Xi[..., :3, 3]
    phi = so3_vee(Xi[..., :3, :3])
    return torch.cat([rho, phi], dim=-1)


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """Exponential map exp(xi^) : R^6 -> SE(3) (..., 4, 4), always computed in FP32+ internally."""
    if xi.shape[-1] != 6:
        raise ValueError(f"Expected (..., 6) twist for se3_exp, got {xi.shape}")
    orig_dtype = xi.dtype
    xi_f = xi.float() if orig_dtype in (torch.float16, torch.bfloat16) else xi

    rho = xi_f[..., :3]
    phi = xi_f[..., 3:]

    R = so3_exp(phi)
    V = so3_left_jacobian(phi)
    t = (V @ rho.unsqueeze(-1)).squeeze(-1)

    top = torch.cat([R, t.unsqueeze(-1)], dim=-1)
    bottom = torch.zeros((*xi_f.shape[:-1], 1, 4), dtype=xi_f.dtype, device=xi_f.device)
    bottom[..., 0, 3] = 1.0
    return torch.cat([top, bottom], dim=-2).to(orig_dtype)


def se3_log(T: torch.Tensor) -> torch.Tensor:
    """Logarithm map log(T)^vee : SE(3) (..., 4, 4) -> twist xi = [rho, phi]^T (..., 6)."""
    if T.shape[-2:] != (4, 4):
        raise ValueError(f"Expected (..., 4, 4) SE(3) matrix for se3_log, got {T.shape}")
    orig_dtype = T.dtype
    T_f = T.float() if orig_dtype in (torch.float16, torch.bfloat16) else T

    R = T_f[..., :3, :3]
    t = T_f[..., :3, 3]
    phi = so3_log(R)
    V_inv = so3_left_jacobian_inv(phi)
    rho = (V_inv @ t.unsqueeze(-1)).squeeze(-1)
    return torch.cat([rho, phi], dim=-1).to(orig_dtype)


def se3_inverse(T: torch.Tensor) -> torch.Tensor:
    """Closed-form SE(3) inverse without generic LU matrix inversion."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    R_T = R.transpose(-1, -2)
    t_inv = -(R_T @ t.unsqueeze(-1))
    top = torch.cat([R_T, t_inv], dim=-1)
    bottom = torch.zeros((*T.shape[:-2], 1, 4), dtype=T.dtype, device=T.device)
    bottom[..., 0, 3] = 1.0
    return torch.cat([top, bottom], dim=-2)


def se3_adjoint(T: torch.Tensor) -> torch.Tensor:
    """6x6 Adjoint matrix Ad(T) on twist ordering [rho, phi]^T."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    t_hat = so3_hat(t)
    zeros = torch.zeros_like(R)
    top = torch.cat([R, t_hat @ R], dim=-1)
    bottom = torch.cat([zeros, R], dim=-1)
    return torch.cat([top, bottom], dim=-2)


def damped_se3_update(T_curr: torch.Tensor, delta_xi: torch.Tensor, alpha: float = 0.25) -> torch.Tensor:
    """Online self-calibration filter update on SE(3): T_{k+1} = exp(alpha * delta_xi^) @ T_k."""
    step = se3_exp(alpha * delta_xi.float())
    T_next = step @ T_curr.float()
    # Re-orthonormalize rotation block via SVD / polar projection after many recurrent steps
    U, _, Vt = torch.linalg.svd(T_next[..., :3, :3])
    det_sign = torch.det(U @ Vt)
    fix = torch.ones((*T_next.shape[:-2], 3), dtype=T_next.dtype, device=T_next.device)
    fix[..., 2] = torch.where(det_sign < 0, -1.0, 1.0)
    R_ortho = (U * fix.unsqueeze(-2)) @ Vt
    T_out = T_next.clone()
    T_out[..., :3, :3] = R_ortho
    return T_out.to(T_curr.dtype)
