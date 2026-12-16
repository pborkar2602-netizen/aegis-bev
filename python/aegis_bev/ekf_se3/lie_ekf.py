"""Float64 Lie-Group SE(3) Kalman Filter with Mahalanobis shock gating.

Twist convention matches `aegis_bev.math_se3.lie`:
  xi = [rho_x, rho_y, rho_z, phi_x, phi_y, phi_z]^T in R^6
  T_gt = exp(xi^) @ T_est
"""

from __future__ import annotations

import math
import numpy as np


def _reorthonormalize_so3(R: np.ndarray) -> np.ndarray:
    """Gram-Schmidt projection onto SO(3) (det=+1) to prevent numerical drift."""
    c0 = R[:, 0].astype(np.float64, copy=True)
    c0 /= max(float(np.linalg.norm(c0)), 1e-12)
    c1 = R[:, 1].astype(np.float64, copy=True)
    c1 -= np.dot(c0, c1) * c0
    c1 /= max(float(np.linalg.norm(c1)), 1e-12)
    c2 = np.cross(c0, c1)
    return np.column_stack((c0, c1, c2))


def se3_exp_np(xi: np.ndarray) -> np.ndarray:
    """Exact float64 SE(3) exponential map for xi = [rho(3), phi(3)]."""
    xi = np.asarray(xi, dtype=np.float64).reshape(6)
    rho = xi[:3]
    phi = xi[3:]
    theta_sq = float(np.dot(phi, phi))
    if theta_sq < 1e-8:
        A = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0
        B = 0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0
        C = 1.0 / 6.0 - theta_sq / 120.0 + (theta_sq * theta_sq) / 5040.0
    else:
        theta = math.sqrt(theta_sq)
        A = math.sin(theta) / theta
        B = (1.0 - math.cos(theta)) / theta_sq
        C = (1.0 - A) / theta_sq

    px, py, pz = float(phi[0]), float(phi[1]), float(phi[2])
    K = np.array([[0.0, -pz, py], [pz, 0.0, -px], [-py, px, 0.0]], dtype=np.float64)
    K2 = K @ K
    eye = np.eye(3, dtype=np.float64)
    R = _reorthonormalize_so3(eye + A * K + B * K2)
    V = eye + B * K + C * K2
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = V @ rho
    return T


def compute_visual_grad_energy(rgb_chw: np.ndarray) -> float:
    """Strided-2 L1 spatial gradient energy on (3, H, W) float RGB in [0, 1] (Fisher-info proxy)."""
    arr = np.asarray(rgb_chw, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] < 4 or arr.shape[2] < 4:
        return 0.0
    sub_c = arr[:, :-2:2, :-2:2]
    dx = np.abs(arr[:, :-2:2, 1:-1:2] - sub_c)
    dy = np.abs(arr[:, 1:-1:2, :-2:2] - sub_c)
    return float(np.mean(dx + dy))


def se3_residual_deg_cm(T_est: np.ndarray, T_gt: np.ndarray) -> tuple[float, float]:
    """Compute geodesic rotation (deg) and translation (cm) error of T_est vs T_gt."""
    R_est = _reorthonormalize_so3(np.asarray(T_est, dtype=np.float64)[:3, :3])
    t_est = np.asarray(T_est, dtype=np.float64)[:3, 3]
    R_gt = _reorthonormalize_so3(np.asarray(T_gt, dtype=np.float64)[:3, :3])
    t_gt = np.asarray(T_gt, dtype=np.float64)[:3, 3]
    R_rel = R_est @ R_gt.T
    cos_t = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_rel)) - 1.0)))
    rot_deg = math.degrees(math.acos(cos_t))
    trans_cm = 100.0 * float(np.linalg.norm(t_est - t_gt))
    return rot_deg, trans_cm


class SE3LieGroupEKF:
    """Observability-gated 6-DoF Lie-group Extended Kalman Filter on SE(3).

    Maintains `(T_est in SE(3), P in R^{6x6})` in left-trivialized error coordinates.
    Under blackout / smoke, large predicted `log_var` drives Kalman gain `K -> 0` and
    suppresses spurious shock triggers, locking calibration with near-zero drift.
    """

    def __init__(
        self,
        T_init: np.ndarray,
        log_var_min: float = -10.0,
        log_var_max: float = 2.0,
        chi2_shock_threshold: float = 16.81,  # chi2_{6}(0.99)
    ) -> None:
        self.T = np.asarray(T_init, dtype=np.float64).copy()
        self.T[:3, :3] = _reorthonormalize_so3(self.T[:3, :3])
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)
        self.chi2_shock_threshold = float(chi2_shock_threshold)

        # Prior & shock covariances: [x,y,z (5cm)^2, rx,ry,rz (3 deg)^2]
        rot_var0 = math.radians(3.0) ** 2
        trans_var0 = 0.05 ** 2
        self.P_shock = np.diag([trans_var0, trans_var0, trans_var0, rot_var0, rot_var0, rot_var0])
        self.P = np.diag([0.01**2, 0.01**2, 0.01**2, math.radians(0.5) ** 2, math.radians(0.5) ** 2, math.radians(0.5) ** 2])

        # Slow process-noise diffusion per frame so filter remains adaptive
        q_t = 0.002**2
        q_r = math.radians(0.15) ** 2
        self.Q = np.diag([q_t, q_t, q_t, q_r, q_r, q_r])
        self._I6 = np.eye(6, dtype=np.float64)

    def reset_covariance_on_shock(self) -> None:
        self.P = np.maximum(self.P, self.P_shock)

    def step(
        self,
        xi_meas: np.ndarray,
        log_var_meas: np.ndarray,
        visual_grad_energy: float | None = None,
    ) -> dict[str, object]:
        """Fuse one network measurement `(xi_meas, log_var_meas)` in float64."""
        z = np.asarray(xi_meas, dtype=np.float64).reshape(6)
        s = np.clip(np.asarray(log_var_meas, dtype=np.float64).reshape(6), self.log_var_min, self.log_var_max)
        if not (np.all(np.isfinite(z)) and np.all(np.isfinite(s))):
            return {"T": self.T.copy(), "K_diag": np.zeros(6), "P_diag": np.diag(self.P).copy(), "shock": False, "blackout_gated": False}

        # Physical visual Fisher-information gate: freeze T (K=0) on dead camera; inflate R under smoke
        if visual_grad_energy is not None:
            if visual_grad_energy < 1e-4:
                self.P = np.clip(self.P + self.Q, 1e-10, 10.0)
                return {
                    "T": self.T.copy(),
                    "K_diag": np.zeros(6),
                    "P_diag": np.diag(self.P).copy(),
                    "R_diag": np.full(6, 1e6),
                    "mahalanobis_sq": 0.0,
                    "shock": False,
                    "blackout_gated": True,
                }
            if visual_grad_energy < 0.015:
                s = np.minimum(6.0, s + 2.0 * math.log(0.015 / max(visual_grad_energy, 1e-4)))

        R = np.diag(np.exp(s))
        # Innovation-adaptive process noise: when visual+LiDAR measurements are confident
        # yet residual stays large, prevent Kalman gain collapse.
        P_base = self.P + self.Q
        d_sq_raw = float(z @ np.linalg.solve(P_base + R, z))
        confident = float(np.mean(s[3:])) < -5.5
        if confident and d_sq_raw > 6.0:
            inflate = min(25.0, d_sq_raw / 3.0)
            P_pred = self.P + inflate * self.Q
        else:
            P_pred = P_base
        S = P_pred + R

        # Mahalanobis shock test (only triggers when measurements are confident, never under blackout!)
        d_sq = float(z @ np.linalg.solve(S, z))
        shock = (d_sq > self.chi2_shock_threshold) and confident
        if shock:
            P_pred = np.maximum(P_pred, self.P_shock)
            S = P_pred + R

        # Exact Kalman gain K = P_pred @ S^{-1} (transpose solve avoids explicit inverse)
        K = np.linalg.solve(S.T, P_pred.T).T
        dx = K @ z

        # Manifold exponential update with SO(3) re-orthonormalization
        self.T = se3_exp_np(dx) @ self.T
        self.T[:3, :3] = _reorthonormalize_so3(self.T[:3, :3])
        self.T[3, :] = [0.0, 0.0, 0.0, 1.0]

        # Joseph stabilized covariance update
        IK = self._I6 - K
        P_new = IK @ P_pred @ IK.T + K @ R @ K.T
        P_new = 0.5 * (P_new + P_new.T)
        np.fill_diagonal(P_new, np.clip(np.diag(P_new), 1e-10, 10.0))
        self.P = P_new

        return {
            "T": self.T.copy(),
            "K_diag": np.diag(K).copy(),
            "P_diag": np.diag(self.P).copy(),
            "R_diag": np.diag(R).copy(),
            "mahalanobis_sq": d_sq,
            "shock": shock,
            "blackout_gated": False,
        }


class FixedDampingSE3Filter:
    """Matched Phase-1/LCCNet baseline: fixed scalar damping update T <- exp(alpha * xi) @ T."""

    def __init__(self, T_init: np.ndarray, alpha: float = 0.25) -> None:
        self.T = np.asarray(T_init, dtype=np.float64).copy()
        self.T[:3, :3] = _reorthonormalize_so3(self.T[:3, :3])
        self.alpha = float(alpha)

    def step(self, xi_meas: np.ndarray, _log_var_meas: np.ndarray | None = None) -> dict[str, object]:
        z = np.asarray(xi_meas, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(z)):
            return {"T": self.T.copy()}
        self.T = se3_exp_np(self.alpha * z) @ self.T
        self.T[:3, :3] = _reorthonormalize_so3(self.T[:3, :3])
        self.T[3, :] = [0.0, 0.0, 0.0, 1.0]
        return {"T": self.T.copy(), "K_diag": np.full(6, self.alpha), "P_diag": np.zeros(6)}
