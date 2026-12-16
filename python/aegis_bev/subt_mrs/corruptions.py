"""Randomized physical sensor corruption curriculum for degraded industrial perception training.

Simulates the three physical failure modes encountered in DARPA SubT-MRS & industrial plants:
1. Optical Degradation: Koschmieder Mie-scattering steam/smoke plumes, tunnel low-light noise,
   and transient camera blackouts.
2. LiDAR Degradation: Specular wet-steel range dropouts, angular sector blind spots, and
   near-field airborne dust backscatter clutter.
3. Extrinsic Mount Knock: Synthetic SE(3) perturbations (+/- 5 deg, +/- 10 cm) on T_{cam<-lidar}
   paired with exact ground-truth Lie-algebra recovery twist xi_target = log(T_gt @ T_pert^{-1})^vee.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from ..math_se3.lie import se3_exp, se3_inverse, se3_log


@dataclass(frozen=True)
class CorruptionConfig:
    # Curriculum probabilities
    p_smoke_plume: float = 0.50
    p_camera_blackout: float = 0.20
    p_low_light_noise: float = 0.35
    p_lidar_dropout: float = 0.45
    p_dust_clutter: float = 0.30
    p_extrinsic_knock: float = 0.85

    # Extrinsic decalibration bounds
    max_rot_deg: float = 5.0
    max_trans_m: float = 0.10


@dataclass
class CorruptedSample:
    rgb: torch.Tensor                  # (3, H, W) float32 in [0, 1]
    points: torch.Tensor               # (N', 4) float32 [x, y, z, intensity]
    T_cam_from_lidar_pert: torch.Tensor  # (4, 4) float32 corrupted runtime extrinsics
    xi_target: torch.Tensor            # (6,) float32 target twist: exp(xi_target^) @ T_pert = T_gt
    corruption_tags: list[str]


class PhysicalCorruptionCurriculum:
    """Applies physically grounded, deterministic-seedable sensor corruptions per sample."""

    def __init__(self, cfg: CorruptionConfig | None = None) -> None:
        self.cfg = cfg or CorruptionConfig()

    @staticmethod
    def apply_mie_smoke_plume(
        rgb: torch.Tensor,
        generator: torch.Generator | None = None,
        center_uv_norm: tuple[float, float] | None = None,
        optical_depth_peak: float | None = None,
    ) -> torch.Tensor:
        """Koschmieder atmospheric scattering: I_deg = I * exp(-tau) + A_veil * (1 - exp(-tau))."""
        _, H, W = rgb.shape
        device = rgb.device
        dtype = rgb.dtype

        if center_uv_norm is None:
            r = torch.rand(2, generator=generator, device=device, dtype=dtype)
            cx, cy = float(r[0]), float(r[1])
        else:
            cx, cy = center_uv_norm

        if optical_depth_peak is None:
            tau_max = float(1.5 + 3.5 * torch.rand(1, generator=generator, device=device, dtype=dtype).item())
        else:
            tau_max = optical_depth_peak

        ys = torch.linspace(0.0, 1.0, H, device=device, dtype=dtype)
        xs = torch.linspace(0.0, 1.0, W, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")

        sigma_x = 0.25 + 0.30 * float(torch.rand(1, generator=generator, device=device, dtype=dtype).item())
        sigma_y = 0.25 + 0.30 * float(torch.rand(1, generator=generator, device=device, dtype=dtype).item())
        dist_sq = ((gx - cx) / sigma_x) ** 2 + ((gy - cy) / sigma_y) ** 2
        tau = tau_max * torch.exp(-0.5 * dist_sq)  # (H, W)

        transmittance = torch.exp(-tau).unsqueeze(0)  # (1, H, W)
        veil_intensity = 0.72 + 0.20 * float(torch.rand(1, generator=generator, device=device, dtype=dtype).item())
        out = rgb * transmittance + veil_intensity * (1.0 - transmittance)
        return out.clamp(0.0, 1.0)

    @staticmethod
    def apply_low_light_tunnel_noise(
        rgb: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Dark tunnel exposure drop + Poisson shot noise + Gaussian readout floor."""
        gain = 0.05 + 0.20 * float(torch.rand(1, generator=generator, device=rgb.device, dtype=rgb.dtype).item())
        darkened = rgb * gain
        shot_std = torch.sqrt(torch.clamp(darkened, min=1e-4)) * 0.04
        read_noise = torch.randn(rgb.shape, generator=generator, device=rgb.device, dtype=rgb.dtype)
        noisy = darkened + (shot_std + 0.02) * read_noise
        return noisy.clamp(0.0, 1.0)

    @staticmethod
    def apply_lidar_specular_and_sector_dropout(
        points: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Drop grazing/specular returns + a random azimuth sector blind spot."""
        if points.shape[0] < 16:
            return points
        device = points.device
        N = points.shape[0]

        angles = torch.atan2(points[:, 1], points[:, 0])
        sector_center = float(
            (torch.rand(1, generator=generator, device=device).item() * 2.0 - 1.0) * math.pi
        )
        sector_half_width = float(
            (15.0 + 35.0 * torch.rand(1, generator=generator, device=device).item()) * (math.pi / 180.0)
        )
        ang_diff = torch.atan2(torch.sin(angles - sector_center), torch.cos(angles - sector_center)).abs()
        in_blind_sector = ang_diff < sector_half_width

        random_keep = torch.rand(N, generator=generator, device=device) > 0.20
        keep = (~in_blind_sector) & random_keep
        if keep.sum() < 8:
            return points[:8]
        return points[keep]

    @staticmethod
    def inject_extrinsic_knock(
        T_cam_from_lidar_gt: torch.Tensor,
        max_rot_deg: float = 5.0,
        max_trans_m: float = 0.10,
        explicit_twist_rad_m: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Perturb nominal extrinsics and compute exact target twist xi_target.

        Convention:
          T_pert = exp(xi_err^) @ T_gt
          T_gt   = exp(xi_target^) @ T_pert  =>  xi_target = log(T_gt @ T_pert^{-1})^vee = -xi_err
        """
        device = T_cam_from_lidar_gt.device
        if explicit_twist_rad_m is not None:
            xi_err = explicit_twist_rad_m.to(device=device, dtype=torch.float64)
        else:
            max_rot_rad = max_rot_deg * (math.pi / 180.0)
            u_trans = torch.rand(3, generator=generator, device=device, dtype=torch.float64) * 2.0 - 1.0
            u_rot = torch.rand(3, generator=generator, device=device, dtype=torch.float64) * 2.0 - 1.0
            rho_err = u_trans * max_trans_m
            phi_err = u_rot * max_rot_rad
            xi_err = torch.cat([rho_err, phi_err], dim=0)

        T_gt_d = T_cam_from_lidar_gt.to(torch.float64)
        T_pert_d = se3_exp(xi_err) @ T_gt_d
        xi_target_d = se3_log(T_gt_d @ se3_inverse(T_pert_d))
        return T_pert_d.to(torch.float32), xi_target_d.to(torch.float32)

    def __call__(
        self,
        rgb: torch.Tensor,
        points: torch.Tensor,
        T_cam_from_lidar_gt: torch.Tensor,
        severity: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> CorruptedSample:
        """Apply randomized curriculum corruptions scaled by `severity` in [0, 1]."""
        tags: list[str] = []
        rgb_out = rgb.clone()
        pts_out = points.clone()
        device = rgb.device

        def coin(p: float) -> bool:
            return float(torch.rand(1, generator=generator, device=device).item()) < (p * severity)

        if coin(self.cfg.p_camera_blackout):
            # Full or half-frame blackout (e.g., strobe failure / tunnel pitch darkness)
            if coin(0.6):
                rgb_out.zero_()
                tags.append("cam_full_blackout")
            else:
                half_w = rgb_out.shape[-1] // 2
                rgb_out[:, :, :half_w] = 0.0
                tags.append("cam_half_blackout")
        else:
            if coin(self.cfg.p_smoke_plume):
                rgb_out = self.apply_mie_smoke_plume(rgb_out, generator=generator)
                tags.append("mie_smoke_plume")
            if coin(self.cfg.p_low_light_noise):
                rgb_out = self.apply_low_light_tunnel_noise(rgb_out, generator=generator)
                tags.append("low_light_noise")

        if coin(self.cfg.p_lidar_dropout):
            pts_out = self.apply_lidar_specular_and_sector_dropout(pts_out, generator=generator)
            tags.append("lidar_specular_dropout")

        if coin(self.cfg.p_dust_clutter) and pts_out.shape[0] > 0:
            num_dust = max(16, int(0.05 * severity * pts_out.shape[0]))
            dust_xyz = (torch.rand((num_dust, 3), generator=generator, device=pts_out.device, dtype=pts_out.dtype) * 2.0 - 1.0)
            dust_xyz[:, 0] = dust_xyz[:, 0].abs() * 2.5 + 0.3  # Near-sensor 0.3m - 2.8m dust cloud
            dust_xyz[:, 1] *= 1.5
            dust_xyz[:, 2] *= 0.8
            dust_int = torch.rand((num_dust, 1), generator=generator, device=pts_out.device, dtype=pts_out.dtype) * 0.15
            pts_out = torch.cat([pts_out, torch.cat([dust_xyz, dust_int], dim=-1)], dim=0)
            tags.append("lidar_dust_clutter")

        # Under a full camera blackout the cross-modal extrinsic is unobservable, so the only
        # physically consistent target is "hold calibration" (xi_target = 0). Supervising a random
        # twist here would teach the decalibration head to hallucinate updates from a black image.
        camera_dead = "cam_full_blackout" in tags
        if (not camera_dead) and coin(self.cfg.p_extrinsic_knock):
            T_pert, xi_target = self.inject_extrinsic_knock(
                T_cam_from_lidar_gt,
                max_rot_deg=self.cfg.max_rot_deg * max(0.2, severity),
                max_trans_m=self.cfg.max_trans_m * max(0.2, severity),
                generator=generator,
            )
            tags.append("extrinsic_se3_knock")
        else:
            T_pert = T_cam_from_lidar_gt.to(torch.float32).clone()
            xi_target = torch.zeros(6, dtype=torch.float32, device=T_pert.device)

        return CorruptedSample(
            rgb=rgb_out,
            points=pts_out,
            T_cam_from_lidar_pert=T_pert,
            xi_target=xi_target,
            corruption_tags=tags,
        )
