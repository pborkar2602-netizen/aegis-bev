"""Multi-scan SE(3) submap registration and raycast BEV ground-truth generator for SubT-MRS."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from ..math_se3.lie import se3_inverse


@dataclass(frozen=True)
class BevConfig:
    x_min: float = -25.6
    x_max: float = 25.6
    y_min: float = -25.6
    y_max: float = 25.6
    z_min: float = -3.0
    z_max: float = 2.0
    resolution: float = 0.20
    grid_h: int = 256  # Along X (Forward: row 0 = x_min, row H-1 = x_max)
    grid_w: int = 256  # Along Y (Left:    col 0 = y_min, col W-1 = y_max)
    max_pillars: int = 16384
    max_points_per_pillar: int = 32

    def points_to_grid_indices(self, points_xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map (N, 3) LiDAR FLU points -> (ix, iy, valid_mask) integer BEV grid coordinates."""
        x, y, z = points_xyz[:, 0], points_xyz[:, 1], points_xyz[:, 2]
        ix = torch.floor((x - self.x_min) / self.resolution).long()
        iy = torch.floor((y - self.y_min) / self.resolution).long()
        valid = (
            (x >= self.x_min)
            & (x < self.x_max)
            & (y >= self.y_min)
            & (y < self.y_max)
            & (z >= self.z_min)
            & (z <= self.z_max)
            & (ix >= 0)
            & (ix < self.grid_h)
            & (iy >= 0)
            & (iy < self.grid_w)
        )
        return ix, iy, valid


def accumulate_pose_registered_submap(
    scans_lidar_flu: list[torch.Tensor],
    poses_world_from_lidar: list[torch.Tensor],
    ref_idx: int,
) -> torch.Tensor:
    """Register a temporal window of LiDAR scans into `ref_idx`'s LiDAR FLU frame via GT SE(3) poses."""
    if len(scans_lidar_flu) != len(poses_world_from_lidar):
        raise ValueError("scans_lidar_flu and poses_world_from_lidar must have identical length")
    T_ref_inv = se3_inverse(poses_world_from_lidar[ref_idx].to(torch.float64))

    registered = []
    for scan, T_wk in zip(scans_lidar_flu, poses_world_from_lidar):
        if scan.numel() == 0:
            continue
        T_ref_from_k = (T_ref_inv @ T_wk.to(torch.float64)).to(scan.dtype)
        R = T_ref_from_k[:3, :3]
        t = T_ref_from_k[:3, 3]
        pts_ref = scan[:, :3] @ R.transpose(-1, -2) + t
        registered.append(pts_ref)

    if not registered:
        return torch.zeros((0, 3), dtype=torch.float32)
    return torch.cat(registered, dim=0)


def _masked_slope_angle(z_min: torch.Tensor, has_hits: torch.Tensor, resolution: float) -> torch.Tensor:
    """Compute local terrain slope angle [rad] using only valid `has_hits` neighbor pairs."""
    z_f = torch.where(has_hits, z_min.float(), torch.zeros_like(z_min, dtype=torch.float32))
    m_f = has_hits.bool()

    z_pad = torch.nn.functional.pad(z_f.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze()
    m_pad = torch.nn.functional.pad(m_f.unsqueeze(0).unsqueeze(0).float(), (1, 1, 1, 1), mode="replicate").squeeze() > 0.5

    def _axis_grad(zc: torch.Tensor, mc: torch.Tensor, zp: torch.Tensor, mp: torch.Tensor, zm: torch.Tensor, mm: torch.Tensor) -> torch.Tensor:
        both = mp & mm
        fwd = mc & mp & (~both)
        bwd = mc & mm & (~both)
        g_both = (zp - zm) / (2.0 * resolution)
        g_fwd = (zp - zc) / resolution
        g_bwd = (zc - zm) / resolution
        g = torch.zeros_like(zc)
        g = torch.where(both, g_both, g)
        g = torch.where(fwd, g_fwd, g)
        g = torch.where(bwd, g_bwd, g)
        return torch.where(mc, g, torch.zeros_like(zc))

    dz_dx = _axis_grad(z_f, m_f, z_pad[2:, 1:-1], m_pad[2:, 1:-1], z_pad[:-2, 1:-1], m_pad[:-2, 1:-1])
    dz_dy = _axis_grad(z_f, m_f, z_pad[1:-1, 2:], m_pad[1:-1, 2:], z_pad[1:-1, :-2], m_pad[1:-1, :-2])
    return torch.atan(torch.sqrt(dz_dx * dz_dx + dz_dy * dz_dy))


def repair_traversability_targets(
    traversability: torch.Tensor,
    elevation: torch.Tensor,
    elevation_mask: torch.Tensor,
    resolution: float = 0.20,
    slope_caution_rad: float = 0.28,
) -> torch.Tensor:
    """Repair legacy shard `rough` (1) labels caused by unmasked slope diffs across empty cells."""
    z_clean = torch.where(elevation_mask, elevation.float(), torch.zeros_like(elevation, dtype=torch.float32))
    z_pad = torch.nn.functional.pad(z_clean.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze()
    dz_dx_raw = (z_pad[2:, 1:-1] - z_pad[:-2, 1:-1]) / (2.0 * resolution)
    dz_dy_raw = (z_pad[1:-1, 2:] - z_pad[1:-1, :-2]) / (2.0 * resolution)
    unmasked_slope = torch.atan(torch.sqrt(dz_dx_raw * dz_dx_raw + dz_dy_raw * dz_dy_raw))

    masked_slope = _masked_slope_angle(z_clean, elevation_mask, resolution)
    artifact = (traversability == 1) & (unmasked_slope >= slope_caution_rad) & (masked_slope < slope_caution_rad)
    return torch.where(artifact, torch.zeros_like(traversability), traversability)


def build_raycast_bev_targets(
    submap_xyz: torch.Tensor,
    cfg: BevConfig | None = None,
    robot_clearance_m: float = 1.8,
    rough_height_thresh_m: float = 0.12,
    hazard_height_thresh_m: float = 0.30,
    slope_caution_rad: float = 0.28,
    num_angular_rays: int = 720,
) -> dict[str, torch.Tensor]:
    """Generate dense self-consistent BEV supervision from an accumulated GT-registered point submap.

    Classes in `traversability`:
      0   = Safe Traversable Free Space
      1   = Rough / High-Slope Caution Terrain
      2   = Rigid Obstacle / Wall Hazard
      255 = Unobserved / Occluded (excluded from supervised loss)

    Returns dict with:
      - occupancy:       (H, W) float32 in {0.0, 1.0}, valid where observed_mask is True
      - observed_mask:   (H, W) bool
      - traversability:  (H, W) int64 in {0, 1, 2, 255}
      - elevation:       (H, W) float32 ground height z_min [m]
      - elevation_mask:  (H, W) bool cells with direct point hits
    """
    if cfg is None:
        cfg = BevConfig()

    H, W = cfg.grid_h, cfg.grid_w
    device = submap_xyz.device
    num_cells = H * W

    ix, iy, valid = cfg.points_to_grid_indices(submap_xyz)
    pts = submap_xyz[valid]
    ix = ix[valid]
    iy = iy[valid]

    z_min_flat = torch.full((num_cells,), float("inf"), dtype=torch.float32, device=device)
    z_max_clearance_flat = torch.full((num_cells,), float("-inf"), dtype=torch.float32, device=device)
    hit_count_flat = torch.zeros((num_cells,), dtype=torch.int32, device=device)

    if pts.numel() > 0:
        flat_idx = ix * W + iy
        z_vals = pts[:, 2].float()
        z_min_flat.scatter_reduce_(0, flat_idx, z_vals, reduce="amin", include_self=True)
        hit_count_flat.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int32))

        # Ignore high tunnel ceilings above (ground + robot_clearance_m) when detecting floor obstacles
        cell_ground = z_min_flat[flat_idx]
        within_clearance = z_vals <= (cell_ground + robot_clearance_m)
        z_clear = torch.where(within_clearance, z_vals, cell_ground)
        z_max_clearance_flat.scatter_reduce_(0, flat_idx, z_clear, reduce="amax", include_self=True)

    has_hits = hit_count_flat.view(H, W) > 0
    z_min = torch.where(has_hits, z_min_flat.view(H, W), torch.zeros((H, W), device=device))
    z_max = torch.where(has_hits, z_max_clearance_flat.view(H, W), torch.zeros((H, W), device=device))
    height_span = (z_max - z_min).clamp(min=0.0)

    # Compute local ground slope magnitude strictly across valid hit-cell pairs
    slope_angle = _masked_slope_angle(z_min, has_hits, cfg.resolution)

    is_obstacle = has_hits & (height_span >= hazard_height_thresh_m)
    is_rough = has_hits & (~is_obstacle) & (
        (height_span >= rough_height_thresh_m) | (slope_angle >= slope_caution_rad)
    )

    # Polar 2D raycasting from ego origin (0, 0) to mark free space up to first blocking obstacle
    xs = torch.linspace(
        cfg.x_min + 0.5 * cfg.resolution,
        cfg.x_max - 0.5 * cfg.resolution,
        H,
        device=device,
    )
    ys = torch.linspace(
        cfg.y_min + 0.5 * cfg.resolution,
        cfg.y_max - 0.5 * cfg.resolution,
        W,
        device=device,
    )
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")
    cell_range = torch.sqrt(grid_x * grid_x + grid_y * grid_y)
    cell_angle = torch.atan2(grid_y, grid_x)  # [-pi, pi]
    ang_bin = torch.floor(
        ((cell_angle + math.pi) / (2.0 * math.pi)) * num_angular_rays
    ).long().clamp(0, num_angular_rays - 1)

    max_obs_range_per_ray = torch.zeros((num_angular_rays,), dtype=torch.float32, device=device)
    first_obs_range_per_ray = torch.full((num_angular_rays,), float("inf"), dtype=torch.float32, device=device)

    if has_hits.any():
        max_obs_range_per_ray.scatter_reduce_(
            0, ang_bin[has_hits], cell_range[has_hits], reduce="amax", include_self=True
        )
    if is_obstacle.any():
        first_obs_range_per_ray.scatter_reduce_(
            0, ang_bin[is_obstacle], cell_range[is_obstacle], reduce="amin", include_self=True
        )

    ray_reach = torch.minimum(max_obs_range_per_ray, first_obs_range_per_ray)
    ray_visible_free = (cell_range <= ray_reach[ang_bin]) & (max_obs_range_per_ray[ang_bin] > 0.0)

    observed_mask = has_hits | ray_visible_free
    occupancy = torch.where(is_obstacle, 1.0, 0.0).to(torch.float32)

    traversability = torch.full((H, W), 255, dtype=torch.long, device=device)
    traversability = torch.where(observed_mask, torch.zeros_like(traversability), traversability)
    traversability = torch.where(is_rough & observed_mask, torch.full_like(traversability, 1), traversability)
    traversability = torch.where(is_obstacle, torch.full_like(traversability, 2), traversability)

    return {
        "occupancy": occupancy,
        "observed_mask": observed_mask,
        "traversability": traversability,
        "elevation": z_min,
        "elevation_mask": has_hits,
    }
