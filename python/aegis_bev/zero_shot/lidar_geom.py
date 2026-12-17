"""Fast LiDAR silhouette edge & surface-normal extraction (works for 16/32/64-beam LiDAR)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class LidarGeomFeatures:
    """LiDAR point cloud geometry for zero-shot outline & surface alignment."""

    points_xyz: torch.Tensor     # (N, 3)
    edge_weight: torch.Tensor    # (N,) range-discontinuity silhouette weight [0, 1]
    normals_lidar: torch.Tensor  # (N, 3) unit surface normals oriented toward origin
    normal_valid: torch.Tensor   # (N,) boolean/float mask [0, 1] for reliable surface normals


def extract_lidar_features(
    pts_xyzi: np.ndarray | torch.Tensor,
    device: torch.device | str = "cpu",
    max_points: int = 8192,
    range_jump_m: float = 0.35,
    ring_bins: int = 32,
) -> LidarGeomFeatures:
    """Extract silhouette edges & local surface normals without sensor-specific ring IDs.

    Works uniformly on KITTI HDL-64E, SubT-MRS VLP-16, or arbitrary unorganized XYZI clouds
    by binning elevation into bands and sorting each band by azimuth.
    """
    dev = torch.device(device)
    if isinstance(pts_xyzi, np.ndarray):
        pts = torch.from_numpy(pts_xyzi[:, :3]).to(dev).float()
    else:
        pts = pts_xyzi[:, :3].to(dev).float()

    r = torch.linalg.norm(pts, dim=-1)
    valid = torch.isfinite(pts).all(dim=-1) & (r > 0.8) & (r < 65.0)
    pts = pts[valid]
    r = r[valid]
    eff_ring_bins = 16 if pts.shape[0] < 35000 else ring_bins

    if pts.shape[0] == 0:
        z3 = torch.zeros((0, 3), device=dev, dtype=torch.float32)
        z1 = torch.zeros((0,), device=dev, dtype=torch.float32)
        return LidarGeomFeatures(points_xyz=z3, edge_weight=z1, normals_lidar=z3, normal_valid=z1)

    if pts.shape[0] > max_points:
        stride = max(1, pts.shape[0] // max_points)
        pts = pts[::stride][:max_points]
        r = r[::stride][:max_points]

    # Sort by (elevation_bin, azimuth) so consecutive points lie on the same scan ring
    az = torch.atan2(pts[:, 1], pts[:, 0])  # [-pi, pi]
    el = torch.asin((pts[:, 2] / r.clamp_min(1e-4)).clamp(-1.0, 1.0))
    el_min, el_max = el.min(), el.max()
    el_bin = torch.floor((el - el_min) / ((el_max - el_min).clamp_min(1e-4)) * (eff_ring_bins - 1)).long()
    sort_key = el_bin.float() * 10.0 + (az + np.pi)
    order = torch.argsort(sort_key)
    pts = pts[order]
    r = r[order]
    el_bin = el_bin[order]

    n = pts.shape[0]
    same_prev = torch.zeros(n, dtype=torch.bool, device=dev)
    same_next = torch.zeros(n, dtype=torch.bool, device=dev)
    same_prev[1:] = el_bin[1:] == el_bin[:-1]
    same_next[:-1] = el_bin[:-1] == el_bin[1:]

    dr_prev = torch.zeros(n, device=dev)
    dr_next = torch.zeros(n, device=dev)
    dr_prev[1:] = torch.where(same_prev[1:], (r[1:] - r[:-1]).abs(), torch.zeros(n - 1, device=dev))
    dr_next[:-1] = torch.where(same_next[:-1], (r[:-1] - r[1:]).abs(), torch.zeros(n - 1, device=dev))
    dr = torch.maximum(dr_prev, dr_next)

    # Foreground occlusion edge: point is closer than its neighbor across a range jump
    fg_jump_prev = torch.zeros(n, device=dev)
    fg_jump_next = torch.zeros(n, device=dev)
    fg_jump_prev[1:] = torch.where(same_prev[1:], (r[:-1] - r[1:]).clamp_min(0.0), torch.zeros(n - 1, device=dev))
    fg_jump_next[:-1] = torch.where(same_next[:-1], (r[1:] - r[:-1]).clamp_min(0.0), torch.zeros(n - 1, device=dev))
    fg_jump = torch.maximum(fg_jump_prev, fg_jump_next)

    edge_weight = torch.sigmoid((fg_jump - range_jump_m) * 4.0)
    edge_weight = torch.where(dr > range_jump_m, edge_weight.clamp_min(0.35), torch.zeros_like(edge_weight))

    # Local surface normal from azimuth tangent x vertical/neighbor chord
    t_az = torch.zeros_like(pts)
    if n > 2:
        t_az[1:-1] = pts[2:] - pts[:-2]
    # Approximate cross-ring vector via small azimuth-matched vertical offset (next ring)
    # Fast robust normal: cross(tangent_az, radial_perp) or local 4-neighbor on planar proxy
    up_ref = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32).expand_as(pts)
    # If surface is vertical wall, tangent_az x up_ref gives wall normal; if ground, up_ref is normal.
    # Better: use local window of 8 sorted neighbors on smooth segments (where dr < 0.25m)
    smooth = same_prev & same_next & (dr < 0.25)
    # Use a 2nd-order local plane proxy: tangent_az and vertical neighbor if available, else smooth tangent
    normals = torch.cross(t_az, up_ref, dim=-1)
    n_len = torch.linalg.norm(normals, dim=-1, keepdim=True)
    # Points with near-zero t_az x up_ref are flat/ground-like -> fall back to up_ref
    is_ground = (pts[:, 2] < -0.35) & (n_len.squeeze(-1) < 0.15)
    normals = torch.where(is_ground[:, None], up_ref, normals)
    normals = normals / torch.linalg.norm(normals, dim=-1, keepdim=True).clamp_min(1e-6)
    # Orient normal toward sensor origin (-pts)
    toward = (-pts * normals).sum(dim=-1, keepdim=True)
    normals = torch.where(toward < 0, -normals, normals)
    normal_valid = (smooth & (torch.linalg.norm(t_az, dim=-1) > 0.02)).float()

    return LidarGeomFeatures(
        points_xyz=pts,
        edge_weight=edge_weight,
        normals_lidar=normals,
        normal_valid=normal_valid,
    )
