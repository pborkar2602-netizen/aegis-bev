"""Strict coordinate-frame contract for Camera (RDF), LiDAR (FLU), IMU Body, and BEV Grid."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import torch

from .lie import se3_inverse


class FrameId(str, Enum):
    CAM_RDF = "cam_rdf"       # +X Right, +Y Down, +Z Forward (Optical)
    LIDAR_FLU = "lidar_flu"   # +X Forward, +Y Left, +Z Up
    IMU_BODY = "imu_body"     # Normalized body frame (FLU)
    BEV_FLU = "bev_flu"       # Metric BEV grid frame aligned with ego FLU
    WORLD = "world"           # SubT-MRS global ground-truth map frame


@dataclass(frozen=True)
class TaggedSE3:
    """Type-checked SE(3) rigid transform mapping points from `src` frame into `dst` frame:
       p_{dst} = T_{dst <- src} @ p_{src}.
    """

    matrix: torch.Tensor
    dst: FrameId
    src: FrameId

    def __post_init__(self) -> None:
        if self.matrix.shape[-2:] != (4, 4):
            raise ValueError(f"TaggedSE3 requires (..., 4, 4) tensor, got {self.matrix.shape}")

    def inverse(self) -> "TaggedSE3":
        return TaggedSE3(matrix=se3_inverse(self.matrix), dst=self.src, src=self.dst)

    def compose(self, other: "TaggedSE3") -> "TaggedSE3":
        if self.src != other.dst:
            raise ValueError(
                f"Coordinate frame chain mismatch: cannot compose T[{self.dst} <- {self.src}] "
                f"with T[{other.dst} <- {other.src}]"
            )
        return TaggedSE3(matrix=self.matrix @ other.matrix, dst=self.dst, src=other.src)

    def __matmul__(self, other: "TaggedSE3") -> "TaggedSE3":
        return self.compose(other)

    def transform_points(self, points: torch.Tensor, frame: FrameId) -> torch.Tensor:
        """Transform 3D points (..., N, 3) expressed in `frame` into `self.dst`."""
        if frame != self.src:
            raise ValueError(
                f"Point cloud is in frame '{frame}', but transform expects src='{self.src}'"
            )
        R = self.matrix[..., :3, :3]  # (..., 3, 3)
        t = self.matrix[..., :3, 3]   # (..., 3)
        return points @ R.transpose(-1, -2) + t.unsqueeze(-2)


def canonical_cam_rdf_from_lidar_flu(
    translation_cam_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> TaggedSE3:
    """Return nominal T_{cam_rdf <- lidar_flu} for co-aligned forward-facing sensors.

    Axes mapping:
      X_cam (Right)   = -Y_lidar (Left)
      Y_cam (Down)    = -Z_lidar (Up)
      Z_cam (Forward) = +X_lidar (Forward)
    det(R) = +1 (proper right-handed SO(3) rotation).
    """
    T = torch.zeros((4, 4), dtype=dtype, device=device)
    T[0, 1] = -1.0
    T[1, 2] = -1.0
    T[2, 0] = 1.0
    T[0, 3] = translation_cam_m[0]
    T[1, 3] = translation_cam_m[1]
    T[2, 3] = translation_cam_m[2]
    T[3, 3] = 1.0
    return TaggedSE3(matrix=T, dst=FrameId.CAM_RDF, src=FrameId.LIDAR_FLU)


def project_lidar_to_image(
    points_lidar: torch.Tensor,
    T_cam_from_lidar: torch.Tensor,
    K: torch.Tensor,
    image_hw: tuple[int, int],
    min_depth_m: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project 3D LiDAR FLU points (B, N, 3) or (N, 3) onto 2D camera pixels (u, v).

    Args:
        points_lidar: (..., N, 3) points in LiDAR FLU coordinates.
        T_cam_from_lidar: (..., 4, 4) SE(3) matrix mapping LiDAR FLU -> Camera RDF.
        K: (..., 3, 3) pinhole intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
        image_hw: (H, W) pixel dimensions.
        min_depth_m: Minimum forward Z_cam depth to accept as in-frustum.

    Returns:
        uv: (..., N, 2) floating-point pixel coordinates (u in [0, W-1], v in [0, H-1]).
        depth: (..., N) forward optical depth Z_cam [m].
        valid: (..., N) boolean mask of points strictly inside camera frustum.
    """
    unbatched = points_lidar.ndim == 2
    if unbatched:
        points_lidar = points_lidar.unsqueeze(0)
    if T_cam_from_lidar.ndim == 2:
        T_cam_from_lidar = T_cam_from_lidar.unsqueeze(0)
    if K.ndim == 2:
        K = K.unsqueeze(0)

    R = T_cam_from_lidar[..., :3, :3]
    t = T_cam_from_lidar[..., :3, 3]
    pts_cam = points_lidar @ R.transpose(-1, -2) + t.unsqueeze(-2)  # (B, N, 3)

    depth = pts_cam[..., 2]
    z_safe = torch.clamp(depth, min=min_depth_m)

    fx = K[..., 0, 0].unsqueeze(-1)
    fy = K[..., 1, 1].unsqueeze(-1)
    cx = K[..., 0, 2].unsqueeze(-1)
    cy = K[..., 1, 2].unsqueeze(-1)

    u = fx * (pts_cam[..., 0] / z_safe) + cx
    v = fy * (pts_cam[..., 1] / z_safe) + cy
    uv = torch.stack([u, v], dim=-1)

    H, W = image_hw
    valid = (
        (depth >= min_depth_m)
        & (u >= 0.0)
        & (u <= float(W - 1))
        & (v >= 0.0)
        & (v <= float(H - 1))
    )

    if unbatched:
        return uv.squeeze(0), depth.squeeze(0), valid.squeeze(0)
    return uv, depth, valid
