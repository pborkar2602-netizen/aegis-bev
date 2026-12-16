"""Differentiable SO(3)/SE(3) Lie-group math, strict frame chains, and CPU reference IMU deskewing."""

from .lie import (
    so3_hat,
    so3_vee,
    so3_exp,
    so3_log,
    so3_left_jacobian,
    so3_left_jacobian_inv,
    so3_slerp,
    se3_hat,
    se3_vee,
    se3_exp,
    se3_log,
    se3_inverse,
    se3_adjoint,
    damped_se3_update,
)
from .frames import (
    FrameId,
    TaggedSE3,
    canonical_cam_rdf_from_lidar_flu,
    project_lidar_to_image,
)
from .imu_deskew_ref import (
    preintegrate_imu_knots,
    deskew_lidar_sweep_cpu,
)

__all__ = [
    "so3_hat",
    "so3_vee",
    "so3_exp",
    "so3_log",
    "so3_left_jacobian",
    "so3_left_jacobian_inv",
    "so3_slerp",
    "se3_hat",
    "se3_vee",
    "se3_exp",
    "se3_log",
    "se3_inverse",
    "se3_adjoint",
    "damped_se3_update",
    "FrameId",
    "TaggedSE3",
    "canonical_cam_rdf_from_lidar_flu",
    "project_lidar_to_image",
    "preintegrate_imu_knots",
    "deskew_lidar_sweep_cpu",
]
