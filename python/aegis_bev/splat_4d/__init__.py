"""Aegis-4D: Observability-gated LiDAR-anchored 3D Gaussian Splatting & sub-pixel SE(3) refiner."""

from .dense_map import (
    build_dense_multiframe_gaussians,
    register_lidar_icp,
    train_gaussian_map,
)
from .gaussian_map import (
    GaussianMap,
    build_lidar_gaussian_map,
    export_gaussian_ply,
    observability_gated_paint,
    render_gaussians,
)
from .pose_refiner import SplatPoseRefiner, compute_psnr, compute_ssim, photometric_gate_select

__all__ = [
    "GaussianMap",
    "SplatPoseRefiner",
    "build_dense_multiframe_gaussians",
    "build_lidar_gaussian_map",
    "compute_psnr",
    "compute_ssim",
    "export_gaussian_ply",
    "observability_gated_paint",
    "photometric_gate_select",
    "register_lidar_icp",
    "render_gaussians",
    "train_gaussian_map",
]
