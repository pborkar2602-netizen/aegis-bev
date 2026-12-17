"""Zero-shot cross-embodiment 3D camera-LiDAR outline & surface alignment."""

from .lidar_geom import LidarGeomFeatures, extract_lidar_features
from .monocular_geom import (
    CameraGeomFeatures,
    DepthAnythingV2Predictor,
    extract_camera_geometry,
)
from .outline_aligner import AlignResult, ZeroShotOutlineAligner
from .render_overlay import render_before_after_png

__all__ = [
    "AlignResult",
    "CameraGeomFeatures",
    "DepthAnythingV2Predictor",
    "LidarGeomFeatures",
    "ZeroShotOutlineAligner",
    "extract_camera_geometry",
    "extract_lidar_features",
    "render_before_after_png",
]
