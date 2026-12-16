"""SubT-MRS raycast BEV supervision generator and physical sensor degradation curriculum."""

from .bev_gt import (
    BevConfig,
    accumulate_pose_registered_submap,
    build_raycast_bev_targets,
)
from .corruptions import (
    CorruptionConfig,
    CorruptedSample,
    PhysicalCorruptionCurriculum,
)
from .dataset import SubtMrsShardDataset
from .mei_camera import build_mei_to_pinhole_remap_grid, rectify_image_with_grid
from .vlp16_decoder import decode_vlp16_packets

__all__ = [
    "BevConfig",
    "accumulate_pose_registered_submap",
    "build_raycast_bev_targets",
    "CorruptionConfig",
    "CorruptedSample",
    "PhysicalCorruptionCurriculum",
    "SubtMrsShardDataset",
    "build_mei_to_pinhole_remap_grid",
    "rectify_image_with_grid",
    "decode_vlp16_packets",
]
