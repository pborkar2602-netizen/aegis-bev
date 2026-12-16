"""Compact Uncertainty-Gated Cross-Modal BEV Architecture & Online se(3) Self-Calibration."""

from .aegis_net import (
    AegisModelConfig,
    BoundedLogVariance,
    CameraResNet18TruncFPN,
    PointPillarsTinyEncoder,
    BevScatterFrustumRef,
    PrecisionWeightedBevFusion,
    OnlineSE3DecalibrationHead,
    AegisBevNet,
    count_parameters,
)

__all__ = [
    "AegisModelConfig",
    "BoundedLogVariance",
    "CameraResNet18TruncFPN",
    "PointPillarsTinyEncoder",
    "BevScatterFrustumRef",
    "PrecisionWeightedBevFusion",
    "OnlineSE3DecalibrationHead",
    "AegisBevNet",
    "count_parameters",
]
