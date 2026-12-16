"""Observability-Gated 6-DoF Lie-Group SE(3) Kalman Filter (`Aegis-BEV v2.0`).

Additive Phase 2 research package implementing heteroscedastic per-DoF covariance
prediction on se(3), Mahalanobis shock gating, closed-loop SE(3) state estimation,
matched ungated baseline comparison, and multi-scenario rollout evaluation.
"""

from .closed_loop_eval import SCENARIO_SPECS, run_closed_loop_benchmark
from .lie_ekf import FixedDampingSE3Filter, SE3LieGroupEKF, se3_residual_deg_cm
from .models_v2 import (
    AegisBevV2Net,
    AegisV2Loss,
    EKFCorruptionCurriculum,
    HeteroscedasticSE3Head,
    UngatedSE3Head,
    export_aegis_v2_onnx,
)

__all__ = [
    "AegisBevV2Net",
    "AegisV2Loss",
    "EKFCorruptionCurriculum",
    "FixedDampingSE3Filter",
    "HeteroscedasticSE3Head",
    "SCENARIO_SPECS",
    "SE3LieGroupEKF",
    "UngatedSE3Head",
    "export_aegis_v2_onnx",
    "run_closed_loop_benchmark",
    "se3_residual_deg_cm",
]
