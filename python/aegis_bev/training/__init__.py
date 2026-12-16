"""Leakage-free multi-robot splits and the degradation-regime evaluation suite."""

from .splits import ROBOT_OF_SEQUENCE, SequenceSplit, split_shards_per_sequence
from .eval_suite import EVAL_REGIMES, evaluate_regime, evaluate_suite, regime_curriculum

__all__ = [
    "ROBOT_OF_SEQUENCE",
    "SequenceSplit",
    "split_shards_per_sequence",
    "EVAL_REGIMES",
    "evaluate_regime",
    "evaluate_suite",
    "regime_curriculum",
]
