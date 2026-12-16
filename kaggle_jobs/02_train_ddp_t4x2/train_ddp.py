"""Phase 3: Multi-robot DDP training of the precision-gated AegisBevNet on Kaggle Tesla T4 x2.

Trains on real DARPA SubT-MRS frames from two platforms (Corridor01 wheeled UGV + Floor01
Boston Dynamics Spot legged robot), with per-sequence leakage-guarded train/val/test splits.
Checkpoint selection uses the validation split only; the final report is the held-out test
split under five deterministic degradation regimes, broken down per robot.

All logic lives in `aegis_bev.training.trainer` so the naive-concat ablation
(`02b_train_naive_ablation`) is guaranteed to be identical except for `fusion_mode`.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


def _ensure_pkg() -> None:
    if Path("/kaggle/input").exists():
        for p in Path("/kaggle/input").rglob("pyproject.toml"):
            py_root = str(p.parent / "python")
            if py_root not in sys.path:
                sys.path.insert(0, py_root)
            os.environ["PYTHONPATH"] = f"{py_root}:{os.environ.get('PYTHONPATH', '')}"
            break


if __name__ == "__main__":
    _ensure_pkg()
    from aegis_bev.training.trainer import run_training

    run_training(os.path.abspath(__file__), default_fusion_mode="precision_gated")
