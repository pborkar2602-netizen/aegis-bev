"""Phase 3B: Naive-Concat fusion ablation (multi-robot) on Kaggle Tesla T4 x2.

Byte-identical data split, schedule, loss, curriculum, evaluation suite and checkpoint-selection
rule to `02_train_ddp_t4x2` (both call `aegis_bev.training.trainer.run_training`); only
`fusion_mode="naive_concat"` differs, so any metric gap is attributable to the fusion design.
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

    run_training(os.path.abspath(__file__), default_fusion_mode="naive_concat")
