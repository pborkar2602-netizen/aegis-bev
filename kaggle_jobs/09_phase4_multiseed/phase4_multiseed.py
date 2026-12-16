"""Phase 4 Multi-Seed Error Bars: Train Seeds 1 & 2 of `ekf_gated` and aggregate 3-seed stats."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np


def _ensure_pkg() -> Path:
    if Path("/kaggle/input").exists():
        for p in Path("/kaggle/input").rglob("pyproject.toml"):
            py_root = str(p.parent / "python")
            if py_root not in sys.path:
                sys.path.insert(0, py_root)
            os.environ["PYTHONPATH"] = f"{py_root}:{os.environ.get('PYTHONPATH', '')}"
            cand = p.parent / "kaggle_jobs" / "05_phase2_se3_ekf_suite" / "phase2_se3_ekf_suite.py"
            if cand.exists():
                return cand
            hits = list(Path("/kaggle/input").rglob("phase2_se3_ekf_suite.py"))
            if hits:
                return hits[0]
            raise FileNotFoundError("phase2_se3_ekf_suite.py not found under /kaggle/input")
    repo = Path(__file__).resolve().parents[2]
    local_py = repo / "python"
    if str(local_py) not in sys.path:
        sys.path.insert(0, str(local_py))
    return repo / "kaggle_jobs" / "05_phase2_se3_ekf_suite" / "phase2_se3_ekf_suite.py"


def _aggregate_3_seeds(seed_summaries: list[dict]) -> dict:
    def _ms(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4)}

    regimes = {}
    for reg in seed_summaries[0]["test_ekf_gated"]:
        regimes[reg] = {
            m: _ms([s["test_ekf_gated"][reg]["all"][m] for s in seed_summaries])
            for m in ("occ_iou", "trav_macro_f1", "trav_f1_free", "ece", "se3_rot_err_deg_mean", "se3_trans_err_cm_mean")
        }

    closed = {}
    for scen in seed_summaries[0]["closed_loop_ekf_vs_ungated"]:
        closed[scen] = {
            m: _ms([s["closed_loop_ekf_vs_ungated"][scen]["ekf_gated"][m] for s in seed_summaries])
            for m in ("final_rot_deg", "final_trans_cm", "peak_rot_deg")
        }
    return {"num_seeds": len(seed_summaries), "five_regime_mean_std": regimes, "closed_loop_mean_std": closed}


def main() -> None:
    p2_script = _ensure_pkg()
    parser = argparse.ArgumentParser(description="Phase 4 Multi-Seed (Seeds 1 & 2) + 3-Seed Aggregation.")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/multiseed_out"))
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()

    import shutil
    import torch

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0

    ung_hits = sorted(Path("/kaggle/input").rglob("ungated_lccnet_best.pt"), key=lambda p: ("aegis-bev-05" not in str(p), str(p))) if Path("/kaggle/input").exists() else []
    s0_hits = sorted(Path("/kaggle/input").rglob("phase2_summary.json"), key=lambda p: ("aegis-bev-05" not in str(p), str(p))) if Path("/kaggle/input").exists() else []

    summaries: list[dict] = []
    if s0_hits:
        summaries.append(json.loads(s0_hits[0].read_text(encoding="utf-8")))

    for seed in (1, 2):
        sdir = args.out_dir / f"seed_{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        if ung_hits:
            udst = sdir / "ungated_lccnet" / "ungated_lccnet_best.pt"
            udst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ung_hits[0], udst)

        common = ["--epochs", str(args.epochs), "--batch-size", "4", "--lr", "0.0003", "--val-every", "5", "--max-wall-minutes", "180.0", "--out-dir", str(sdir), "--seed", str(seed)]
        if n_gpu > 1:
            cmd_tr = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n_gpu}", str(p2_script), "--arm", "ekf_gated", *common]
        else:
            cmd_tr = [sys.executable, str(p2_script), "--arm", "ekf_gated", *common]
        subprocess.run(cmd_tr, check=True)
        subprocess.run([sys.executable, str(p2_script), "--arm", "eval_only", *common], check=True)
        summaries.append(json.loads((sdir / "phase2_summary.json").read_text(encoding="utf-8")))

    agg = _aggregate_3_seeds(summaries)
    agg["elapsed_minutes"] = round((time.perf_counter() - t0) / 60.0, 2)
    (args.out_dir / "multiseed_3seed_summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print("[MULTISEED DONE]", json.dumps({"num_seeds": agg["num_seeds"], "elapsed_minutes": agg["elapsed_minutes"]}), flush=True)


if __name__ == "__main__":
    main()
