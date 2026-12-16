"""Aggregate all verified Kaggle JSON/CSV outputs into `docs/data.json` for `docs/index.html`."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil


REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
DOCS = REPO / "docs"
ASSETS = DOCS / "assets"


def _read_json(rel: str) -> dict:
    return json.loads((OUT / rel).read_text(encoding="utf-8"))


def _read_csv_grouped(rel: str, key_col: str = "scenario") -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    with open(OUT / rel, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = row[key_col]
            parsed = {
                col: (val if col == key_col else (int(val) if col == "step" else float(val)))
                for col, val in row.items()
            }
            grouped.setdefault(k, []).append(parsed)
    return grouped


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    mp4_src = OUT / "trt_e2e_v7" / "trt_e2e_out" / "chaos_hud_demo.mp4"
    if mp4_src.exists():
        shutil.copy2(mp4_src, ASSETS / "chaos_hud_demo.mp4")
    trace_src = OUT / "trt_v2_v3" / "trt_v2_out" / "perfetto_trace_v2.json"
    if trace_src.exists():
        shutil.copy2(trace_src, ASSETS / "perfetto_trace_v2.json")

    p1_gated = _read_json("train_v8/aegis_ckpt/train_summary.json")
    p1_naive = _read_json("train_naive_v2/aegis_ckpt/train_summary.json")
    p2_v6 = _read_json("phase2_v6/phase2_out/phase2_summary.json")
    unimodal = _read_json("unimodal_v1/unimodal_out/unimodal_summary.json")
    trt_v3 = _read_json("trt_v2_v3/trt_v2_out/trt_v2_eval_metrics.json")
    trt_v1 = _read_json("trt_v2_v1/trt_v2_out/trt_v2_eval_metrics.json")
    kitti = _read_json("phase4_kitti_v4/phase4_out/kitti_benchmark_summary.json")
    astar = _read_json("phase4_kitti_v5/phase4_out/astar_collision_summary.json")
    multiseed = _read_json("phase4_multiseed_v1/multiseed_out/multiseed_3seed_summary.json")

    payload = {
        "phase1_ablation": {
            "precision_gated": p1_gated["test"],
            "naive_concat": p1_naive["test"],
        },
        "unimodal_baselines": {
            "lidar_only": unimodal["test_lidar_only"],
            "cam_only": unimodal["test_cam_only"],
        },
        "phase2_v6": {
            "five_regime_ekf": p2_v6["test_ekf_gated"],
            "five_regime_ungated": p2_v6["test_ungated_lccnet"],
            "closed_loop_summary": p2_v6["closed_loop_ekf_vs_ungated"],
            "curves": _read_csv_grouped("phase2_v6/phase2_out/ekf_vs_ungated_curves.csv"),
            "cov_trace": _read_csv_grouped("phase2_v6/phase2_out/ekf_dof_covariance_trace.csv"),
        },
        "trt_t4_cpp": {
            "v3_path_a": trt_v3,
            "v1_fast_fp16_int8": trt_v1,
        },
        "kitti_seq00": kitti,
        "astar_planner": astar,
        "multiseed_3seed": multiseed,
    }
    text = json.dumps(payload, indent=2)
    (DOCS / "data.json").write_text(text, encoding="utf-8")
    (DOCS / "data.js").write_text(f"window.AEGIS_DATA = {text};\n", encoding="utf-8")
    print(f"[OK] Wrote {DOCS / 'data.json'} and data.js ({(DOCS / 'data.json').stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
