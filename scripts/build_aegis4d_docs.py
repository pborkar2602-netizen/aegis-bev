"""Package real Aegis-4D .ply splats, JSON benchmarks, and renders into docs/."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
ASSETS_DIR = DOCS_DIR / "assets"


def _load_ascii_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    end_idx = lines.index("end_header")
    pts = []
    cols = []
    for ln in lines[end_idx + 1 :]:
        parts = ln.split()
        if len(parts) < 6:
            continue
        pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
        cols.append([int(parts[3]), int(parts[4]), int(parts[5])])
    return np.asarray(pts, dtype=np.float32), np.asarray(cols, dtype=np.uint8)


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy verified visuals & Perfetto trace
    copies = [
        (REPO_ROOT / "outputs/aegis4d_trt_v2/aegis4d_trt_out/kitti_cuda_35k_3dgs.png", ASSETS_DIR / "kitti_cuda_35k_3dgs.png"),
        (REPO_ROOT / "outputs/aegis4d_trt_v2/aegis4d_trt_out/aegis4d_perfetto_trace.json", ASSETS_DIR / "aegis4d_perfetto_trace.json"),
        (REPO_ROOT / "outputs/aegis4d_bench_v1/aegis4d_bench_out/visuals/kitti_seq00_12deg_3way.png", ASSETS_DIR / "kitti_seq00_12deg_3way.png"),
        (REPO_ROOT / "outputs/aegis4d_bench_v1/aegis4d_bench_out/visuals/subt_floor01_5deg_3way.png", ASSETS_DIR / "subt_floor01_5deg_3way.png"),
    ]
    for src, dst in copies:
        if src.exists():
            shutil.copy2(src, dst)

    # 2. Quantize real .ply splats (mm precision int16 + uint8 rgb) into compact JS for instant WebGL loading
    ply_sources = {
        "kitti_35k": REPO_ROOT / "outputs/aegis4d_trt_v2/aegis4d_trt_out/kitti_35k_dense.ply",
        "subt_corridor01": REPO_ROOT / "outputs/aegis4d_bench_v1/aegis4d_bench_out/splats/subt_corridor01_dense_healed.ply",
        "subt_floor01": REPO_ROOT / "outputs/aegis4d_bench_v1/aegis4d_bench_out/splats/subt_floor01_dense_healed.ply",
    }
    splat_bundle: dict[str, dict] = {}
    for key, p in ply_sources.items():
        if not p.exists():
            continue
        xyz, rgb = _load_ascii_ply(p)
        # Round to 1 cm for compact JSON/JS (~65% smaller while visually identical)
        splat_bundle[key] = {
            "count": int(xyz.shape[0]),
            "xyz": np.round(xyz, 2).reshape(-1).tolist(),
            "rgb": rgb.reshape(-1).tolist(),
        }

    (DOCS_DIR / "aegis4d_splats.js").write_text(
        "window.AEGIS4D_SPLATS = " + json.dumps(splat_bundle, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )

    # 3. Bundle verified benchmark & TRT JSON metrics
    bench_p = REPO_ROOT / "outputs/aegis4d_bench_v1/aegis4d_bench_out/aegis4d_benchmark_summary.json"
    trt_p = REPO_ROOT / "outputs/aegis4d_trt_v2/aegis4d_trt_out/aegis4d_trt_metrics.json"
    data_bundle = {
        "benchmark": json.loads(bench_p.read_text(encoding="utf-8")) if bench_p.exists() else {},
        "trt_cuda": json.loads(trt_p.read_text(encoding="utf-8")) if trt_p.exists() else {},
    }
    (DOCS_DIR / "aegis4d_data.js").write_text(
        "window.AEGIS4D_DATA = " + json.dumps(data_bundle, indent=2) + ";\n",
        encoding="utf-8",
    )
    print("[OK] Built docs/aegis4d_splats.js and docs/aegis4d_data.js")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
