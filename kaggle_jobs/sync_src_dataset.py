"""Stage and upload Aegis-BEV source code as a private Kaggle Dataset (`<user>/aegis-bev-src`).

Excludes .venv, outputs, caches, and credentials so the dataset stays < 2 MB and
updates in ~3 seconds via `kaggle datasets create` / `kaggle datasets version`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_PATHS = ["python", "csrc", "kaggle_jobs/05_phase2_se3_ekf_suite/phase2_se3_ekf_suite.py", "CMakeLists.txt", "pyproject.toml", "README.md"]


def stage_source_tree(dst_dir: Path, username: str, slug: str = "aegis-bev-src") -> Path:
    for rel in INCLUDE_PATHS:
        src = REPO_ROOT / rel
        if not src.exists():
            continue
        dst = dst_dir / rel
        if src.is_dir():
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.egg-info"),
                dirs_exist_ok=True,
            )
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    meta = {
        "title": slug,
        "id": f"{username}/{slug}",
        "licenses": [{"name": "MIT"}],
    }
    meta_path = dst_dir / "dataset-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload or update Aegis-BEV source dataset on Kaggle.")
    parser.add_argument("--username", required=True, help="Kaggle username (e.g. prajwaloo1)")
    parser.add_argument("--slug", default="aegis-bev-src", help="Kaggle dataset slug")
    parser.add_argument("--message", default="Sync aegis-bev source tree", help="Version commit message")
    parser.add_argument("--dry-run", action="store_true", help="Stage files locally without uploading")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="aegis_src_stage_") as tmp:
        stage_dir = Path(tmp)
        stage_source_tree(stage_dir, args.username, args.slug)
        file_count = sum(1 for p in stage_dir.rglob("*") if p.is_file())
        print(f"[OK] Staged {file_count} files for {args.username}/{args.slug}")
        if args.dry_run:
            return 0

        kaggle_exe = Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle")
        # Check if dataset already exists
        status_proc = subprocess.run(
            [str(kaggle_exe), "datasets", "status", f"{args.username}/{args.slug}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if status_proc.returncode == 0:
            cmd = [
                str(kaggle_exe),
                "datasets",
                "version",
                "-p",
                str(stage_dir),
                "-m",
                args.message,
                "--dir-mode",
                "zip",
            ]
        else:
            cmd = [
                str(kaggle_exe),
                "datasets",
                "create",
                "-p",
                str(stage_dir),
                "--dir-mode",
                "zip",
            ]
        print(f"[RUN] {' '.join(cmd)}")
        return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
