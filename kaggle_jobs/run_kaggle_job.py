"""Local Kaggle CLI wrapper for pushing Aegis-BEV batch jobs while protecting GPU quota.

Usage examples:
  python kaggle_jobs/run_kaggle_job.py 00_container_probe --dry-run
  python kaggle_jobs/run_kaggle_job.py 00_container_probe --username <your_kaggle_id> --push
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = REPO_ROOT / "kaggle_jobs"


def find_kaggle_credentials() -> tuple[bool, str]:
    env_token = os.environ.get("KAGGLE_API_TOKEN") or (
        os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    )
    if env_token:
        return True, "Environment variables (KAGGLE_API_TOKEN / KAGGLE_USERNAME)"

    default_token = Path.home() / ".kaggle" / "access_token"
    if default_token.exists():
        return True, str(default_token)

    default_json = Path.home() / ".kaggle" / "kaggle.json"
    if default_json.exists():
        return True, str(default_json)

    return False, (
        f"No Kaggle credentials found at {default_json} or in KAGGLE_API_TOKEN.\n"
        "To configure:\n"
        "  1. Sign in at https://www.kaggle.com -> Settings -> API -> Create New Token\n"
        f"  2. Save kaggle.json to {default_json}"
    )


def prepare_metadata(job_dir: Path, username: str) -> Path:
    template_path = job_dir / "kernel-metadata.template.json"
    if not template_path.exists():
        raise FileNotFoundError(f"Missing template: {template_path}")

    data = json.loads(template_path.read_text(encoding="utf-8"))
    data["id"] = str(data["id"]).replace("<KAGGLE_USERNAME>", username)

    code_file = job_dir / str(data["code_file"])
    if not code_file.exists():
        raise FileNotFoundError(f"Missing job entrypoint: {code_file}")

    out_meta = job_dir / "kernel-metadata.json"
    out_meta.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out_meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate or push an Aegis-BEV Kaggle batch job.")
    parser.add_argument("job_name", help="Subdirectory inside kaggle_jobs/, e.g. 00_container_probe")
    parser.add_argument("--username", default="local-dry-run", help="Your Kaggle username")
    parser.add_argument("--dry-run", action="store_true", help="Validate metadata & script locally without pushing")
    parser.add_argument("--push", action="store_true", help="Push batch job via `kaggle kernels push`")
    args = parser.parse_args()

    job_dir = JOBS_DIR / args.job_name
    if not job_dir.is_dir():
        print(f"[ERROR] Unknown job directory: {job_dir}", file=sys.stderr)
        return 1

    meta_path = prepare_metadata(job_dir, args.username)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print(f"[OK] Validated job '{args.job_name}' -> id='{meta['id']}', enable_gpu={meta['enable_gpu']}")

    if args.dry_run and not args.push:
        creds_ok, msg = find_kaggle_credentials()
        print(f"[INFO] Credential check: {'READY (' + msg + ')' if creds_ok else msg}")
        return 0

    if args.push:
        creds_ok, msg = find_kaggle_credentials()
        if not creds_ok:
            print(f"[BLOCKED] {msg}", file=sys.stderr)
            return 2
        kaggle_exe = Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle")
        cmd = [str(kaggle_exe), "kernels", "push", "-p", str(job_dir)]
        print(f"[RUN] {' '.join(cmd)}")
        return subprocess.call(cmd)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
