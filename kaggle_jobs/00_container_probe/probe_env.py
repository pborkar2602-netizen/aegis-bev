"""Phase 1D (0-GPU): Detect archive magic of Corridor01 download and inspect rosbag topics."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tarfile
import zipfile


def main() -> None:
    subprocess.check_call(["pip", "install", "-q", "gdown", "rosbags"])
    import gdown
    from rosbags.highlevel import AnyReader

    work = Path("/kaggle/working/corridor01_probe")
    work.mkdir(parents=True, exist_ok=True)
    raw_path = work / "corridor01.bin"
    if not raw_path.exists():
        gdown.download(id="1aIIqPiE10nX3IhidpxKhc4Psq-AMER1X", output=str(raw_path), quiet=True)

    magic = raw_path.read_bytes()[:32]
    print(f"[MAGIC] hex={magic[:16].hex()} ascii={magic[:32]!r}", flush=True)

    bag_path: Path | None = None
    if zipfile.is_zipfile(raw_path):
        print("[ARCHIVE] Detected ZIP!", flush=True)
        with zipfile.ZipFile(raw_path, "r") as zf:
            print("[ZIP NAMES]", zf.namelist()[:20], flush=True)
            zf.extractall(work / "extracted")
    elif tarfile.is_tarfile(raw_path):
        print("[ARCHIVE] Detected TAR!", flush=True)
        with tarfile.open(raw_path, "r:*") as tf:
            print("[TAR NAMES]", tf.getnames()[:20], flush=True)
            tf.extractall(work / "extracted")
    elif magic.startswith(b"#ROSBAG"):
        bag_path = raw_path

    if bag_path is None:
        bags = list((work / "extracted").rglob("*.bag"))
        print(f"[BAGS FOUND] {bags}", flush=True)
        if bags:
            bag_path = bags[0]

    if bag_path is not None:
        with AnyReader([bag_path]) as reader:
            topics = {c.topic: {"msgtype": c.msgtype, "count": c.msgcount} for c in reader.connections}
            print("[TOPICS]", json.dumps(topics, indent=2), flush=True)


if __name__ == "__main__":
    main()
