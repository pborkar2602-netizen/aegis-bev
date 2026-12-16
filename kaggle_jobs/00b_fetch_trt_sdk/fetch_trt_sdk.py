"""Phase 0B (Zero-GPU): Fetch NVIDIA TensorRT 10 C++ headers & shared libraries cleanly.

Downloads official `libnvinfer-headers-dev`, `libnvinfer-dev`, `libnvinfer10`,
`libnvinfer-plugin10`, and `libnvinfer-plugin-dev` .deb packages from NVIDIA's public
Ubuntu 24.04 CUDA repo and extracts them via `dpkg-deb -x` (zero sudo required) into
`/kaggle/working/tensorrt-sdk/` (`include/` and `lib/`).

Once complete, click "Save Version -> Create Kaggle Dataset" (or `kaggle datasets create`
from downloaded output) as `tensorrt-sdk` so CMake builds point `-DTENSORRT_ROOT=...`.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request


REPO_BASE = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64"
TARGET_PKGS = [
    "libnvinfer-headers-dev",
    "libnvinfer-headers-plugin-dev",
    "libnvinfer10",
    "libnvinfer-dev",
    "libnvinfer-plugin10",
    "libnvinfer-plugin-dev",
    "libnvonnxparsers10",
    "libnvonnxparsers-dev",
]


def parse_latest_pkg_urls(packages_gz_bytes: bytes) -> dict[str, str]:
    text = gzip.decompress(packages_gz_bytes).decode("utf-8", errors="replace")
    entries = text.strip().split("\n\n")
    best: dict[str, tuple[str, str]] = {}

    for entry in entries:
        pkg_m = re.search(r"^Package:\s*(\S+)", entry, re.MULTILINE)
        ver_m = re.search(r"^Version:\s*(\S+)", entry, re.MULTILINE)
        fn_m = re.search(r"^Filename:\s*(\S+)", entry, re.MULTILINE)
        if not (pkg_m and ver_m and fn_m):
            continue
        pkg, ver, fn = pkg_m.group(1), ver_m.group(1), fn_m.group(1)
        if pkg not in TARGET_PKGS:
            continue
        if not ver.startswith("10.9."):
            continue
        if pkg not in best or ver > best[pkg][0]:
            best[pkg] = (ver, f"{REPO_BASE}/{fn.lstrip('./')}")

    return {k: v[1] for k, v in best.items()}


def main() -> None:
    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs/trt_fetch")
    deb_dir = work_dir / "debs"
    extract_dir = work_dir / "extracted"
    sdk_dir = work_dir / "tensorrt-sdk"
    deb_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    (sdk_dir / "include").mkdir(parents=True, exist_ok=True)
    (sdk_dir / "lib").mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Fetching Package index from {REPO_BASE}/Packages.gz ...")
    with urllib.request.urlopen(f"{REPO_BASE}/Packages.gz", timeout=60) as resp:
        pkg_urls = parse_latest_pkg_urls(resp.read())

    print("[2/4] Resolved TensorRT packages:")
    for k, url in sorted(pkg_urls.items()):
        print(f"  - {k}: {url}")
    if len(pkg_urls) != len(TARGET_PKGS):
        missing = sorted(set(TARGET_PKGS) - set(pkg_urls))
        raise RuntimeError(f"Failed to resolve all TensorRT 10.9 packages. Missing: {missing}")

    for pkg, url in sorted(pkg_urls.items()):
        deb_path = deb_dir / Path(url).name
        print(f"  Downloading {deb_path.name} ...", flush=True)
        subprocess.check_call([
            "curl", "-fSL", "--retry", "3", "--connect-timeout", "15", "--max-time", "180",
            "-o", str(deb_path), url,
        ])
        subprocess.check_call(["dpkg-deb", "-x", str(deb_path), str(extract_dir)])

    print("[3/4] Organizing clean include/ and lib/ tree ...")
    for hdr in extract_dir.rglob("*.h"):
        shutil.copy2(hdr, sdk_dir / "include" / hdr.name)

    for so_file in extract_dir.rglob("libnv*.so*"):
        dst = sdk_dir / "lib" / so_file.name
        if so_file.is_symlink():
            target = so_file.resolve().name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(target)
        else:
            shutil.copy2(so_file, dst)

    # Clean temporary deb/extract dirs to keep Kaggle output compact
    shutil.rmtree(deb_dir, ignore_errors=True)
    shutil.rmtree(extract_dir, ignore_errors=True)

    if not (sdk_dir / "include" / "NvOnnxParser.h").exists():
        raise FileNotFoundError("NvOnnxParser.h missing from extracted TensorRT SDK include/")
    if not (sdk_dir / "lib" / "libnvonnxparser.so.10.9.0").exists():
        raise FileNotFoundError("libnvonnxparser.so.10.9.0 missing from extracted TensorRT SDK lib/")

    headers = sorted(p.name for p in (sdk_dir / "include").glob("Nv*.h"))
    libs = sorted(p.name for p in (sdk_dir / "lib").glob("libnvinfer*"))
    onnx_libs = sorted(p.name for p in (sdk_dir / "lib").glob("libnvonnxparser*"))
    manifest = {
        "sdk_dir": str(sdk_dir),
        "nvinfer_headers_count": len(headers),
        "nvinfer_headers_sample": headers[:12],
        "libnvinfer_libs": libs,
        "nvonnxparser_libs": onnx_libs,
    }
    (work_dir / "trt_sdk_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[4/4] Done:")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
