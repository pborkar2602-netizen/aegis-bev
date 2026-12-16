"""Phase 4+5 Smoke Test on Kaggle GPU: Compile CUDA/TensorRT 10 IPluginV3, capture ptxas & bench."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess


def run(cmd: list[str], env: dict[str, str] | None = None) -> str:
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.stdout + "\n" + proc.stderr


def discover_inputs() -> tuple[Path, Path]:
    input_root = Path("/kaggle/input")
    print(f"[INPUTS] Top-level /kaggle/input: {sorted(p.name for p in input_root.iterdir())}", flush=True)

    cmake_hits = list(input_root.rglob("CMakeLists.txt"))
    if not cmake_hits:
        raise FileNotFoundError(f"Could not locate CMakeLists.txt under {input_root}")
    src_dir = cmake_hits[0].parent

    nvinfer_hits = list(input_root.rglob("NvInfer.h"))
    if not nvinfer_hits:
        raise FileNotFoundError(f"Could not locate NvInfer.h under {input_root}")
    # NvInfer.h lives in <trt_root>/include/NvInfer.h
    trt_dir = nvinfer_hits[0].parent.parent
    print(f"[RESOLVED] src_dir={src_dir}, trt_dir={trt_dir}", flush=True)
    return src_dir, trt_dir


def main() -> None:
    work = Path("/kaggle/working")
    src_dir, trt_dir = discover_inputs()

    run(["nvidia-smi"])
    nvcc_bin = "/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").exists() else "nvcc"
    run([nvcc_bin, "--version"])

    build_dir = Path("/tmp/build_cuda")
    if build_dir.exists():
        shutil.rmtree(build_dir)

    print(f"[TRT LIBS] {sorted(p.name for p in (trt_dir / 'lib').iterdir())}", flush=True)

    run([
        "cmake",
        "-B", str(build_dir),
        "-S", str(src_dir),
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CUDA_ARCHITECTURES=75",
        f"-DTENSORRT_ROOT={trt_dir}",
    ])

    build_log = run(["cmake", "--build", str(build_dir), "-j4"])
    (work / "ptxas_build_log.txt").write_text(build_log, encoding="utf-8")

    # Create soname symlinks (libnvinfer.so.10 -> libnvinfer.so.10.9.0) in /tmp/trt_libs
    # because Kaggle dataset mounts strip symlinks from read-only /kaggle/input.
    trt_lib_stage = Path("/tmp/trt_libs")
    trt_lib_stage.mkdir(parents=True, exist_ok=True)
    for so_file in (trt_dir / "lib").glob("*.so.*"):
        dst = trt_lib_stage / so_file.name
        if not dst.exists():
            dst.symlink_to(so_file)
        # e.g. libnvinfer.so.10.9.0 -> libnvinfer.so.10 and libnvinfer.so
        parts = so_file.name.split(".so.")
        if len(parts) == 2:
            major = parts[1].split(".")[0]
            soname = trt_lib_stage / f"{parts[0]}.so.{major}"
            base = trt_lib_stage / f"{parts[0]}.so"
            if not soname.exists():
                soname.symlink_to(so_file)
            if not base.exists():
                base.symlink_to(so_file)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{build_dir}:{trt_lib_stage}:{trt_dir / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    smoke_exe = build_dir / "aegis_cuda_trt_smoke"
    run([str(smoke_exe)], env=env)


if __name__ == "__main__":
    main()
