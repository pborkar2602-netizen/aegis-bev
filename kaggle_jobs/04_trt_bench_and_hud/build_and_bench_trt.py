"""Phase 6+7: Build TensorRT 10.9 FP16 + INT8 Engines, Verify C++ Accuracy Parity, Measure
Latency & Closed-Loop SE(3) Convergence, and Render Multi-Robot Chaos HUD."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys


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


def write_aeg2_frame(shard_path: Path, out_path: Path, robot_id: int) -> None:
    """Serialize one SubT-MRS `.npz` shard into AEG2 binary format for C++ / TensorRT."""
    import numpy as np
    from PIL import Image

    data = np.load(shard_path)
    img = Image.open(io.BytesIO(data["rgb_jpeg"].tobytes())).convert("RGB")
    orig_w, orig_h = img.size
    if (orig_h, orig_w) != (480, 640):
        img = img.resize((640, 480), Image.BILINEAR)
    rgb_chw = np.ascontiguousarray((np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1))

    K_cam = np.ascontiguousarray(data["K_cam"], dtype=np.float32).copy()
    K_cam[0, 0] *= 640.0 / float(orig_w)
    K_cam[0, 2] *= 640.0 / float(orig_w)
    K_cam[1, 1] *= 480.0 / float(orig_h)
    K_cam[1, 2] *= 480.0 / float(orig_h)

    T_cl = np.ascontiguousarray(data["T_cam_from_lidar"], dtype=np.float32)
    pts = np.asarray(data["points_xyzi"], dtype=np.float32)
    if pts.shape[0] > 16384:
        pts = pts[np.linspace(0, pts.shape[0] - 1, 16384, dtype=np.int64)]
    pts = np.ascontiguousarray(pts, dtype=np.float32)

    occ = np.ascontiguousarray(data["occupancy"], dtype=np.uint8)
    obs = np.ascontiguousarray(data["observed_mask"], dtype=np.uint8)
    trav = np.ascontiguousarray(data["traversability"], dtype=np.uint8)

    with open(out_path, "wb") as f:
        f.write(b"AEG2")
        f.write(struct.pack("<ii", int(robot_id), int(pts.shape[0])))
        f.write(T_cl.tobytes())
        f.write(K_cam.tobytes())
        f.write(rgb_chw.tobytes())
        f.write(pts.tobytes())
        f.write(occ.tobytes())
        f.write(obs.tobytes())
        f.write(trav.tobytes())


def main() -> None:
    input_root = Path("/kaggle/input")
    src_dir = next(input_root.rglob("CMakeLists.txt")).parent
    py_root = str(src_dir / "python")
    if py_root not in sys.path:
        sys.path.insert(0, py_root)
    from aegis_bev.training import split_shards_per_sequence

    trt_dir = next(input_root.rglob("NvInferRuntime.h")).parent.parent
    if not (trt_dir / "include" / "NvOnnxParser.h").exists():
        raise FileNotFoundError(f"NvOnnxParser.h not found in {trt_dir / 'include'}")
    onnx_hits = list(input_root.rglob("aegis_bev_plugin_v3.onnx"))
    if not onnx_hits:
        raise FileNotFoundError("aegis_bev_plugin_v3.onnx not found under /kaggle/input")
    onnx_path = onnx_hits[0]

    # Stage TensorRT soname symlinks
    trt_lib_stage = Path("/tmp/trt_libs")
    trt_lib_stage.mkdir(parents=True, exist_ok=True)
    for so_file in (trt_dir / "lib").glob("*.so*"):
        dst = trt_lib_stage / so_file.name
        if not dst.exists():
            dst.symlink_to(so_file)
        parts = so_file.name.split(".so.")
        if len(parts) == 2:
            major = parts[1].split(".")[0]
            for alias in [f"{parts[0]}.so.{major}", f"{parts[0]}.so"]:
                p = trt_lib_stage / alias
                if not p.exists():
                    p.symlink_to(so_file)

    if not any(trt_lib_stage.glob("libnvonnxparser.so*")):
        raise FileNotFoundError(f"libnvonnxparser.so* not found under {trt_dir / 'lib'} or {trt_lib_stage}")

    build_dir = Path("/tmp/build_trt_e2e")
    if build_dir.exists():
        shutil.rmtree(build_dir)

    run([
        "cmake", "-B", str(build_dir), "-S", str(src_dir), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=75",
        f"-DTENSORRT_ROOT={trt_dir}",
    ])
    run(["cmake", "--build", str(build_dir), "-j4"])

    work = Path("/kaggle/working")
    e2e_out = work / "trt_e2e_out"
    e2e_out.mkdir(parents=True, exist_ok=True)

    run_env = os.environ.copy()
    run_env["LD_LIBRARY_PATH"] = f"{trt_lib_stage}:{build_dir}:{run_env.get('LD_LIBRARY_PATH', '')}"

    all_shards = sorted(input_root.rglob("frame_*.npz"))
    if not all_shards:
        raise FileNotFoundError("No SubT-MRS frame_*.npz shards found under /kaggle/input")

    split = split_shards_per_sequence(all_shards)
    robot_map = {"Corridor01": 0, "Cave03": 1, "Floor01": 1}

    test_dir = Path("/tmp/aeg2_test")
    calib_dir = Path("/tmp/aeg2_calib")
    shutil.rmtree(test_dir, ignore_errors=True)
    shutil.rmtree(calib_dir, ignore_errors=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)

    test_shards = split.test_all
    for idx, sp in enumerate(test_shards):
        write_aeg2_frame(sp, test_dir / f"frame_{idx:06d}.bin", robot_map.get(sp.parent.name, 0))

    # Balanced INT8 calibration set (<= 64 frames from the training split only)
    train_by_seq: dict[str, list[Path]] = {}
    for p in split.train:
        train_by_seq.setdefault(p.parent.name, []).append(p)
    calib_shards: list[Path] = []
    per_seq_cap = max(1, 64 // max(1, len(train_by_seq)))
    for seq in sorted(train_by_seq):
        seq_frames = train_by_seq[seq]
        take = min(per_seq_cap, len(seq_frames))
        step = len(seq_frames) / float(take)
        calib_shards.extend(seq_frames[int(i * step)] for i in range(take))
    for idx, sp in enumerate(calib_shards):
        write_aeg2_frame(sp, calib_dir / f"frame_{idx:06d}.bin", robot_map.get(sp.parent.name, 0))

    print(
        f"[AEG2-PREP] Staged {len(test_shards)} held-out test frames -> {test_dir}, "
        f"{len(calib_shards)} training-split calibration frames -> {calib_dir}",
        flush=True,
    )

    bench_bin = build_dir / "aegis_trt_e2e_bench"
    if not bench_bin.exists():
        raise FileNotFoundError(f"Expected binary {bench_bin} was not built (check NVONNXPARSER_LIBRARY in CMake output)")
    hud_per_robot = "300" if len(split.test) == 1 else "200"
    cmd = [str(bench_bin), str(onnx_path), str(e2e_out), str(test_dir), str(calib_dir), hud_per_robot]
    run(cmd, env=run_env)

    hud_dir = e2e_out / "hud_frames"
    mp4_path = e2e_out / "chaos_hud_demo.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and hud_dir.exists():
        run([
            ffmpeg_bin, "-y", "-framerate", "10",
            "-i", str(hud_dir / "frame_%06d.ppm"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(mp4_path),
        ])
        shutil.rmtree(hud_dir, ignore_errors=True)

    csv_text = (
        (e2e_out / "benchmark_p50_p99_p999.csv").read_text(encoding="utf-8")
        if (e2e_out / "benchmark_p50_p99_p999.csv").exists()
        else ""
    )
    se3_csv = (
        (e2e_out / "se3_convergence_curve.csv").read_text(encoding="utf-8")
        if (e2e_out / "se3_convergence_curve.csv").exists()
        else ""
    )
    trt_eval = (
        json.loads((e2e_out / "trt_eval_metrics.json").read_text(encoding="utf-8"))
        if (e2e_out / "trt_eval_metrics.json").exists()
        else {}
    )
    summary = {
        "onnx_source": str(onnx_path),
        "trt_root": str(trt_dir),
        "build_dir": str(build_dir),
        "split_summary": split.summary(),
        "engine_built": (e2e_out / "aegis_bev_fp16.engine").exists(),
        "int8_engine_built": (e2e_out / "aegis_bev_int8.engine").exists(),
        "perfetto_trace": (e2e_out / "perfetto_trace.json").exists(),
        "chaos_hud_mp4": mp4_path.exists(),
        "trt_eval_metrics": trt_eval,
        "benchmark_csv": csv_text,
        "se3_convergence_csv_head": "\n".join(se3_csv.splitlines()[:12]),
        "status": "e2e_bench_complete",
    }
    (work / "e2e_trt_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
