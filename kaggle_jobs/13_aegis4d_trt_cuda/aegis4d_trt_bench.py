"""Milestone 3: TensorRT 10.9 FP16 DepthAnythingV2 + Bare-Metal CUDA sm_75 35k-Gaussian Benchmark."""

from __future__ import annotations

import json
import math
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


def main() -> int:
    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForDepthEstimation

    input_root = Path("/kaggle/input")
    src_dir = next(input_root.rglob("CMakeLists.txt")).parent
    py_root = str(src_dir / "python")
    if py_root not in sys.path:
        sys.path.insert(0, py_root)

    from aegis_bev.kitti.kitti_dataset import discover_kitti_sequences, parse_kitti_calib
    from aegis_bev.math_se3 import se3_exp
    from aegis_bev.splat_4d import build_dense_multiframe_gaussians, export_gaussian_ply, train_gaussian_map
    from aegis_bev.zero_shot import extract_lidar_features

    trt_dir = next(input_root.rglob("NvInferRuntime.h")).parent.parent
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

    build_dir = Path("/tmp/build_aegis4d_trt")
    if build_dir.exists():
        shutil.rmtree(build_dir)
    run([
        "cmake", "-B", str(build_dir), "-S", str(src_dir), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=75",
        f"-DTENSORRT_ROOT={trt_dir}",
    ])
    run(["cmake", "--build", str(build_dir), "--target", "aegis4d_trt_bench", "-j4"])

    work = Path("/kaggle/working")
    out_dir = work / "aegis4d_trt_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export frozen Depth-Anything-V2-Small to static ONNX (1, 3, 252, 504)
    onnx_path = work / "depth_anything_v2_small.onnx"
    class _DepthWrap(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.m(pixel_values=pixel_values).predicted_depth

    da_model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").eval().cpu()
    dummy = torch.randn(1, 3, 252, 504, dtype=torch.float32)
    torch.onnx.export(
        _DepthWrap(da_model),
        dummy,
        str(onnx_path),
        input_names=["pixel_values"],
        output_names=["predicted_depth"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    del da_model
    print(f"[OK] Exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 2. Build dense 35,000-Gaussian KITTI scene
    kitti_seqs = discover_kitti_sequences(input_root)
    calib_p, img_dir, velo_dir = kitti_seqs["00"]
    K_kitti, T_kitti = parse_kitti_calib(calib_p)
    samples = []
    for img_p in sorted(img_dir.glob("*.png"))[:18]:
        velo_p = velo_dir / f"{img_p.stem}.bin"
        if not velo_p.exists():
            continue
        rgb = np.array(Image.open(img_p).convert("RGB"))
        pts = np.fromfile(velo_p, dtype=np.float32).reshape(-1, 4)
        samples.append((rgb, pts, K_kitti, T_kitti))

    device = torch.device("cuda")
    gmap_raw, T_wl_list = build_dense_multiframe_gaussians(
        samples, device=device, max_gaussians=35000, per_frame_cap=2800
    )
    gmap = train_gaussian_map(
        gmap_raw, samples, T_wl_list, steps=140, lr=0.03, render_hw=(160, 320), max_gaussians_render=6000
    )
    export_gaussian_ply(gmap, out_dir / "kitti_35k_dense.ply")

    # Prepare frame 0 scene binary at 256x512
    rgb0, pts0, K0, T0 = samples[0]
    rh, rw = 256, 512
    oh, ow = rgb0.shape[:2]
    K_scaled = K0.copy()
    K_scaled[0, 0] *= rw / float(ow)
    K_scaled[0, 2] *= rw / float(ow)
    K_scaled[1, 1] *= rh / float(oh)
    K_scaled[1, 2] *= rh / float(oh)

    tgt = F.interpolate(
        (torch.from_numpy(rgb0).float().permute(2, 0, 1).unsqueeze(0) / 255.0),
        size=(rh, rw),
        mode="bilinear",
        align_corners=False,
    )[0].contiguous().numpy().astype(np.float32)

    lidar0 = extract_lidar_features(pts0, device="cpu", max_points=6144)
    xi_k = torch.tensor([[0.06, -0.04, 0.04, math.radians(3.5), math.radians(-4.0), math.radians(2.5)]])
    T_knock = (se3_exp(xi_k)[0] @ torch.from_numpy(T0)).numpy().astype(np.float32)

    scene_bin = work / "kitti_scene.bin"
    with open(scene_bin, "wb") as f:
        f.write(b"AEG4")
        f.write(struct.pack("<iiffff", rh, rw, K_scaled[0, 0], K_scaled[1, 1], K_scaled[0, 2], K_scaled[1, 2]))
        f.write(np.ascontiguousarray(T0[:3, :4], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(T_knock[:3, :4], dtype=np.float32).tobytes())
        f.write(tgt.tobytes())
        n_pts = int(lidar0.points_xyz.shape[0])
        f.write(struct.pack("<i", n_pts))
        f.write(np.ascontiguousarray(lidar0.points_xyz.numpy(), dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(lidar0.edge_weight.numpy(), dtype=np.float32).tobytes())
        n_g = int(gmap.xyz.shape[0])
        f.write(struct.pack("<i", n_g))
        f.write(np.ascontiguousarray(gmap.xyz.detach().cpu().numpy(), dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(gmap.rgb.detach().cpu().numpy(), dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(gmap.scale.detach().cpu().numpy(), dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(gmap.opacity.detach().cpu().numpy(), dtype=np.float32).tobytes())

    # 3. Run C++ TensorRT 10.9 + CUDA sm_75 benchmark
    run_env = os.environ.copy()
    run_env["LD_LIBRARY_PATH"] = f"{trt_lib_stage}:{build_dir}:{run_env.get('LD_LIBRARY_PATH', '')}"
    run([str(build_dir / "aegis4d_trt_bench"), str(onnx_path), str(scene_bin), str(out_dir)], env=run_env)

    # 4. Convert raw 35k-Gaussian CUDA renders to crisp comparison PNG
    metrics = json.loads((out_dir / "aegis4d_trt_metrics.json").read_text(encoding="utf-8"))
    bef = np.fromfile(out_dir / "render_before.raw", dtype=np.float32).reshape(3, rh, rw).transpose(1, 2, 0)
    aft = np.fromfile(out_dir / "render_after.raw", dtype=np.float32).reshape(3, rh, rw).transpose(1, 2, 0)
    gt = tgt.transpose(1, 2, 0)
    to_u8 = lambda x: (np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)

    pad, sep = 28, 6
    grid = np.full((rh + pad, rw * 3 + sep * 2, 3), 18, dtype=np.uint8)
    grid[pad:, 0:rw] = to_u8(bef)
    grid[pad:, rw + sep : 2 * rw + sep] = to_u8(aft)
    grid[pad:, 2 * rw + 2 * sep :] = to_u8(gt)
    im = Image.fromarray(grid)
    dr = ImageDraw.Draw(im)
    dr.text((8, 6), f"Before Knock ({metrics['psnr_before_db']:.1f} dB | 35k Gaussians)", fill=(255, 110, 110))
    dr.text((rw + sep + 8, 6), f"Aegis-4D CUDA ({metrics['psnr_after_db']:.1f} dB | {metrics['e2e_fps_p50']:.1f} FPS)", fill=(90, 255, 160))
    dr.text((2 * rw + 2 * sep + 8, 6), "Ground Truth Camera (256x512)", fill=(110, 210, 255))
    im.save(out_dir / "kitti_cuda_35k_3dgs.png")
    for raw_p in (out_dir / "render_before.raw", out_dir / "render_after.raw"):
        raw_p.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
