"""Phase 1 (0-GPU): Real DARPA SubT-MRS Ingestion, VLP-16 Deskewing & Raycast BEV Shard Builder.

Downloads real degraded SubT-MRS sequences (`Corridor01` UGV + `Floor01` Spot legged robot)
directly over Kaggle's cloud network (`enable_gpu: false`, `enable_internet: true`),
rectifies MEI omnidirectional images to pinhole `K_rect`, decodes raw VLP-16 `VelodyneScan`
packets with exact per-point microsecond timing, deskews via 200 Hz IMU, registers +/- 10-frame
GT submaps via TUM trajectory SLERP, and writes resumable `.npz` BEV shards.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
import torch
import yaml


def _ensure_deps() -> None:
    src_hits = list(Path("/kaggle/input").rglob("pyproject.toml"))
    if src_hits:
        py_root = str(src_hits[0].parent / "python")
        if py_root not in sys.path:
            sys.path.insert(0, py_root)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown", "rosbags", "pyyaml"])


SEQUENCES = {
    "Corridor01": {
        "bag_zip_id": "1aIIqPiE10nX3IhidpxKhc4Psq-AMER1X",
        "extrinsics_id": "13WmYOrqbT6VNkIGL13cRuLiENeanI6oY",
        "intrinsics_id": "1guy4Sa1jdfOdxmqBIGFiXX-X2qvXQLGa",
        "gt_traj_id": "1QbQamSktPAzJkf0GduAPTqQlxuxM0DBK",
    },
    "Floor01": {
        "bag_zip_id": "13QQ8a-dEy56aHg8D0RNW0bfywWz6LKn9",
        "extrinsics_id": "1FAtf5IkUzNNrwxyqVAV6Vre5Pmvbp8Mj",
        "intrinsics_id": "1uH4wFmLeQNrIGlsUsO--PQuyEIOSOGvR",
        "gt_traj_id": "1T-p9TgDwD_9us7U94cT0guwPNTvx3KkI",
    },
}


def _download_gdrive_file(fid: str, dst: Path, gdown_mod, seq_name: str) -> None:
    """Stream directly from drive.usercontent.google.com first, falling back to gdown."""
    last_exc: Exception | None = None
    direct_url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    for attempt in range(1, 4):
        try:
            if attempt == 1:
                req = urllib.request.Request(direct_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    ctype = str(resp.headers.get("Content-Type", ""))
                    if "text/html" in ctype.lower():
                        raise RuntimeError(f"Direct stream returned {ctype} (HTML quota/interstitial)")
                    with open(dst, "wb") as fout:
                        while True:
                            chunk = resp.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            fout.write(chunk)
            else:
                out_f = gdown_mod.download(id=fid, output=str(dst), quiet=False)
                if out_f is None:
                    raise RuntimeError(f"gdown returned None for {dst.name}")
            if dst.exists() and dst.stat().st_size > 0:
                return
            raise RuntimeError(f"Downloaded file {dst.name} is empty")
        except Exception as exc:
            last_exc = exc
            print(f"[{seq_name}] Download attempt {attempt}/3 failed for {dst.name}: {exc}", flush=True)
            if dst.exists():
                dst.unlink()
            if attempt < 3:
                time.sleep(15 * attempt)
    assert last_exc is not None
    raise last_exc


def load_yaml_docs(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    # Strip OpenCV %YAML 1.2 / --- header if needed
    docs = list(yaml.safe_load_all(text))
    merged = {}
    for d in docs:
        if isinstance(d, dict):
            merged.update(d)
    return merged


def parse_extrinsics(ext_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (T_imu_from_lidar, T_cam_from_lidar) as (4, 4) float32 matrices."""
    doc = load_yaml_docs(ext_path)
    T_il = np.array(doc["laser_to_imu"]["data"], dtype=np.float64).reshape(4, 4)
    T_ic = np.array(doc["rgb_camera_to_imu"]["data"], dtype=np.float64).reshape(4, 4)
    T_ci = np.linalg.inv(T_ic)
    T_cl = T_ci @ T_il
    return T_il.astype(np.float32), T_cl.astype(np.float32)


def load_tum_trajectory(gt_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load TUM trajectory (t, x, y, z, qx, qy, qz, qw) -> (times, xyz, Rotation)."""
    rows = np.loadtxt(gt_path, dtype=np.float64)
    # Sort and deduplicate strictly increasing timestamps for Slerp
    _, unique_idx = np.unique(rows[:, 0], return_index=True)
    rows = rows[np.sort(unique_idx)]
    times = rows[:, 0]
    xyz = rows[:, 1:4]
    rots = Rotation.from_quat(rows[:, 4:8])  # scipy uses [x, y, z, w]
    return times, xyz, rots


def interpolate_gt_pose(t_query: float, gt_times: np.ndarray, gt_xyz: np.ndarray, slerp: Slerp) -> np.ndarray:
    t_c = float(np.clip(t_query, gt_times[0], gt_times[-1]))
    pos = np.array([np.interp(t_c, gt_times, gt_xyz[:, d]) for d in range(3)], dtype=np.float64)
    rot_mat = slerp([t_c]).as_matrix()[0]
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = rot_mat.astype(np.float32)
    T[:3, 3] = pos.astype(np.float32)
    return T


def process_sequence(
    seq_name: str,
    ids: dict[str, str],
    raw_root: Path,
    out_root: Path,
    max_frames: int = 2000,
    stride: int = 1,
    window_half_frames: int = 8,
) -> dict[str, int]:
    import gdown
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore, get_types_from_msg

    from aegis_bev.math_se3 import deskew_lidar_sweep_cpu
    from aegis_bev.subt_mrs import (
        BevConfig,
        accumulate_pose_registered_submap,
        build_mei_to_pinhole_remap_grid,
        build_raycast_bev_targets,
        decode_vlp16_packets,
        rectify_image_with_grid,
    )
    from aegis_bev.utils import SmartJobTracker

    seq_raw = raw_root / seq_name
    seq_out = out_root / seq_name
    seq_raw.mkdir(parents=True, exist_ok=True)
    seq_out.mkdir(parents=True, exist_ok=True)

    ext_path = seq_raw / "extrinsics.yaml"
    intr_path = seq_raw / "intrinsics.yaml"
    gt_path = seq_raw / "gt_traj.txt"
    zip_path = seq_raw / f"{seq_name}.zip"

    for p, fid in [
        (ext_path, ids["extrinsics_id"]),
        (intr_path, ids["intrinsics_id"]),
        (gt_path, ids["gt_traj_id"]),
        (zip_path, ids["bag_zip_id"]),
    ]:
        if not p.exists():
            print(f"[{seq_name}] Downloading {p.name} ...", flush=True)
            _download_gdrive_file(fid, p, gdown, seq_name)

    extract_dir = seq_raw / "extracted"
    bags = list(extract_dir.rglob("*.bag")) if extract_dir.exists() else []
    if not bags:
        print(f"[{seq_name}] Extracting {zip_path.name} ...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        bags = list(extract_dir.rglob("*.bag"))
    if not bags:
        raise FileNotFoundError(f"No .bag found inside {zip_path}")
    # Large SubT-MRS recordings (e.g. Spot Floor01) are split into time-ordered chunks
    # (`*_0.bag`, `*_1.bag`, ...). AnyReader merges them chronologically.
    bag_paths = sorted(bags)
    print(f"[{seq_name}] Bag chunks: {[(b.name, b.stat().st_size) for b in bag_paths]}", flush=True)
    # Remove zip immediately after extraction to stay well under Kaggle /kaggle/working disk cap
    if zip_path.exists():
        zip_path.unlink()

    T_il, T_cl = parse_extrinsics(ext_path)
    intr_doc = load_yaml_docs(intr_path)["rgb_camera"]
    H_img = int(intr_doc["image_height"])
    W_img = int(intr_doc["image_width"])
    dist = intr_doc["distortion_parameters"]
    proj = intr_doc["projection_parameters"]
    remap_grid, K_rect = build_mei_to_pinhole_remap_grid(
        image_hw=(H_img, W_img),
        xi=float(intr_doc["mirror_parameters"]["xi"]),
        k1=float(dist["k1"]),
        k2=float(dist["k2"]),
        p1=float(dist["p1"]),
        p2=float(dist["p2"]),
        gamma1=float(proj["gamma1"]),
        gamma2=float(proj["gamma2"]),
        u0=float(proj["u0"]),
        v0=float(proj["v0"]),
        pinhole_fx=320.0,
        pinhole_fy=320.0,
    )

    gt_times, gt_xyz, gt_rots = load_tum_trajectory(gt_path)
    slerp = Slerp(gt_times, gt_rots)

    # Register velodyne_msgs/VelodyneScan & VelodynePacket for rosbags
    typestore = get_typestore(Stores.ROS1_NOETIC)
    velodyne_pkt_def = "time stamp\nuint8[1206] data\n"
    velodyne_scan_def = "std_msgs/Header header\nvelodyne_msgs/VelodynePacket[] packets\n"
    typestore.register(get_types_from_msg(velodyne_pkt_def, "velodyne_msgs/msg/VelodynePacket"))
    typestore.register(get_types_from_msg(velodyne_scan_def, "velodyne_msgs/msg/VelodyneScan"))

    imu_t_list, imu_w_list, imu_a_list = [], [], []
    cam_t_list, cam_raw_list = [], []
    sweep_t_list, sweep_pts_list = [], []

    print(f"[{seq_name}] Reading {len(bag_paths)} rosbag chunk(s) ...", flush=True)
    # Stop reading once `max_frames * stride` sweeps are decoded (+0.5 s tail for camera/IMU pairing)
    # so RAM stays bounded on multi-GB bags.
    sweeps_needed = max_frames * stride
    t_stop_ns: int | None = None
    with AnyReader(bag_paths, default_typestore=typestore) as reader:
        topics_info = sorted({(c.topic, c.msgtype) for c in reader.connections})
        print(f"[{seq_name}] Topics: {topics_info}", flush=True)
        # Robot-namespaced topics (e.g. Spot: `/cmu_sp1/velodyne_packets`) must match too.
        has_vlp_packets = any(c.topic.endswith("/velodyne_packets") for c in reader.connections)
        for conn, ts_ns, rawdata in reader.messages():
            if t_stop_ns is not None and ts_ns > t_stop_ns:
                break
            if t_stop_ns is None and len(sweep_t_list) >= sweeps_needed:
                t_stop_ns = int(ts_ns) + 500_000_000
            msg = reader.deserialize(rawdata, conn.msgtype)
            if conn.topic == "/imu/data" or ("imu" in conn.topic and "Imu" in conn.msgtype):
                t_s = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)
                imu_t_list.append(t_s)
                imu_w_list.append([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
                imu_a_list.append([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
            elif conn.topic == "/camera_1/image_raw" or (("camera_1" in conn.topic or "image_raw" in conn.topic) and "Image" in conn.msgtype and "compressed" not in conn.topic):
                t_s = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)
                cam_t_list.append(t_s)
                cam_raw_list.append((int(msg.height), int(msg.width), str(msg.encoding), bytes(msg.data)))
            elif conn.topic.endswith("/velodyne_packets"):
                t_s = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)
                pkts = [bytes(p.data) for p in msg.packets]
                pkt_rel_t = [
                    (float(p.stamp.sec) + 1e-9 * float(p.stamp.nanosec)) - t_s for p in msg.packets
                ]
                pts5 = decode_vlp16_packets(pkts, packet_rel_times_sec=pkt_rel_t)
                if pts5.shape[0] > 0:
                    sweep_t_list.append(t_s)
                    sweep_pts_list.append(pts5)
            elif (not has_vlp_packets) and ("PointCloud2" in conn.msgtype):
                t_s = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)
                step = int(msg.point_step)
                n_pts = int(msg.width) * int(msg.height)
                if step >= 16 and n_pts > 0 and len(msg.data) >= n_pts * step:
                    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)[: n_pts * step].reshape(n_pts, step)
                    offsets = {f.name: int(f.offset) for f in msg.fields}
                    if "x" in offsets and "y" in offsets and "z" in offsets:
                        x = buf[:, offsets["x"] : offsets["x"] + 4].view(np.float32).reshape(-1)
                        y = buf[:, offsets["y"] : offsets["y"] + 4].view(np.float32).reshape(-1)
                        z = buf[:, offsets["z"] : offsets["z"] + 4].view(np.float32).reshape(-1)
                        if "intensity" in offsets:
                            inten = buf[:, offsets["intensity"] : offsets["intensity"] + 4].view(np.float32).reshape(-1)
                        else:
                            inten = np.ones_like(x)
                        if "time" in offsets:
                            rel_t = buf[:, offsets["time"] : offsets["time"] + 4].view(np.float32).reshape(-1)
                        elif "t" in offsets:
                            rel_t = buf[:, offsets["t"] : offsets["t"] + 4].view(np.uint32).reshape(-1).astype(np.float32) * 1e-9
                        else:
                            rel_t = np.zeros_like(x)
                        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
                        if valid.any():
                            pts5 = np.stack([x[valid], y[valid], z[valid], np.clip(inten[valid], 0.0, 1.0), rel_t[valid]], axis=-1).astype(np.float32)
                            sweep_t_list.append(t_s)
                            sweep_pts_list.append(pts5)

    imu_times = np.asarray(imu_t_list, dtype=np.float64)
    imu_omega = np.asarray(imu_w_list, dtype=np.float32)
    imu_accel = np.asarray(imu_a_list, dtype=np.float32)
    cam_times = np.asarray(cam_t_list, dtype=np.float64)
    print(
        f"[{seq_name}] Decoded: imu={imu_times.size}, cam={cam_times.size}, sweeps={len(sweep_t_list)}",
        flush=True,
    )
    if len(sweep_t_list) == 0 or cam_times.size == 0:
        raise RuntimeError(f"[{seq_name}] No usable LiDAR sweeps or camera frames decoded")
    sw0, sw1 = sweep_t_list[0], sweep_t_list[-1]
    overlap = max(0.0, min(sw1, gt_times[-1]) - max(sw0, gt_times[0]))
    print(
        f"[{seq_name}] Sweep span [{sw0:.2f}, {sw1:.2f}] vs GT span [{gt_times[0]:.2f}, {gt_times[-1]:.2f}] "
        f"-> overlap {overlap:.1f}s",
        flush=True,
    )
    if overlap < 0.5 * (sw1 - sw0):
        raise RuntimeError(f"[{seq_name}] GT trajectory does not cover the decoded sweeps (overlap={overlap:.1f}s)")

    # Deskew all sweeps up front
    T_il_t = torch.from_numpy(T_il).float()
    deskewed_scans: list[torch.Tensor] = []
    paired_poses: list[torch.Tensor] = []

    selected_indices = list(range(0, len(sweep_t_list), stride))[:max_frames]
    print(f"[{seq_name}] Deskewing {len(selected_indices)} sweeps (stride={stride}) ...", flush=True)

    for idx in selected_indices:
        t_end = sweep_t_list[idx]
        pts5 = sweep_pts_list[idx]
        pt_abs_t = t_end + pts5[:, 4].astype(np.float64)
        t_min, t_max = float(pt_abs_t.min()), float(pt_abs_t.max())
        imu_mask = (imu_times >= t_min - 0.015) & (imu_times <= t_max + 0.015)

        pts_xyz = torch.from_numpy(pts5[:, :3])
        if imu_mask.sum() >= 2:
            pts_clean = deskew_lidar_sweep_cpu(
                points_xyz=pts_xyz,
                point_times=torch.from_numpy(pt_abs_t),
                imu_times=torch.from_numpy(imu_times[imu_mask]),
                imu_omega=torch.from_numpy(imu_omega[imu_mask]),
                imu_accel=torch.from_numpy(imu_accel[imu_mask]),
                T_imu_from_lidar=T_il_t,
            )
        else:
            pts_clean = pts_xyz
        deskewed_scans.append(torch.cat([pts_clean, torch.from_numpy(pts5[:, 3:4])], dim=-1))
        paired_poses.append(torch.from_numpy(interpolate_gt_pose(t_end, gt_times, gt_xyz, slerp)))

    cfg = BevConfig()
    tracker = SmartJobTracker(seq_out, total_units=len(selected_indices), max_wall_minutes=500.0)
    saved = 0

    for j, orig_idx in enumerate(selected_indices):
        shard_path = seq_out / f"frame_{j:06d}.npz"
        if shard_path.exists():
            saved += 1
            continue
        if tracker.should_stop_for_wall_limit():
            print("[SMART-STOP] Wall limit reached; partial shards safely preserved.", flush=True)
            break

        lo = max(0, j - window_half_frames)
        hi = min(len(selected_indices), j + window_half_frames + 1)
        submap = accumulate_pose_registered_submap(
            deskewed_scans[lo:hi], paired_poses[lo:hi], ref_idx=(j - lo)
        )
        targets = build_raycast_bev_targets(submap, cfg=cfg)

        t_end = sweep_t_list[orig_idx]
        cam_idx = int(np.argmin(np.abs(cam_times - t_end)))
        ch, cw, enc, raw_img = cam_raw_list[cam_idx]
        arr = np.frombuffer(raw_img, dtype=np.uint8).reshape(ch, cw, -1)
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif "bgr" in enc.lower():
            arr = arr[:, :, ::-1].copy()

        rect_rgb = rectify_image_with_grid(arr, remap_grid)
        buf = io.BytesIO()
        Image.fromarray(rect_rgb).save(buf, format="JPEG", quality=92)
        rgb_jpeg = np.frombuffer(buf.getvalue(), dtype=np.uint8)

        np.savez_compressed(
            shard_path,
            rgb_jpeg=rgb_jpeg,
            points_xyzi=deskewed_scans[j].numpy().astype(np.float32),
            T_cam_from_lidar=T_cl,
            K_cam=K_rect,
            occupancy=targets["occupancy"].numpy().astype(np.uint8),
            observed_mask=targets["observed_mask"].numpy().astype(np.uint8),
            traversability=targets["traversability"].numpy().astype(np.uint8),
            elevation=targets["elevation"].numpy().astype(np.float16),
            elevation_mask=targets["elevation_mask"].numpy().astype(np.uint8),
        )
        saved += 1
        if (j + 1) % 25 == 0 or (j + 1) == len(selected_indices):
            tracker.mark_done(completed_units=j + 1, key=shard_path.name)

    # Free /tmp before the next multi-GB sequence
    shutil.rmtree(seq_raw, ignore_errors=True)
    return {"sequence": seq_name, "frames_saved": saved}


def main() -> None:
    _ensure_deps()
    parser = argparse.ArgumentParser(description="Prepare real SubT-MRS BEV shards on Kaggle CPU.")
    parser.add_argument("--raw-root", type=Path, default=Path("/tmp/raw_subt_mrs"))
    parser.add_argument("--out-root", type=Path, default=Path("/kaggle/working/subt_mrs_bev_shards"))
    parser.add_argument("--max-frames", type=int, default=2000)
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for seq_name, ids in SEQUENCES.items():
        try:
            summaries.append(process_sequence(seq_name, ids, args.raw_root, args.out_root, max_frames=args.max_frames))
        except Exception as exc:  # keep shards from other sequences
            import traceback

            traceback.print_exc()
            summaries.append({"sequence": seq_name, "frames_saved": 0, "error": repr(exc)})
        gc.collect()

    (args.out_root / "prep_manifest.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2), flush=True)

    (args.out_root / "prep_manifest.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
