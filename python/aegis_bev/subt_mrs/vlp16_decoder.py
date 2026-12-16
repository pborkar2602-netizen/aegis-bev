"""Pure-NumPy Velodyne VLP-16 (Puck) raw packet decoder for SubT-MRS VelodyneScan messages.

Decodes 1206-byte VLP-16 data packets (12 data blocks x 2 firing sequences x 16 channels)
into (N, 5) float32 arrays [x, y, z, intensity_01, rel_time_sec] in Velodyne FLU/sensor frame.
"""

from __future__ import annotations

import math
import numpy as np

# VLP-16 vertical elevation angles [deg] ordered by laser channel ID 0..15
_VLP16_ELEV_DEG = np.array(
    [-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15],
    dtype=np.float32,
)
_VLP16_ELEV_RAD = np.deg2rad(_VLP16_ELEV_DEG)
_COS_ELEV = np.cos(_VLP16_ELEV_RAD)
_SIN_ELEV = np.sin(_VLP16_ELEV_RAD)

# VLP-16 firing cycle timing: 55.296 us per 16-channel firing sequence, 2.304 us per channel
_FIRING_PERIOD_SEC = 55.296e-6
_CHANNEL_PERIOD_SEC = 2.304e-6


def decode_vlp16_packets(
    packets_bytes: list[bytes | memoryview],
    packet_rel_times_sec: list[float] | None = None,
    min_range_m: float = 0.25,
    max_range_m: float = 80.0,
) -> np.ndarray:
    """Decode a sweep of 1206-byte VLP-16 UDP packets -> (N, 5) [x, y, z, intensity, rel_time_sec]."""
    if not packets_bytes:
        return np.zeros((0, 5), dtype=np.float32)

    all_xyzit = []
    for pkt_idx, raw in enumerate(packets_bytes):
        buf = np.frombuffer(raw, dtype=np.uint8)
        if buf.size < 1200:
            continue
        # 12 blocks of 100 bytes each: [0xFF 0xEE (2B), azimuth (2B), 32 x (dist 2B, refl 1B)]
        blocks = buf[:1200].reshape(12, 100)
        az_raw = blocks[:, 2].astype(np.uint16) | (blocks[:, 3].astype(np.uint16) << 8)
        az_deg = az_raw.astype(np.float32) * 0.01  # (12,)

        # Interpolate azimuth for the second 16-channel firing sequence in each block
        az_diffs = np.diff(az_deg, append=az_deg[-1] + (az_deg[1] - az_deg[0] if len(az_deg) > 1 else 0.0))
        az_diffs = np.where(az_diffs < 0.0, az_diffs + 360.0, az_diffs)
        az_seq0 = az_deg
        az_seq1 = (az_deg + 0.5 * az_diffs) % 360.0
        az_24 = np.stack([az_seq0, az_seq1], axis=1).reshape(24)  # (24,)

        payload = blocks[:, 4:].reshape(24, 16, 3)
        dist_raw = payload[:, :, 0].astype(np.uint16) | (payload[:, :, 1].astype(np.uint16) << 8)
        ranges = dist_raw.astype(np.float32) * 0.002  # 2 mm resolution -> meters
        refl = payload[:, :, 2].astype(np.float32) / 255.0

        # Exact per-channel azimuth & timing within packet
        chan_idx = np.arange(16, dtype=np.float32)[None, :]  # (1, 16)
        seq_idx = np.arange(24, dtype=np.float32)[:, None]   # (24, 1)
        t_offset = seq_idx * _FIRING_PERIOD_SEC + chan_idx * _CHANNEL_PERIOD_SEC
        base_t = float(packet_rel_times_sec[pkt_idx]) if packet_rel_times_sec is not None else 0.0
        pt_times = base_t + t_offset

        az_rad = np.deg2rad(az_24)[:, None] + (chan_idx * 0.0)
        # Velodyne ROS driver standard FLU/right-handed conversion:
        # x = r * cos(elev) * sin(az), y = r * cos(elev) * cos(az), z = r * sin(elev)
        # Note: Velodyne azimuth 0 is +Y (or +X depending on mount; laser_to_imu in extrinsics.yaml
        # maps sensor frame directly to IMU frame!). Standard Velodyne ROS pointcloud uses:
        # X_vel = r * cos(elev) * sin(az), Y_vel = r * cos(elev) * cos(az), Z_vel = r * sin(elev).
        r_cos = ranges * _COS_ELEV[None, :]
        x = r_cos * np.sin(az_rad)
        y = r_cos * np.cos(az_rad)
        z = ranges * _SIN_ELEV[None, :]

        valid = (ranges >= min_range_m) & (ranges <= max_range_m)
        if not np.any(valid):
            continue
        pts = np.stack([x[valid], y[valid], z[valid], refl[valid], pt_times[valid]], axis=-1)
        all_xyzit.append(pts.astype(np.float32))

    if not all_xyzit:
        return np.zeros((0, 5), dtype=np.float32)
    return np.concatenate(all_xyzit, axis=0)
