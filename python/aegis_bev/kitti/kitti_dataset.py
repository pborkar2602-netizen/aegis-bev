"""KITTI Odometry (`image_2` + `velodyne` + `calib.txt`) dataset for SE(3) calibration."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from ..subt_mrs.corruptions import PhysicalCorruptionCurriculum


def parse_kitti_calib(calib_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse KITTI Odometry `calib.txt` -> `(K_cam2 (3,3), T_cam2_from_velo (4,4))`."""
    entries: dict[str, np.ndarray] = {}
    for line in calib_path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        entries[k.strip()] = np.fromstring(v.strip(), sep=" ", dtype=np.float64)

    if "P2" not in entries or "Tr" not in entries:
        raise ValueError(f"Missing P2 or Tr in {calib_path}")

    P2 = entries["P2"].reshape(3, 4)
    K_cam2 = P2[:, :3].copy()
    t_c2_c0 = np.linalg.solve(K_cam2, P2[:, 3])
    T_c2_c0 = np.eye(4, dtype=np.float64)
    T_c2_c0[:3, 3] = t_c2_c0

    T_c0_velo = np.eye(4, dtype=np.float64)
    T_c0_velo[:3, :4] = entries["Tr"].reshape(3, 4)
    T_c2_velo = T_c2_c0 @ T_c0_velo
    return K_cam2.astype(np.float32), T_c2_velo.astype(np.float32)


def discover_kitti_sequences(root: Path | None = None) -> dict[str, tuple[Path, Path, Path]]:
    """Locate KITTI sequences -> `seq_name -> (calib_txt, image_2_dir, velodyne_dir)` across mounts."""
    search_root = root if (root is not None and root.exists()) else Path("/kaggle/input")
    calibs: dict[str, tuple[Path, Path]] = {}
    velos: dict[str, Path] = {}
    for calib in sorted(search_root.rglob("calib.txt")):
        seq_dir = calib.parent
        if (seq_dir / "image_2").is_dir():
            calibs[seq_dir.name] = (calib, seq_dir / "image_2")
    for vdir in sorted(search_root.rglob("velodyne")):
        if vdir.is_dir():
            velos[vdir.parent.name] = vdir
    seqs: dict[str, tuple[Path, Path, Path]] = {}
    for seq_name, (calib_p, img_dir) in sorted(calibs.items()):
        if seq_name in velos:
            seqs[seq_name] = (calib_p, img_dir, velos[seq_name])
    return seqs


class KittiOdometryPairDataset(Dataset):
    """Loads KITTI Odometry RGB + Velodyne frames and injects controlled SE(3) knocks."""

    def __init__(
        self,
        seq_specs: list[tuple[Path, Path, Path]],
        max_points: int = 16384,
        image_hw: tuple[int, int] = (256, 512),
        max_rot_deg: float = 20.0,
        max_trans_m: float = 1.50,
        stride: int = 1,
        deterministic_seed: int | None = None,
    ) -> None:
        self.max_points = int(max_points)
        self.image_hw = image_hw
        self.max_rot_deg = float(max_rot_deg)
        self.max_trans_m = float(max_trans_m)
        self.deterministic_seed = deterministic_seed
        self.samples: list[tuple[Path, Path, np.ndarray, np.ndarray]] = []

        for calib_p, img_dir, velo_dir in seq_specs:
            K_cam, T_cl = parse_kitti_calib(calib_p)
            imgs = sorted(img_dir.glob("*.png"))
            for i, img_p in enumerate(imgs):
                if i % max(1, stride) != 0:
                    continue
                bin_p = velo_dir / f"{img_p.stem}.bin"
                if bin_p.exists():
                    self.samples.append((img_p, bin_p, K_cam, T_cl))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        img_p, bin_p, K_base, T_cl_np = self.samples[idx]
        img = Image.open(img_p).convert("RGB")
        orig_w, orig_h = img.size
        H_out, W_out = self.image_hw
        if (orig_h, orig_w) != (H_out, W_out):
            img = img.resize((W_out, H_out), Image.BILINEAR)
        rgb = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)

        K_cam = K_base.copy()
        K_cam[0, 0] *= float(W_out) / float(orig_w)
        K_cam[0, 2] *= float(W_out) / float(orig_w)
        K_cam[1, 1] *= float(H_out) / float(orig_h)
        K_cam[1, 2] *= float(H_out) / float(orig_h)

        pts_raw = np.fromfile(bin_p, dtype=np.float32).reshape(-1, 4)
        pts_t = torch.from_numpy(pts_raw)
        n_pts = pts_t.shape[0]
        pts_padded = torch.zeros((self.max_points, 4), dtype=torch.float32)
        valid_mask = torch.zeros((self.max_points,), dtype=torch.bool)
        if n_pts > self.max_points:
            stride_idx = torch.linspace(0, n_pts - 1, self.max_points).long()
            pts_padded[:] = pts_t[stride_idx]
            valid_mask[:] = True
        elif n_pts > 0:
            pts_padded[:n_pts] = pts_t
            valid_mask[:] = True

        gen = None
        if self.deterministic_seed is not None:
            gen = torch.Generator().manual_seed(self.deterministic_seed + idx)
        T_gt = torch.from_numpy(T_cl_np)
        T_pert, xi_target = PhysicalCorruptionCurriculum.inject_extrinsic_knock(
            T_gt, max_rot_deg=self.max_rot_deg, max_trans_m=self.max_trans_m, generator=gen
        )

        return {
            "rgb": rgb,
            "points_xyzi": pts_padded,
            "point_valid_mask": valid_mask,
            "T_cam_from_lidar": T_pert,
            "T_cam_from_lidar_gt": T_gt,
            "K_cam": torch.from_numpy(K_cam),
            "xi_target": xi_target,
        }
