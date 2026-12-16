"""PyTorch Dataset for preprocessed SubT-MRS `.npz` BEV shards."""

from __future__ import annotations

import io
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .bev_gt import repair_traversability_targets
from .corruptions import PhysicalCorruptionCurriculum


class SubtMrsShardDataset(Dataset):
    """Loads compressed SubT-MRS `.npz` shards and applies optional physical corruptions."""

    def __init__(
        self,
        shard_paths: list[Path],
        max_points: int = 16384,
        image_hw: tuple[int, int] = (240, 320),
        curriculum: PhysicalCorruptionCurriculum | None = None,
        severity: float = 0.0,
        deterministic_seed: int | None = None,
        repair_trav: bool = True,
    ) -> None:
        self.shard_paths = sorted(shard_paths)
        self.max_points = int(max_points)
        self.image_hw = image_hw
        self.curriculum = curriculum
        self.severity = float(severity)
        self.deterministic_seed = deterministic_seed
        self.repair_trav = bool(repair_trav)

    def __len__(self) -> int:
        return len(self.shard_paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        data = np.load(self.shard_paths[idx])

        img = Image.open(io.BytesIO(data["rgb_jpeg"].tobytes())).convert("RGB")
        H_out, W_out = self.image_hw
        orig_w, orig_h = img.size
        if (orig_h, orig_w) != (H_out, W_out):
            img = img.resize((W_out, H_out), Image.BILINEAR)
        rgb = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)

        K_cam = data["K_cam"].astype(np.float32).copy()
        K_cam[0, 0] *= float(W_out) / float(orig_w)
        K_cam[0, 2] *= float(W_out) / float(orig_w)
        K_cam[1, 1] *= float(H_out) / float(orig_h)
        K_cam[1, 2] *= float(H_out) / float(orig_h)

        pts_raw = torch.from_numpy(data["points_xyzi"].astype(np.float32))
        T_cl_gt = torch.from_numpy(data["T_cam_from_lidar"].astype(np.float32))

        if self.curriculum is not None and self.severity > 0.0:
            gen = None
            if self.deterministic_seed is not None:
                gen = torch.Generator().manual_seed(self.deterministic_seed + idx)
            sample = self.curriculum(rgb, pts_raw, T_cl_gt, severity=self.severity, generator=gen)
            rgb = sample.rgb
            pts_raw = sample.points
            T_cl_in = sample.T_cam_from_lidar_pert
            xi_target = sample.xi_target
        else:
            T_cl_in = T_cl_gt
            xi_target = torch.zeros(6, dtype=torch.float32)

        # Pad or deterministically subsample to fixed `max_points`
        n_pts = pts_raw.shape[0]
        pts_padded = torch.zeros((self.max_points, 4), dtype=torch.float32)
        valid_mask = torch.zeros((self.max_points,), dtype=torch.bool)
        if n_pts > self.max_points:
            stride_idx = torch.linspace(0, n_pts - 1, self.max_points).long()
            pts_padded[:] = pts_raw[stride_idx]
            valid_mask[:] = True
        elif n_pts > 0:
            pts_padded[:n_pts] = pts_raw
            valid_mask[:n_pts] = True

        elev = torch.from_numpy(data["elevation"].astype(np.float32))
        elev_mask = torch.from_numpy(data["elevation_mask"].astype(bool))
        trav = torch.from_numpy(data["traversability"].astype(np.int64))
        if self.repair_trav:
            trav = repair_traversability_targets(trav, elev, elev_mask)

        return {
            "rgb": rgb,
            "points_xyzi": pts_padded,
            "point_valid_mask": valid_mask,
            "T_cam_from_lidar": T_cl_in,
            "K_cam": torch.from_numpy(K_cam),
            "occupancy": torch.from_numpy(data["occupancy"].astype(np.float32)),
            "observed_mask": torch.from_numpy(data["observed_mask"].astype(bool)),
            "traversability": trav,
            "elevation": elev,
            "elevation_mask": elev_mask,
            "xi_target": xi_target,
        }
