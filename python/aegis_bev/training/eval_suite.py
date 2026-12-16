"""Degradation-regime evaluation suite (clean / smoke / sensor dropout / mount knock / full chaos).

Every regime is deterministic (fixed per-frame RNG seed), so the precision-gated model and the
naive-concat ablation are scored on *identical* corrupted inputs.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..losses.eval_metrics import BevMetricAccumulator
from ..subt_mrs.corruptions import CorruptionConfig, PhysicalCorruptionCurriculum
from ..subt_mrs.dataset import SubtMrsShardDataset

_OFF = dict(
    p_smoke_plume=0.0,
    p_camera_blackout=0.0,
    p_low_light_noise=0.0,
    p_lidar_dropout=0.0,
    p_dust_clutter=0.0,
    p_extrinsic_knock=0.0,
)

EVAL_REGIMES: dict[str, CorruptionConfig | None] = {
    "clean": None,
    "smoke_lowlight": CorruptionConfig(**{**_OFF, "p_smoke_plume": 1.0, "p_low_light_noise": 0.5}),
    "sensor_dropout": CorruptionConfig(
        **{**_OFF, "p_camera_blackout": 1.0, "p_lidar_dropout": 1.0, "p_dust_clutter": 1.0}
    ),
    "mount_knock": CorruptionConfig(**{**_OFF, "p_extrinsic_knock": 1.0}),
    "full_chaos": CorruptionConfig(),
}


def regime_curriculum(regime: str) -> PhysicalCorruptionCurriculum | None:
    cfg = EVAL_REGIMES[regime]
    return None if cfg is None else PhysicalCorruptionCurriculum(cfg)


def _subsample(shards: list[Path], max_frames: int | None) -> list[Path]:
    if max_frames is None or len(shards) <= max_frames:
        return list(shards)
    # Uniform temporal subsample keeps coverage of the whole held-out segment.
    step = len(shards) / float(max_frames)
    return [shards[int(i * step)] for i in range(max_frames)]


@torch.no_grad()
def _accumulate_regime(
    model: torch.nn.Module,
    shards: list[Path],
    device: torch.device,
    regime: str,
    image_hw: tuple[int, int] = (480, 640),
    batch_size: int = 4,
    num_workers: int = 2,
    seed: int = 1234,
) -> BevMetricAccumulator:
    curriculum = regime_curriculum(regime)
    ds = SubtMrsShardDataset(
        shards,
        max_points=16384,
        image_hw=image_hw,
        curriculum=curriculum,
        severity=1.0 if curriculum is not None else 0.0,
        deterministic_seed=seed,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    was_training = model.training
    model.eval()
    acc = BevMetricAccumulator()
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        preds = model(
            batch["rgb"],
            batch["points_xyzi"],
            batch["point_valid_mask"],
            batch["T_cam_from_lidar"],
            batch["K_cam"],
        )
        acc.update(preds, batch)
    if was_training:
        model.train()
    return acc


def evaluate_regime(
    model: torch.nn.Module,
    shards: list[Path],
    device: torch.device,
    regime: str,
    max_frames: int | None = None,
    **kwargs,
) -> dict[str, float]:
    """Score `model` on `shards` under one degradation regime (pure FP32, eval mode)."""
    return _accumulate_regime(model, _subsample(shards, max_frames), device, regime, **kwargs).compute()


def evaluate_suite(
    model: torch.nn.Module,
    shards_by_sequence: dict[str, list[Path]],
    device: torch.device,
    regimes: tuple[str, ...] = tuple(EVAL_REGIMES),
    max_frames_per_sequence: int | None = None,
    **kwargs,
) -> dict[str, dict[str, dict[str, float]]]:
    """Return `{regime: {sequence..., "all": metrics}}`.

    "all" pools the confusion counts of every held-out frame across robots.
    """
    results: dict[str, dict[str, dict[str, float]]] = {}
    for regime in regimes:
        per: dict[str, dict[str, float]] = {}
        pooled = BevMetricAccumulator()
        for seq, shards in sorted(shards_by_sequence.items()):
            if not shards:
                continue
            acc = _accumulate_regime(
                model, _subsample(shards, max_frames_per_sequence), device, regime, **kwargs
            )
            per[seq] = acc.compute()
            pooled.merge(acc)
        per["all"] = pooled.compute()
        results[regime] = per
    return results
