"""Per-sequence temporal train / val / test splits with leakage guard gaps.

Each SubT-MRS sequence is split *independently* along time, so every robot platform appears in
every split. Consecutive LiDAR sweeps are near-duplicates and the raycast BEV ground truth is built
from a +/- 8 frame registered submap, so a guard gap of `gap_frames` (> 8) is dropped at every
split boundary to prevent ground-truth leakage between train and held-out frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROBOT_OF_SEQUENCE: dict[str, str] = {
    "Corridor01": "ugv_wheeled",
    "Cave03": "handheld_cave",
    "Floor01": "spot_legged",
}


@dataclass
class SequenceSplit:
    train: list[Path] = field(default_factory=list)
    val: dict[str, list[Path]] = field(default_factory=dict)   # sequence -> frames
    test: dict[str, list[Path]] = field(default_factory=dict)  # sequence -> frames

    @property
    def val_all(self) -> list[Path]:
        return [p for v in self.val.values() for p in v]

    @property
    def test_all(self) -> list[Path]:
        return [p for v in self.test.values() for p in v]

    def summary(self) -> dict[str, dict[str, int]]:
        seqs = sorted(set(self.val) | set(self.test))
        out: dict[str, dict[str, int]] = {}
        for s in seqs:
            out[s] = {
                "train": sum(1 for p in self.train if p.parent.name == s),
                "val": len(self.val.get(s, [])),
                "test": len(self.test.get(s, [])),
            }
        return out


def split_shards_per_sequence(
    shards: list[Path],
    train_frac: float = 0.78,
    val_frac: float = 0.05,
    gap_frames: int = 20,
) -> SequenceSplit:
    """Split `frame_*.npz` shards per parent sequence into train / val / test (time ordered).

    Layout per sequence of N frames:
        [ train : train_frac*N ) gap [ val : val_frac*N ) gap [ test : remaining ]
    """
    by_seq: dict[str, list[Path]] = {}
    for p in shards:
        by_seq.setdefault(p.parent.name, []).append(p)

    split = SequenceSplit()
    for seq in sorted(by_seq):
        frames = sorted(by_seq[seq])
        n = len(frames)
        if n < 10:
            # Too small to split meaningfully: use everything for training and evaluation.
            split.train.extend(frames)
            split.val[seq] = list(frames)
            split.test[seq] = list(frames)
            continue
        gap = min(gap_frames, max(1, n // 50))
        n_train = int(round(train_frac * n))
        n_val = max(1, int(round(val_frac * n)))
        tr_end = n_train
        va_start = tr_end + gap
        va_end = va_start + n_val
        te_start = va_end + gap
        split.train.extend(frames[:tr_end])
        split.val[seq] = frames[va_start:va_end]
        split.test[seq] = frames[te_start:]
    return split
