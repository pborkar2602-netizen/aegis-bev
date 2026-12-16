"""Fail-safe, checkpoint-resumable progress & wall-clock tracker for Kaggle batch runs."""

from __future__ import annotations

import json
from pathlib import Path
import time


class SmartJobTracker:
    """Persists step/epoch completion and ETA telemetry to `progress.json` for zero-loss resume."""

    def __init__(self, state_dir: Path, total_units: int, max_wall_minutes: float = 500.0) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.progress_path = self.state_dir / "progress.json"
        self.total_units = max(1, int(total_units))
        self.max_wall_sec = float(max_wall_minutes) * 60.0
        self.start_wall = time.perf_counter()

        self.completed_units: int = 0
        self.completed_keys: set[str] = set()
        self.extra: dict[str, object] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.progress_path.exists():
            return
        try:
            data = json.loads(self.progress_path.read_text(encoding="utf-8"))
            self.completed_units = int(data.get("completed_units", 0))
            self.completed_keys = set(data.get("completed_keys", []))
            self.extra = dict(data.get("extra", {}))
            print(
                f"[SMART-RESUME] Loaded {self.progress_path}: "
                f"{self.completed_units}/{self.total_units} done ({self.pct_done():.1f}%), "
                f"{self.remaining_units()} remaining.",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Could not parse existing {self.progress_path}: {exc}", flush=True)

    def is_key_done(self, key: str) -> bool:
        return key in self.completed_keys

    def remaining_units(self) -> int:
        return max(0, self.total_units - self.completed_units)

    def pct_done(self) -> float:
        return min(100.0, 100.0 * float(self.completed_units) / float(self.total_units))

    def should_stop_for_wall_limit(self) -> bool:
        elapsed = time.perf_counter() - self.start_wall
        return elapsed >= self.max_wall_sec

    def mark_done(self, completed_units: int | None = None, key: str | None = None, **extra: object) -> None:
        if key is not None:
            self.completed_keys.add(key)
        if completed_units is not None:
            self.completed_units = int(completed_units)
        elif key is not None:
            self.completed_units = len(self.completed_keys)
        else:
            self.completed_units += 1

        self.extra.update(extra)
        elapsed_sec = time.perf_counter() - self.start_wall
        rate = self.completed_units / max(elapsed_sec, 1e-3)
        eta_min = (self.remaining_units() / max(rate, 1e-9)) / 60.0 if self.completed_units > 0 else -1.0

        payload = {
            "completed_units": self.completed_units,
            "total_units": self.total_units,
            "remaining_units": self.remaining_units(),
            "percent_done": round(self.pct_done(), 2),
            "elapsed_minutes": round(elapsed_sec / 60.0, 2),
            "eta_minutes": round(eta_min, 2) if eta_min >= 0 else None,
            "completed_keys": sorted(self.completed_keys),
            "extra": self.extra,
        }
        tmp_path = self.progress_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.progress_path)

        eta_str = f"{eta_min:.1f}m" if eta_min >= 0 else "estimating..."
        print(
            f"[PROGRESS] {self.completed_units}/{self.total_units} ({self.pct_done():.1f}%) | "
            f"remaining={self.remaining_units()} | elapsed={elapsed_sec / 60.0:.1f}m | ETA={eta_str}",
            flush=True,
        )
