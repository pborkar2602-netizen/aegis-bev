"""Unit & smoke tests for Phase 4 BEV A* planner and KITTI Odometry benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from aegis_bev.kitti import parse_kitti_calib
from aegis_bev.planning import evaluate_bev_astar_safety, plan_bev_astar


def test_bev_astar_avoids_predicted_obstacle_and_detects_collision() -> None:
    occ_gt = np.zeros((256, 256), dtype=np.float32)
    occ_gt[145:151, 124:133] = 1.0  # Obstacle directly ahead of ego (128, 128)
    obs = np.ones((256, 256), dtype=np.float32)
    trav_gt = np.zeros((256, 256), dtype=np.int64)
    trav_gt[145:151, 124:133] = 2

    # Calibrated prediction sees the obstacle -> plans cleanly around it
    res_clean = plan_bev_astar(occ_gt, trav_gt, occ_gt, obs)
    assert res_clean.found
    assert not res_clean.collided_gt

    # Blind / miscalibrated prediction misses the obstacle -> collides with GT
    res_blind = plan_bev_astar(np.zeros_like(occ_gt), np.zeros_like(trav_gt), occ_gt, obs)
    assert res_blind.found
    assert res_blind.collided_gt

    agg = evaluate_bev_astar_safety([res_clean, res_blind])
    assert agg["collision_rate_on_found"] == 0.5


def test_parse_kitti_calib_and_phase4_smoke(tmp_path: Path) -> None:
    calib = tmp_path / "calib.txt"
    calib.write_text(
        "P2: 718.856 0 607.1928 45.38225 0 718.856 185.2157 -0.1130887 0 0 1 0.003779761\n"
        "Tr: 0 -1 0 0 0 0 -1 0 1 0 0 0\n",
        encoding="utf-8",
    )
    K, T = parse_kitti_calib(calib)
    assert K.shape == (3, 3) and T.shape == (4, 4)
    assert abs(float(K[0, 0]) - 718.856) < 1e-3

    script = Path(__file__).resolve().parent.parent / "kaggle_jobs" / "08_phase4_kitti_and_planner" / "phase4_kitti_and_planner.py"
    out_dir = tmp_path / "p4_out"
    proc = subprocess.run([sys.executable, str(script), "--smoke-test", "--out-dir", str(out_dir)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    done = json.loads((out_dir / "phase4_kitti_astar_done.json").read_text(encoding="utf-8"))
    assert done["status"] == "complete"
    assert "kitti_20deg_1.5m_5iter" in done["kitti"]["aegis_bev_v2_kitti"]
