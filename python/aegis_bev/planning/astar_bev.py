"""8-connected BEV A* local planner for downstream collision-rate evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import numpy as np


@dataclass(frozen=True)
class AStarPlanResult:
    found: bool
    path: list[tuple[int, int]]
    path_cost: float
    collided_gt: bool
    min_gt_clearance_m: float


def _inflate_obstacles(blocked: np.ndarray, radius_cells: int) -> np.ndarray:
    """Fast binary dilation by square/circular radius without scipy dependency."""
    if radius_cells <= 0:
        return blocked.copy()
    H, W = blocked.shape
    out = blocked.copy()
    for dr in range(-radius_cells, radius_cells + 1):
        for dc in range(-radius_cells, radius_cells + 1):
            if dr * dr + dc * dc > radius_cells * radius_cells + 1:
                continue
            r0 = max(0, dr)
            r1 = H + min(0, dr)
            c0 = max(0, dc)
            c1 = W + min(0, dc)
            out[r0:r1, c0:c1] |= blocked[r0 - dr : r1 - dr, c0 - dc : c1 - dc]
    return out


def plan_bev_astar(
    pred_occ_prob: np.ndarray,
    pred_trav_cls: np.ndarray,
    gt_occ: np.ndarray,
    gt_obs: np.ndarray,
    resolution_m: float = 0.20,
    robot_radius_cells: int = 0,
    goal_forward_m: float = 4.0,
) -> AStarPlanResult:
    """Plan an 8-connected A* path from ego `(H//2, W//2)` forward and check GT collisions."""
    H, W = pred_occ_prob.shape
    sr, sc = H // 2, W // 2
    raw_blocked = ((pred_occ_prob > 0.5) | (pred_trav_cls == 2)) & (gt_obs > 0.5)
    blocked = _inflate_obstacles(raw_blocked, robot_radius_cells)
    # Keep immediate ego footprint clear so robot does not self-lock at origin
    blocked[max(0, sr - 1) : min(H, sr + 2), max(0, sc - 1) : min(W, sc + 2)] = False

    target_r = min(H - 2, sr + int(round(goal_forward_m / resolution_m)))
    target_c = sc
    if blocked[target_r, target_c]:
        # Pick nearest unblocked frontier cell around target lookahead
        best_d = 1e9
        found_goal = False
        for r in range(max(sr + 8, target_r - 12), min(H - 1, target_r + 12)):
            for c in range(max(1, sc - 25), min(W - 1, sc + 26)):
                if not blocked[r, c]:
                    d = (r - target_r) ** 2 + (c - target_c) ** 2
                    if d < best_d:
                        best_d = d
                        target_r, target_c = r, c
                        found_goal = True
        if not found_goal:
            return AStarPlanResult(found=False, path=[], path_cost=float("inf"), collided_gt=False, min_gt_clearance_m=0.0)

    # Restrict search window to forward corridor for speed (H/2 - 5 .. H-1, sc-50 .. sc+50)
    r_min, r_max = max(0, sr - 5), H
    c_min, c_max = max(0, sc - 50), min(W, sc + 51)

    trav_mult = np.where(pred_trav_cls == 1, 2.5, 1.0)
    g_score = np.full((H, W), float("inf"), dtype=np.float64)
    g_score[sr, sc] = 0.0
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    pq: list[tuple[float, int, int]] = [(math.hypot(target_r - sr, target_c - sc), sr, sc)]
    visited = np.zeros((H, W), dtype=bool)

    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]

    found = False
    while pq:
        _, r, c = heapq.heappop(pq)
        if visited[r, c]:
            continue
        visited[r, c] = True
        if r == target_r and c == target_c:
            found = True
            break
        g_cur = g_score[r, c]
        for dr, dc, step_len in nbrs:
            nr, nc = r + dr, c + dc
            if nr < r_min or nr >= r_max or nc < c_min or nc >= c_max:
                continue
            if visited[nr, nc] or blocked[nr, nc]:
                continue
            ng = g_cur + step_len * float(trav_mult[nr, nc])
            if ng < g_score[nr, nc]:
                g_score[nr, nc] = ng
                parent[(nr, nc)] = (r, c)
                heapq.heappush(pq, (ng + math.hypot(target_r - nr, target_c - nc), nr, nc))

    if not found:
        return AStarPlanResult(found=False, path=[], path_cost=float("inf"), collided_gt=False, min_gt_clearance_m=0.0)

    path: list[tuple[int, int]] = []
    cur = (target_r, target_c)
    while cur != (sr, sc):
        path.append(cur)
        cur = parent[cur]
    path.append((sr, sc))
    path.reverse()

    gt_obs_hit = (gt_occ > 0.5) & (gt_obs > 0.5)
    collided = any(bool(gt_obs_hit[r, c]) for r, c in path[1:])

    obs_coords = np.argwhere(gt_obs_hit)
    if len(obs_coords) == 0 or len(path) <= 1:
        min_clear = 5.0
    else:
        p_arr = np.asarray(path[1:], dtype=np.float64)
        dists = np.sqrt(((p_arr[:, None, :] - obs_coords[None, :, :]) ** 2).sum(axis=-1))
        min_clear = float(dists.min()) * resolution_m

    return AStarPlanResult(
        found=True,
        path=path,
        path_cost=float(g_score[target_r, target_c]) * resolution_m,
        collided_gt=collided,
        min_gt_clearance_m=min_clear,
    )


def evaluate_bev_astar_safety(results: list[AStarPlanResult]) -> dict[str, float]:
    """Aggregate collision rate, plan success rate, path cost, and clearance."""
    n = max(len(results), 1)
    found = [r for r in results if r.found]
    n_found = len(found)
    collisions = sum(1 for r in found if r.collided_gt)
    return {
        "num_frames": float(len(results)),
        "plan_success_rate": round(n_found / n, 4),
        "collision_rate_on_found": round(collisions / max(n_found, 1), 4),
        "unsafe_or_fail_rate": round((collisions + (len(results) - n_found)) / n, 4),
        "mean_path_cost_m": round(float(np.mean([r.path_cost for r in found])) if found else 0.0, 3),
        "mean_min_clearance_m": round(float(np.mean([r.min_gt_clearance_m for r in found])) if found else 0.0, 3),
    }
