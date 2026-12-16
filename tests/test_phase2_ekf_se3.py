"""Comprehensive Phase 2 tests: 6-DoF Lie-group EKF, adversarial numerical fuzzing, ONNX export,
and full end-to-end subprocess execution of the Kaggle orchestrator (`--smoke-test`)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
import torch

from aegis_bev.ekf_se3 import (
    AegisBevV2Net,
    AegisV2Loss,
    EKFCorruptionCurriculum,
    FixedDampingSE3Filter,
    SE3LieGroupEKF,
    export_aegis_v2_onnx,
    se3_residual_deg_cm,
)
from aegis_bev.ekf_se3.lie_ekf import se3_exp_np
from aegis_bev.math_se3 import canonical_cam_rdf_from_lidar_flu, se3_exp, se3_log
from aegis_bev.models import AegisModelConfig
from aegis_bev.subt_mrs import BevConfig

SMALL_BEV = BevConfig(x_min=-12.8, x_max=12.8, y_min=-12.8, y_max=12.8, resolution=0.40, grid_h=64, grid_w=64)


def test_se3_lie_group_ekf_convergence_and_blackout_immunity() -> None:
    T_gt = canonical_cam_rdf_from_lidar_flu().matrix.numpy().astype(np.float64)
    xi_knock = np.array([0.08, -0.05, 0.03, math.radians(3.5), math.radians(-2.8), math.radians(2.1)], dtype=np.float64)
    T_pert = se3_exp_np(xi_knock) @ T_gt

    # 1) Under blackout (high log_var = +2.0) even noisy measurements must barely move T
    ekf_black = SE3LieGroupEKF(T_gt)
    ung_black = FixedDampingSE3Filter(T_gt, alpha=0.25)
    for step in range(15):
        noisy_meas = np.array([0.08, -0.06, 0.04, 0.09, -0.08, 0.07], dtype=np.float64)
        ekf_black.step(noisy_meas, np.full(6, 2.0))
        ung_black.step(noisy_meas)
    rot_ekf_b, trans_ekf_b = se3_residual_deg_cm(ekf_black.T, T_gt)
    rot_ung_b, _ = se3_residual_deg_cm(ung_black.T, T_gt)
    assert rot_ekf_b < 0.05 and trans_ekf_b < 0.1
    assert rot_ung_b > 5.0

    # 2) After a 5+ deg knock with confident measurements (log_var = -8.0), Mahalanobis gate + EKF recovers fast
    ekf_rec = SE3LieGroupEKF(T_pert)
    for _ in range(10):
        T_delta = T_gt @ np.linalg.inv(ekf_rec.T)
        xi_true = se3_log(torch.from_numpy(T_delta)).numpy()
        info = ekf_rec.step(xi_true, np.full(6, -8.0))
        assert np.all(np.isfinite(info["P_diag"]))
        assert np.all(info["P_diag"] > 0.0)
    rot_final, trans_final = se3_residual_deg_cm(ekf_rec.T, T_gt)
    assert rot_final < 0.1 and trans_final < 0.2


def test_adversarial_zero_nan_fuzz_training_20_steps() -> None:
    """Stress-test 20 backward steps with black RGB, 100% LiDAR dropout, 0-deg & 5-deg knocks."""
    torch.manual_seed(0)
    cfg = AegisModelConfig(bev=SMALL_BEV, fusion_mode="precision_gated", pretrained_backbone=False)
    model = AegisBevV2Net(mode="ekf_gated", cfg=cfg)
    criterion = AegisV2Loss(mode="ekf_gated")
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)
    T_gt = canonical_cam_rdf_from_lidar_flu().matrix.unsqueeze(0).repeat(2, 1, 1)
    K = torch.tensor([[120.0, 0.0, 80.0], [0.0, 120.0, 64.0], [0.0, 0.0, 1.0]]).unsqueeze(0).repeat(2, 1, 1)

    B, N = 2, 128
    for step in range(20):
        mode = step % 4
        rgb = torch.zeros((B, 3, 128, 160)) if mode == 0 else torch.rand((B, 3, 128, 160))
        pts = torch.zeros((B, N, 4))
        pts[..., 0] = torch.empty((B, N)).uniform_(1.0, 11.0)
        pts[..., 1] = torch.empty((B, N)).uniform_(-5.0, 5.0)
        pts[..., 2] = torch.empty((B, N)).uniform_(-1.0, 0.8)
        pts[..., 3] = torch.empty((B, N)).uniform_(0.1, 1.0)
        mask = torch.zeros((B, N), dtype=torch.bool) if mode == 1 else torch.ones((B, N), dtype=torch.bool)

        if mode == 2:
            xi_t = torch.zeros((B, 6))
            T_in = T_gt
        else:
            xi_t = torch.tensor([[0.05, -0.04, 0.02, 0.07, -0.06, 0.05], [-0.05, 0.03, -0.02, -0.06, 0.05, -0.04]])
            T_in = torch.bmm(se3_exp(-xi_t), T_gt)

        targets = {
            "occupancy": torch.randint(0, 2, (B, 64, 64)).float(),
            "observed_mask": torch.ones((B, 64, 64), dtype=torch.bool),
            "traversability": torch.randint(0, 3, (B, 64, 64)),
            "elevation": torch.zeros((B, 64, 64)),
            "elevation_mask": torch.ones((B, 64, 64), dtype=torch.bool),
            "xi_target": xi_t,
        }

        optim.zero_grad(set_to_none=True)
        preds = model(rgb, pts, mask, T_in, K)
        assert float(preds["pred_xi_log_var"].min().item()) >= -10.01
        assert float(preds["pred_xi_log_var"].max().item()) <= 2.01
        losses = criterion(preds, targets)
        for k, v in losses.items():
            assert torch.isfinite(v), f"Non-finite {k} at adversarial step {step}"
        assert float(losses["loss_se3_nll"].item()) >= 0.0
        losses["loss_total"].backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Unused DDP param in AegisBevV2Net: {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name} at step {step}"
        optim.step()


def test_ungated_lccnet_forward_backward_finite() -> None:
    """Verify ungated_lccnet mode (trained with DDP find_unused_parameters=True) computes finite loss & grads."""
    torch.manual_seed(1)
    cfg = AegisModelConfig(bev=SMALL_BEV, fusion_mode="naive_concat", pretrained_backbone=False)
    model = AegisBevV2Net(mode="ungated_lccnet", cfg=cfg)
    criterion = AegisV2Loss(mode="ungated_lccnet")
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)

    B, N = 2, 64
    rgb = torch.rand((B, 3, 128, 160))
    pts = torch.rand((B, N, 4))
    pts[..., 0] = 2.0 + 8.0 * pts[..., 0]
    pts[..., 1] = -4.0 + 8.0 * pts[..., 1]
    mask = torch.ones((B, N), dtype=torch.bool)
    T_in = canonical_cam_rdf_from_lidar_flu().matrix.unsqueeze(0).repeat(B, 1, 1)
    K = torch.tensor([[120.0, 0.0, 80.0], [0.0, 120.0, 64.0], [0.0, 0.0, 1.0]]).unsqueeze(0).repeat(B, 1, 1)
    targets = {
        "occupancy": torch.randint(0, 2, (B, 64, 64)).float(),
        "observed_mask": torch.ones((B, 64, 64), dtype=torch.bool),
        "traversability": torch.randint(0, 3, (B, 64, 64)),
        "elevation": torch.zeros((B, 64, 64)),
        "elevation_mask": torch.ones((B, 64, 64), dtype=torch.bool),
        "xi_target": torch.zeros((B, 6)),
    }
    optim.zero_grad(set_to_none=True)
    preds = model(rgb, pts, mask, T_in, K)
    losses = criterion(preds, targets)
    for k, v in losses.items():
        assert torch.isfinite(v), f"Non-finite {k}"
    losses["loss_total"].backward()
    grad_count = sum(1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert grad_count > 0
    optim.step()


def test_ekf_curriculum_blackout_retains_independent_knock_and_onnx_v2(tmp_path: Path) -> None:
    cur = EKFCorruptionCurriculum(p_extrinsic_knock=1.0)
    T_gt = canonical_cam_rdf_from_lidar_flu().matrix
    rgb = torch.rand((3, 32, 40))
    pts = torch.randn((64, 4))
    sample = cur(rgb, pts, T_gt, severity=1.0, generator=torch.Generator().manual_seed(11))
    assert "extrinsic_se3_knock" in sample.corruption_tags
    assert torch.allclose(se3_exp(sample.xi_target) @ sample.T_cam_from_lidar_pert, T_gt.float(), atol=1e-5)

    model = AegisBevV2Net(mode="ekf_gated", cfg=AegisModelConfig(pretrained_backbone=False))
    onnx_out = export_aegis_v2_onnx(model, tmp_path / "v2.onnx", image_hw=(128, 160), num_points=256)
    proto = onnx.load(str(onnx_out))
    assert any(n.op_type == "BevScatterPluginV3" for n in proto.graph.node)
    assert "pred_xi_log_var" in [o.name for o in proto.graph.output]


def test_phase2_kaggle_orchestrator_end_to_end_smoke(tmp_path: Path) -> None:
    """Run the EXACT Kaggle script end-to-end locally in a subprocess (`--smoke-test`)."""
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "kaggle_jobs" / "05_phase2_se3_ekf_suite" / "phase2_se3_ekf_suite.py"
    out_dir = tmp_path / "phase2_smoke_out"
    proc = subprocess.run(
        [sys.executable, str(script), "--smoke-test", "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    summary_path = out_dir / "phase2_summary.json"
    curves_path = out_dir / "ekf_vs_ungated_curves.csv"
    cov_path = out_dir / "ekf_dof_covariance_trace.csv"
    onnx_path = out_dir / "aegis_bev_v2_ekf.onnx"
    done_path = out_dir / "orchestrator_done.json"

    for p in (summary_path, curves_path, cov_path, onnx_path, done_path):
        assert p.exists(), f"Missing output artifact: {p}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["onnx_exported"] is True
    assert summary["stage_status"]["closed_loop"] == "ok"
    assert summary["stage_status"]["five_regime_suite"] == "ok"
    assert set(summary["closed_loop_ekf_vs_ungated"]) == {
        "knock_3deg_5cm",
        "knock_5deg_10cm",
        "sustained_smoke_and_blackout",
        "knock_then_blackout_then_clear",
        "mid_mission_knock_t10",
    }
    with open(curves_path, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) > 10
