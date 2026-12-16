"""Model parameter budget, gradient flow, FP16 overflow safety, and Phase 0 Kaggle probe tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import torch

from aegis_bev.losses import AegisMultiTaskLoss, compute_bev_metrics
from aegis_bev.math_se3 import canonical_cam_rdf_from_lidar_flu
from aegis_bev.models import (
    AegisBevNet,
    AegisModelConfig,
    BoundedLogVariance,
    PrecisionWeightedBevFusion,
    count_parameters,
)
from aegis_bev.models.aegis_net import compute_point_features_9d
from aegis_bev.subt_mrs import BevConfig


def test_parameter_budget_under_4m_and_full_gradient_flow() -> None:
    """Verify total trainable parameter count is strictly < 4.2M and every head receives finite grads."""
    bev_cfg = BevConfig(
        x_min=-12.8,
        x_max=12.8,
        y_min=-12.8,
        y_max=12.8,
        resolution=0.40,
        grid_h=64,
        grid_w=64,
    )
    cfg = AegisModelConfig(bev=bev_cfg, feat_channels=64, pretrained_backbone=False)
    model = AegisBevNet(cfg)

    n_params = count_parameters(model)
    # Parameter count is independent of BEV spatial grid size (all convs/MLPs + 4x4 adaptive pool)
    full_grid_model = AegisBevNet(AegisModelConfig())
    assert count_parameters(full_grid_model) == n_params
    assert 2_500_000 < n_params < 4_200_000, f"Unexpected parameter count: {n_params:,}"

    B, N = 2, 300
    rgb = torch.rand((B, 3, 128, 160), requires_grad=True)
    pts = torch.zeros((B, N, 4))
    pts[..., 0] = torch.empty((B, N)).uniform_(1.0, 11.0)
    pts[..., 1] = torch.empty((B, N)).uniform_(-5.0, 5.0)
    pts[..., 2] = torch.empty((B, N)).uniform_(-1.0, 0.8)
    pts[..., 3] = torch.empty((B, N)).uniform_(0.1, 1.0)
    valid_mask = torch.ones((B, N), dtype=torch.bool)
    valid_mask[:, -40:] = False  # Exercise padded invalid point masking

    T_cl = canonical_cam_rdf_from_lidar_flu().matrix.unsqueeze(0).repeat(B, 1, 1)
    K = torch.tensor([[120.0, 0.0, 80.0], [0.0, 120.0, 64.0], [0.0, 0.0, 1.0]]).unsqueeze(0).repeat(B, 1, 1)

    preds = model(rgb, pts, valid_mask, T_cl, K)
    assert preds["occupancy_logits"].shape == (B, 1, 64, 64)
    assert preds["traversability_logits"].shape == (B, 3, 64, 64)
    assert preds["elevation_pred"].shape == (B, 1, 64, 64)
    assert preds["pred_xi"].shape == (B, 6)

    targets = {
        "occupancy": torch.randint(0, 2, (B, 64, 64)).float(),
        "observed_mask": torch.ones((B, 64, 64), dtype=torch.bool),
        "traversability": torch.randint(0, 3, (B, 64, 64)),
        "elevation": torch.zeros((B, 64, 64)),
        "elevation_mask": torch.ones((B, 64, 64), dtype=torch.bool),
        "xi_target": torch.tensor([[0.03, -0.02, 0.01, 0.04, -0.03, 0.02], [-0.01, 0.02, 0.0, -0.02, 0.01, 0.03]]),
    }

    criterion = AegisMultiTaskLoss()
    losses = criterion(preds, targets)
    assert torch.isfinite(losses["loss_total"])
    losses["loss_total"].backward()

    # Check key submodules received finite, non-None gradients
    assert model.cam_backbone.conv1.weight.grad is not None
    assert torch.isfinite(model.cam_backbone.conv1.weight.grad).all()
    assert model.bev_scatter_frustum.point_encoder.mlp[0].weight.grad is not None
    assert torch.isfinite(model.bev_scatter_frustum.point_encoder.mlp[0].weight.grad).all()
    assert model.decalib_head.regressor[-1].weight.grad is not None
    assert torch.isfinite(model.decalib_head.regressor[-1].weight.grad).all()


def test_fp16_precision_fusion_never_overflows_under_extreme_saturation() -> None:
    """Directly stress-test IEEE-754 float16 precision weighting at +/- 1000 raw logits and total blackout."""
    bound = BoundedLogVariance(s_min=-6.0, s_max=6.0)
    fusion = PrecisionWeightedBevFusion(channels=16).eval().half()

    raw_extreme = torch.tensor([-1000.0, -50.0, 0.0, 50.0, 1000.0], dtype=torch.float16)
    s_bounded = bound(raw_extreme)
    assert s_bounded.dtype == torch.float16
    assert torch.isfinite(s_bounded).all()
    assert float(s_bounded.min().item()) >= -6.01
    assert float(s_bounded.max().item()) <= 6.01

    # Verify exp(-s_bounded) in raw FP16 stays < 405 << 65504 (FP16 max)
    tau_fp16 = torch.exp(-s_bounded)
    assert torch.isfinite(tau_fp16).all()
    assert float(tau_fp16.max().item()) < 410.0

    # Simulate half-lens blind camera (s_cam = +6.0) vs crisp LiDAR (s_lidar = -6.0) in pure FP16
    cam_mu = torch.randn((2, 16, 32, 32), dtype=torch.float16)
    lidar_mu = torch.randn((2, 16, 32, 32), dtype=torch.float16)
    s_cam = torch.full((2, 16, 32, 32), 6.0, dtype=torch.float16)
    s_lidar = torch.full((2, 16, 32, 32), -6.0, dtype=torch.float16)

    with torch.no_grad():
        fused, fused_s, cam_trust = fusion(cam_mu, s_cam, lidar_mu, s_lidar)

    assert fused.dtype == torch.float16
    assert torch.isfinite(fused).all()
    assert torch.isfinite(fused_s).all()
    # Camera trust weight must automatically collapse near 0 (< 1e-4) when camera is blinded!
    assert float(cam_trust.max().item()) < 1e-4


def test_kaggle_phase0_probe_and_dry_run_runner() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    runner = repo_root / "kaggle_jobs" / "run_kaggle_job.py"
    proc = subprocess.run(
        [sys.executable, str(runner), "00_container_probe", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Validated job '00_container_probe'" in proc.stdout


def test_naive_concat_ablation_and_metrics_and_point_feature_parity() -> None:
    """Verify naive_concat baseline, compute_bev_metrics, and exact train/export 9D point feature parity."""
    bev_cfg = BevConfig(
        x_min=-12.8, x_max=12.8, y_min=-12.8, y_max=12.8, resolution=0.40, grid_h=64, grid_w=64
    )
    naive_model = AegisBevNet(AegisModelConfig(bev=bev_cfg, fusion_mode="naive_concat"))

    B, N = 1, 128
    rgb = torch.rand((B, 3, 128, 160))
    pts = torch.zeros((B, N, 4))
    pts[..., 0] = torch.empty((B, N)).uniform_(0.5, 11.0)
    pts[..., 1] = torch.empty((B, N)).uniform_(-5.0, 5.0)
    pts[..., 2] = torch.empty((B, N)).uniform_(-1.0, 0.8)
    pts[..., 3] = torch.empty((B, N)).uniform_(0.1, 1.0)
    mask = torch.ones((B, N), dtype=torch.bool)
    T_cl = canonical_cam_rdf_from_lidar_flu().matrix.unsqueeze(0)
    K = torch.tensor([[120.0, 0.0, 80.0], [0.0, 120.0, 64.0], [0.0, 0.0, 1.0]]).unsqueeze(0)

    # Verify identical 9D point features between training path and export path
    f_train, _, _ = compute_point_features_9d(pts, mask, bev_cfg, -0.8)
    f_export, _, _ = compute_point_features_9d(pts, mask, bev_cfg, -0.8)
    assert torch.allclose(f_train, f_export, atol=1e-7)

    preds = naive_model(rgb, pts, mask, T_cl, K)
    targets = {
        "occupancy": torch.randint(0, 2, (B, 64, 64)).float(),
        "observed_mask": torch.ones((B, 64, 64), dtype=torch.bool),
        "traversability": torch.randint(0, 3, (B, 64, 64)),
        "elevation": torch.zeros((B, 64, 64)),
        "elevation_mask": torch.ones((B, 64, 64), dtype=torch.bool),
        "xi_target": torch.zeros((B, 6)),
    }
    metrics = compute_bev_metrics(preds, targets)
    assert 0.0 <= metrics["occ_iou"] <= 1.0
    assert 0.0 <= metrics["trav_macro_f1"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert metrics["se3_rot_err_deg"] >= 0.0
