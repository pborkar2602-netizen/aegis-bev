"""Multi-robot split, dataset-level metric accumulator, blackout-consistent SE(3) target and
full degradation-suite evaluation tests."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from aegis_bev.losses import AegisMultiTaskLoss, BevMetricAccumulator, compute_bev_metrics
from aegis_bev.math_se3 import canonical_cam_rdf_from_lidar_flu
from aegis_bev.models import AegisBevNet, AegisModelConfig
from aegis_bev.subt_mrs import BevConfig, CorruptionConfig, PhysicalCorruptionCurriculum
from aegis_bev.training import EVAL_REGIMES, evaluate_suite, split_shards_per_sequence

SMALL_BEV = BevConfig(x_min=-12.8, x_max=12.8, y_min=-12.8, y_max=12.8, resolution=0.40, grid_h=64, grid_w=64)


def test_per_sequence_split_is_disjoint_gapped_and_covers_every_robot() -> None:
    shards = [Path(f"/x/Corridor01/frame_{i:06d}.npz") for i in range(2000)]
    shards += [Path(f"/x/Floor01/frame_{i:06d}.npz") for i in range(2000)]
    sp = split_shards_per_sequence(shards)
    summ = sp.summary()
    assert set(summ) == {"Corridor01", "Floor01"}
    for seq in ("Corridor01", "Floor01"):
        assert summ[seq]["train"] == 1560 and summ[seq]["val"] == 100 and summ[seq]["test"] == 300
        tr = sorted(int(p.stem.split("_")[1]) for p in sp.train if p.parent.name == seq)
        va = sorted(int(p.stem.split("_")[1]) for p in sp.val[seq])
        te = sorted(int(p.stem.split("_")[1]) for p in sp.test[seq])
        # Temporal order + guard gaps larger than the +/- 8 frame GT submap window
        assert va[0] - tr[-1] > 8 and te[0] - va[-1] > 8
    all_sets = [set(sp.train), set(sp.val_all), set(sp.test_all)]
    assert not (all_sets[0] & all_sets[1]) and not (all_sets[0] & all_sets[2]) and not (all_sets[1] & all_sets[2])


def test_metric_accumulator_matches_batch_metrics_and_merges_exactly() -> None:
    g = torch.Generator().manual_seed(0)
    B, H, W = 4, 32, 32
    preds = {
        "occupancy_logits": torch.randn((B, 1, H, W), generator=g),
        "traversability_logits": torch.randn((B, 3, H, W), generator=g),
        "pred_xi": torch.randn((B, 6), generator=g) * 0.02,
    }
    tgt_trav = torch.randint(0, 3, (B, H, W), generator=g)
    tgt_trav[:, :4] = 255
    targets = {
        "occupancy": torch.randint(0, 2, (B, H, W), generator=g).float(),
        "observed_mask": torch.rand((B, H, W), generator=g) > 0.2,
        "traversability": tgt_trav,
        "xi_target": torch.randn((B, 6), generator=g) * 0.02,
    }
    ref = compute_bev_metrics(preds, targets)
    acc = BevMetricAccumulator()
    acc.update(preds, targets)
    out = acc.compute()
    assert abs(out["occ_iou"] - ref["occ_iou"]) < 1e-4
    assert abs(out["trav_macro_f1"] - ref["trav_macro_f1"]) < 1e-4
    assert abs(out["ece"] - ref["ece"]) < 1e-3
    assert abs(out["se3_rot_err_deg_mean"] - ref["se3_rot_err_deg"]) < 1e-3

    a, b = BevMetricAccumulator(), BevMetricAccumulator()
    a.update({k: v[:2] for k, v in preds.items()}, {k: v[:2] for k, v in targets.items()})
    b.update({k: v[2:] for k, v in preds.items()}, {k: v[2:] for k, v in targets.items()})
    merged = a.merge(b).compute()
    for k in ("occ_iou", "trav_macro_f1", "ece", "se3_rot_err_deg_mean", "num_frames"):
        assert abs(merged[k] - out[k]) < 1e-6, k


def test_full_camera_blackout_never_supervises_unobservable_extrinsic_twist() -> None:
    cfg = CorruptionConfig(
        p_smoke_plume=0.0, p_camera_blackout=1.0, p_low_light_noise=0.0,
        p_lidar_dropout=0.0, p_dust_clutter=0.0, p_extrinsic_knock=1.0,
    )
    cur = PhysicalCorruptionCurriculum(cfg)
    T_gt = canonical_cam_rdf_from_lidar_flu().matrix
    rgb = torch.rand((3, 32, 40))
    pts = torch.randn((64, 4))
    seen_full, seen_half = 0, 0
    for seed in range(40):
        s = cur(rgb, pts, T_gt, severity=1.0, generator=torch.Generator().manual_seed(seed))
        if "cam_full_blackout" in s.corruption_tags:
            seen_full += 1
            assert "extrinsic_se3_knock" not in s.corruption_tags
            assert torch.count_nonzero(s.xi_target) == 0
            assert torch.allclose(s.T_cam_from_lidar_pert, T_gt.float())
        else:
            seen_half += 1
            assert "extrinsic_se3_knock" in s.corruption_tags
        from aegis_bev.math_se3 import se3_exp

        assert torch.allclose(se3_exp(s.xi_target) @ s.T_cam_from_lidar_pert, T_gt.float(), atol=1e-5)
    assert seen_full > 0 and seen_half > 0


def test_class_weighted_traversability_loss_is_finite() -> None:
    B, H, W = 2, 16, 16
    preds = {
        "occupancy_logits": torch.randn((B, 1, H, W)),
        "traversability_logits": torch.randn((B, 3, H, W), requires_grad=True),
        "elevation_pred": torch.randn((B, 1, H, W)),
        "pred_xi": torch.zeros((B, 6)),
        "fused_log_var": torch.zeros((B, 4, H, W)),
    }
    targets = {
        "occupancy": torch.randint(0, 2, (B, H, W)).float(),
        "observed_mask": torch.ones((B, H, W), dtype=torch.bool),
        "traversability": torch.randint(0, 3, (B, H, W)),
        "elevation": torch.zeros((B, H, W)),
        "elevation_mask": torch.ones((B, H, W), dtype=torch.bool),
        "xi_target": torch.zeros((B, 6)),
    }
    out = AegisMultiTaskLoss()(preds, targets)
    assert torch.isfinite(out["loss_traversability"])
    out["loss_total"].backward()
    assert torch.isfinite(preds["traversability_logits"].grad).all()


def _write_fake_shard(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    img = (rng.random((128, 160, 3)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    pts = np.zeros((600, 4), dtype=np.float32)
    pts[:, 0] = rng.uniform(0.5, 11.0, 600)
    pts[:, 1] = rng.uniform(-5.0, 5.0, 600)
    pts[:, 2] = rng.uniform(-1.0, 0.8, 600)
    pts[:, 3] = rng.uniform(0.1, 1.0, 600)
    trav = rng.integers(0, 3, (64, 64)).astype(np.uint8)
    trav[:8] = 255
    np.savez_compressed(
        path,
        rgb_jpeg=np.frombuffer(buf.getvalue(), dtype=np.uint8),
        points_xyzi=pts,
        T_cam_from_lidar=canonical_cam_rdf_from_lidar_flu().matrix.numpy().astype(np.float32),
        K_cam=np.array([[120.0, 0.0, 80.0], [0.0, 120.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        occupancy=rng.integers(0, 2, (64, 64)).astype(np.uint8),
        observed_mask=np.ones((64, 64), dtype=np.uint8),
        traversability=trav,
        elevation=np.zeros((64, 64), dtype=np.float16),
        elevation_mask=np.ones((64, 64), dtype=np.uint8),
    )


def test_evaluate_suite_runs_all_regimes_per_robot(tmp_path: Path) -> None:
    by_seq: dict[str, list[Path]] = {}
    for s_idx, seq in enumerate(("Corridor01", "Floor01")):
        d = tmp_path / seq
        d.mkdir()
        by_seq[seq] = []
        for i in range(3):
            p = d / f"frame_{i:06d}.npz"
            _write_fake_shard(p, seed=100 * s_idx + i)
            by_seq[seq].append(p)
    model = AegisBevNet(AegisModelConfig(bev=SMALL_BEV, pretrained_backbone=False))
    res = evaluate_suite(model, by_seq, torch.device("cpu"), image_hw=(128, 160), batch_size=2, num_workers=0)
    assert set(res) == set(EVAL_REGIMES)
    for regime, per in res.items():
        assert set(per) == {"Corridor01", "Floor01", "all"}
        assert per["all"]["num_frames"] == 6
        for m in per.values():
            assert 0.0 <= m["occ_iou"] <= 1.0 and 0.0 <= m["trav_macro_f1"] <= 1.0
            assert np.isfinite(m["se3_rot_err_deg_mean"])
    assert res["clean"]["all"]["se3_rot_err_deg_mean"] < res["mount_knock"]["all"]["se3_rot_err_deg_mean"] + 10.0
