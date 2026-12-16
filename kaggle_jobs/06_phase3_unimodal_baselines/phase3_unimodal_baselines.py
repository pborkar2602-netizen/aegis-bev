"""Phase 3 Unimodal Ablation Suite: LiDAR-only & Camera-only 60-epoch DDP Baselines.

Trains two matched unimodal baselines on DARPA SubT-MRS (`Corridor01` UGV + `Floor01` Spot)
under the identical `PhysicalCorruptionCurriculum` and 5-regime held-out evaluation suite
(`clean`, `smoke_lowlight`, `sensor_dropout`, `mount_knock`, `full_chaos`) to quantify the
exact empirical margin of Aegis-BEV precision-gated Camera+LiDAR+IMU fusion over single sensors.

Supports `--smoke-test` for full local CPU end-to-end verification before pushing to Kaggle.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def _ensure_pkg() -> None:
    if Path("/kaggle/input").exists():
        for p in Path("/kaggle/input").rglob("pyproject.toml"):
            py_root = str(p.parent / "python")
            if py_root not in sys.path:
                sys.path.insert(0, py_root)
            os.environ["PYTHONPATH"] = f"{py_root}:{os.environ.get('PYTHONPATH', '')}"
            return
    local_py = Path(__file__).resolve().parents[2] / "python"
    if local_py.exists() and str(local_py) not in sys.path:
        sys.path.insert(0, str(local_py))
        os.environ["PYTHONPATH"] = f"{local_py}:{os.environ.get('PYTHONPATH', '')}"


def _setup_distributed():
    import torch
    import torch.distributed as dist

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            return rank, world_size, torch.device("cuda", local_rank)
        return rank, world_size, torch.device("cpu")
    return 0, 1, torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _discover_shards(shards_dir: Path | None) -> list[Path]:
    if shards_dir is not None and shards_dir.exists():
        found = sorted(shards_dir.rglob("frame_*.npz"))
        if found:
            return found
    k_in = Path("/kaggle/input")
    if k_in.exists():
        found = sorted(k_in.rglob("frame_*.npz"))
        if found:
            return found
    raise FileNotFoundError(f"No frame_*.npz shards found under {shards_dir or k_in}")


def _write_synthetic_smoke_shards(root: Path, per_seq: int = 12, image_hw: tuple[int, int] = (128, 160)) -> Path:
    import numpy as np
    from PIL import Image
    from aegis_bev.math_se3 import canonical_cam_rdf_from_lidar_flu

    root.mkdir(parents=True, exist_ok=True)
    h, w = image_hw
    T_cl = canonical_cam_rdf_from_lidar_flu().matrix.numpy().astype(np.float32)
    K_cam = np.array([[120.0, 0.0, w * 0.5], [0.0, 120.0, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    for s_idx, seq in enumerate(("Corridor01", "Floor01")):
        sdir = root / seq
        sdir.mkdir(parents=True, exist_ok=True)
        for i in range(per_seq):
            rng = np.random.default_rng(2000 * s_idx + i)
            img = (rng.random((h, w, 3)) * 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=88)
            pts = np.zeros((512, 4), dtype=np.float32)
            pts[:, 0] = rng.uniform(1.0, 18.0, 512)
            pts[:, 1] = rng.uniform(-8.0, 8.0, 512)
            pts[:, 2] = rng.uniform(-1.0, 1.2, 512)
            pts[:, 3] = rng.uniform(0.1, 1.0, 512)
            occ = rng.integers(0, 2, (256, 256)).astype(np.uint8)
            obs = np.ones((256, 256), dtype=np.uint8)
            trav = rng.integers(0, 3, (256, 256)).astype(np.uint8)
            trav[:16, :] = 255
            np.savez_compressed(
                sdir / f"frame_{i:06d}.npz",
                rgb_jpeg=np.frombuffer(buf.getvalue(), dtype=np.uint8),
                points_xyzi=pts,
                T_cam_from_lidar=T_cl,
                K_cam=K_cam,
                occupancy=occ,
                observed_mask=obs,
                traversability=trav,
                elevation=np.zeros((256, 256), dtype=np.float16),
                elevation_mask=np.ones((256, 256), dtype=np.uint8),
            )
    return root


def _build_unimodal_net(mode: str, pretrained: bool = False):
    import torch
    import torch.nn as nn
    from aegis_bev.models import AegisModelConfig, BevScatterFrustumRef, CameraResNet18TruncFPN
    from aegis_bev.models.aegis_net import CompactBevDecoder

    if mode not in ("lidar_only", "cam_only"):
        raise ValueError(f"Unsupported unimodal mode: {mode}")

    class UnimodalBevNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mode = mode
            self.cfg = AegisModelConfig(pretrained_backbone=False)
            C = self.cfg.feat_channels
            if mode == "cam_only":
                self.cam_backbone: nn.Module | None = CameraResNet18TruncFPN(
                    out_channels=C,
                    in_channels=self.cfg.in_channels,
                    s_min=self.cfg.log_var_min,
                    s_max=self.cfg.log_var_max,
                    pretrained=pretrained,
                )
            else:
                self.cam_backbone = None
            self.bev_scatter_frustum = BevScatterFrustumRef(self.cfg)
            self.decoder = CompactBevDecoder(channels=C)

        def forward(
            self,
            rgb: torch.Tensor,
            points_xyzi: torch.Tensor,
            point_valid_mask: torch.Tensor,
            T_cam_from_lidar: torch.Tensor,
            K_cam: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            B, _, H_img, W_img = rgb.shape
            C = self.cfg.feat_channels
            H, W = self.cfg.bev.grid_h, self.cfg.bev.grid_w
            image_hw = (H_img, W_img)

            if self.mode == "lidar_only":
                cam_mu = torch.zeros((B, C, max(1, H_img // 4), max(1, W_img // 4)), dtype=points_xyzi.dtype, device=points_xyzi.device)
                cam_lv = torch.zeros_like(cam_mu)
                lifted = self.bev_scatter_frustum(
                    points_xyzi=points_xyzi,
                    point_valid_mask=point_valid_mask,
                    cam_mu=cam_mu,
                    cam_log_var=cam_lv,
                    T_cam_from_lidar=T_cam_from_lidar,
                    K_cam=K_cam,
                    image_hw=image_hw,
                )
                bev_feat = lifted["lidar_mu"]
                fused_lv = lifted["lidar_log_var"]
                trust = torch.zeros((B, 1, H, W), dtype=bev_feat.dtype, device=bev_feat.device)
            else:
                assert self.cam_backbone is not None
                cam_mu, cam_lv = self.cam_backbone(rgb)
                zero_pts = torch.zeros_like(points_xyzi)
                zero_mask = torch.zeros_like(point_valid_mask)
                lifted = self.bev_scatter_frustum(
                    points_xyzi=zero_pts,
                    point_valid_mask=zero_mask,
                    cam_mu=cam_mu,
                    cam_log_var=cam_lv,
                    T_cam_from_lidar=T_cam_from_lidar,
                    K_cam=K_cam,
                    image_hw=image_hw,
                )
                bev_feat = lifted["cam_bev_mu"]
                fused_lv = lifted["cam_bev_log_var"]
                trust = torch.ones((B, 1, H, W), dtype=bev_feat.dtype, device=bev_feat.device)

            preds = self.decoder(bev_feat)
            preds.update(
                {
                    "pred_xi": torch.zeros((B, 6), dtype=torch.float32, device=bev_feat.device),
                    "fused_log_var": fused_lv,
                    "cam_bev_log_var": lifted["cam_bev_log_var"],
                    "lidar_log_var": lifted["lidar_log_var"],
                    "cam_trust_weight": trust,
                }
            )
            return preds

    return UnimodalBevNet()


def _train_arm(args: argparse.Namespace, mode: str) -> None:
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, DistributedSampler

    from aegis_bev.losses import AegisMultiTaskLoss
    from aegis_bev.models import count_parameters
    from aegis_bev.subt_mrs import PhysicalCorruptionCurriculum, SubtMrsShardDataset
    from aegis_bev.training import evaluate_suite, split_shards_per_sequence
    from aegis_bev.utils import SmartJobTracker

    rank, world_size, device = _setup_distributed()
    is_main = rank == 0
    shards = _discover_shards(args.shards_dir)
    split = split_shards_per_sequence(shards)
    train_shards = split.train
    image_hw = (args.image_h, args.image_w)

    model = _build_unimodal_net(mode=mode, pretrained=False).to(device)
    if mode == "cam_only" and (not args.no_pretrained) and Path("/kaggle/input").exists():
        weight_hits = list(Path("/kaggle/input").rglob("resnet18_imagenet.pth"))
        if weight_hits and model.cam_backbone is not None:
            sd = torch.load(weight_hits[0], map_location="cpu", weights_only=True)
            missing, unexpected = model.cam_backbone.load_state_dict(sd, strict=False)
            if is_main:
                print(f"[{mode}] Loaded {weight_hits[0].name} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    if world_size > 1:
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=(mode == "cam_only"),
        )
    raw_model = model.module if isinstance(model, DDP) else model

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = min(5, max(1, args.epochs // 10))

    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return 0.2 + 0.8 * (ep + 1) / float(warmup)
        prog = (ep - warmup) / float(max(1, args.epochs - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    criterion = AegisMultiTaskLoss()
    curriculum = PhysicalCorruptionCurriculum()

    arm_dir = args.out_dir / mode
    arm_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = arm_dir / f"{mode}_latest.pt"
    best_ckpt = arm_dir / f"{mode}_best.pt"
    hist_path = arm_dir / f"{mode}_history.json"

    tracker = SmartJobTracker(arm_dir, total_units=args.epochs, max_wall_minutes=args.max_wall_minutes) if is_main else None
    history: list[dict] = []
    start_epoch = 0

    if latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model_state_dict"])
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck.get("epoch", 0))
        for _ in range(start_epoch):
            scheduler.step()
        if hist_path.exists():
            history = json.loads(hist_path.read_text(encoding="utf-8"))

    if is_main:
        print(f"[{mode}] world={world_size} device={device} params={count_parameters(raw_model):,} split={json.dumps(split.summary())}", flush=True)

    best_score = max([h["score"] for h in history if "score" in h], default=-1e9)
    stop = False
    for epoch in range(start_epoch, args.epochs):
        if tracker and tracker.should_stop_for_wall_limit():
            print(f"[{mode}] Wall-clock limit reached cleanly at epoch {epoch}", flush=True)
            stop = True
        if world_size > 1:
            flag = torch.tensor([1 if stop else 0], device=device)
            dist.broadcast(flag, src=0)
            stop = bool(flag.item())
        if stop:
            break

        ramp = max(1, args.epochs // 2)
        severity = min(1.0, 0.25 + 0.75 * ((epoch + 1) / float(ramp)))
        ds = SubtMrsShardDataset(train_shards, max_points=16384, image_hw=image_hw, curriculum=curriculum, severity=severity)
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
        if sampler is not None:
            sampler.set_epoch(epoch)
        drop_last = len(ds) >= args.batch_size * max(world_size, 1)
        loader = DataLoader(
            ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
            num_workers=args.num_workers, pin_memory=(device.type == "cuda"), drop_last=drop_last,
        )

        comp_sums: dict[str, float] = {}
        n_steps, n_skipped = 0, 0
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            preds = model(batch["rgb"], batch["points_xyzi"], batch["point_valid_mask"], batch["T_cam_from_lidar"], batch["K_cam"])
            losses = criterion(preds, batch)
            loss = losses["loss_total"]

            finite = torch.isfinite(loss).float()
            if world_size > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if finite.item() < 1.0:
                n_skipped += 1
                continue

            loss.backward()
            grads_ok = torch.tensor(
                [1.0 if all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None) else 0.0],
                device=device,
            )
            if world_size > 1:
                dist.all_reduce(grads_ok, op=dist.ReduceOp.MIN)
            if grads_ok.item() < 1.0:
                optimizer.zero_grad(set_to_none=True)
                n_skipped += 1
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            n_steps += 1
            for k, v in losses.items():
                comp_sums[k] = comp_sums.get(k, 0.0) + float(v.detach().item())

        scheduler.step()
        rec = {k: round(v / max(n_steps, 1), 5) for k, v in comp_sums.items()}
        rec.update({"epoch": epoch + 1, "severity": round(severity, 3), "steps": n_steps, "skipped": n_skipped})

        if is_main:
            print(f"[{mode} EP {epoch + 1}/{args.epochs}] loss={rec.get('loss_total', 0.0):.4f} occ={rec.get('loss_occupancy', 0.0):.4f} trav={rec.get('loss_traversability', 0.0):.4f} skipped={n_skipped}", flush=True)
            torch.save({"epoch": epoch + 1, "mode": mode, "model_state_dict": raw_model.state_dict(), "optimizer_state_dict": optimizer.state_dict()}, latest_ckpt)
            if (epoch + 1) % args.val_every == 0 or (epoch + 1) == args.epochs:
                val = evaluate_suite(
                    raw_model, split.val, device, regimes=("clean", "full_chaos"),
                    image_hw=image_hw, batch_size=min(args.batch_size, 4), num_workers=args.num_workers,
                )
                c, x = val["clean"]["all"], val["full_chaos"]["all"]
                score = (c["occ_iou"] + x["occ_iou"]) + 0.5 * (c["trav_macro_f1"] + x["trav_macro_f1"])
                rec["score"] = round(score, 5)
                rec["val_clean_iou"] = c["occ_iou"]
                rec["val_chaos_iou"] = x["occ_iou"]
                print(f"[{mode} VAL @{epoch + 1}] clean_iou={c['occ_iou']:.4f} chaos_iou={x['occ_iou']:.4f} trav_clean={c['trav_macro_f1']:.4f} score={score:.4f}", flush=True)
                eligible = (severity >= 1.0) or ((epoch + 1) == args.epochs)
                if eligible and score > best_score:
                    best_score = score
                    torch.save({"epoch": epoch + 1, "mode": mode, "model_state_dict": raw_model.state_dict(), "score": score}, best_ckpt)
            history.append(rec)
            hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            assert tracker is not None
            tracker.mark_done(completed_units=epoch + 1, last_loss=rec.get("loss_total", 0.0))

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()

    if is_main:
        if not best_ckpt.exists() and latest_ckpt.exists():
            ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
            torch.save({"epoch": ck["epoch"], "mode": mode, "model_state_dict": ck["model_state_dict"], "score": 0.0}, best_ckpt)
        if latest_ckpt.exists():
            latest_ckpt.unlink()


def _load_best(mode: str, arm_dir: Path, device):
    import torch

    model = _build_unimodal_net(mode=mode, pretrained=False).to(device)
    ck = torch.load(arm_dir / f"{mode}_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck.get("epoch")


def _run_eval_only(args: argparse.Namespace) -> None:
    import torch
    from aegis_bev.training import ROBOT_OF_SEQUENCE, evaluate_suite, split_shards_per_sequence

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    shards = _discover_shards(args.shards_dir)
    split = split_shards_per_sequence(shards)
    image_hw = (args.image_h, args.image_w)

    lidar_model, lidar_ep = _load_best("lidar_only", args.out_dir / "lidar_only", device)
    cam_model, cam_ep = _load_best("cam_only", args.out_dir / "cam_only", device)

    stage_status: dict[str, str] = {}
    test_lidar, test_cam = {}, {}
    try:
        test_lidar = evaluate_suite(
            lidar_model, split.test, device, image_hw=image_hw, batch_size=min(args.batch_size, 4), num_workers=args.num_workers
        )
        test_cam = evaluate_suite(
            cam_model, split.test, device, image_hw=image_hw, batch_size=min(args.batch_size, 4), num_workers=args.num_workers
        )
        stage_status["five_regime_suite"] = "ok"
    except Exception as exc:
        stage_status["five_regime_suite"] = f"error: {exc!r}"

    summary = {
        "split": split.summary(),
        "robots": {s: ROBOT_OF_SEQUENCE.get(s, s) for s in split.test},
        "lidar_only_best_epoch": lidar_ep,
        "cam_only_best_epoch": cam_ep,
        "test_lidar_only": test_lidar,
        "test_cam_only": test_cam,
        "stage_status": stage_status,
    }
    (args.out_dir / "unimodal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "stage_status.json").write_text(json.dumps(stage_status, indent=2), encoding="utf-8")
    print("[UNIMODAL SUMMARY]", json.dumps(stage_status, indent=2), flush=True)


def _run_subprocess_arm(script: str, arm: str, forward_args: list[str], use_ddp: bool) -> None:
    import torch

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if use_ddp and n_gpu > 1:
        cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n_gpu}", script, "--arm", arm, *forward_args]
    else:
        cmd = [sys.executable, script, "--arm", arm, *forward_args]
    print(f"[ORCHESTRATOR] Running {arm}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Unimodal arm '{arm}' failed with exit code {proc.returncode}")


def main() -> None:
    _ensure_pkg()
    parser = argparse.ArgumentParser(description="Phase 3: Unimodal Baselines (lidar_only + cam_only).")
    parser.add_argument("--arm", default="orchestrate", choices=["orchestrate", "lidar_only", "cam_only", "eval_only"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--max-wall-minutes", type=float, default=240.0)
    parser.add_argument("--image-h", type=int, default=480)
    parser.add_argument("--image-w", type=int, default=640)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--shards-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/unimodal_out"))
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test and args.arm == "orchestrate":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.shards_dir = _write_synthetic_smoke_shards(args.out_dir / "_smoke_shards", per_seq=20, image_hw=(128, 160))
        args.epochs = 1
        args.batch_size = 2
        args.val_every = 1
        args.image_h = 128
        args.image_w = 160
        args.num_workers = 0
        args.no_pretrained = True

    if args.arm == "orchestrate":
        t0 = time.perf_counter()
        args.out_dir.mkdir(parents=True, exist_ok=True)
        fwd = [
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--lr", str(args.lr),
            "--val-every", str(args.val_every),
            "--max-wall-minutes", str(args.max_wall_minutes),
            "--image-h", str(args.image_h),
            "--image-w", str(args.image_w),
            "--num-workers", str(args.num_workers),
            "--out-dir", str(args.out_dir),
        ]
        if args.shards_dir is not None:
            fwd += ["--shards-dir", str(args.shards_dir)]
        if args.no_pretrained:
            fwd.append("--no-pretrained")

        script = os.path.abspath(__file__)
        _run_subprocess_arm(script, "lidar_only", fwd, use_ddp=True)
        _run_subprocess_arm(script, "cam_only", fwd, use_ddp=True)
        _run_subprocess_arm(script, "eval_only", fwd, use_ddp=False)
        elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
        (args.out_dir / "orchestrator_done.json").write_text(
            json.dumps({"elapsed_minutes": elapsed_min, "status": "complete"}, indent=2), encoding="utf-8"
        )
        print(f"[ORCHESTRATOR] Unimodal baselines complete in {elapsed_min} min", flush=True)
    elif args.arm in ("lidar_only", "cam_only"):
        _train_arm(args, args.arm)
    else:
        _run_eval_only(args)


if __name__ == "__main__":
    main()
