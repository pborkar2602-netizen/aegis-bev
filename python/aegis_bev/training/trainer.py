"""Shared multi-robot DDP trainer for the precision-gated model and the naive-concat ablation.

Both Kaggle kernels (`02_train_ddp_t4x2`, `02b_train_naive_ablation`) are thin wrappers around
`run_training`, guaranteeing the two arms of the ablation use byte-identical data splits,
schedules, losses, evaluation regimes and checkpoint-selection rules. Only `fusion_mode` differs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .eval_suite import evaluate_suite
from .splits import ROBOT_OF_SEQUENCE, split_shards_per_sequence


def _setup_distributed() -> tuple[int, int, torch.device]:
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


def _discover_shards() -> list[Path]:
    root = Path("/kaggle/input")
    return sorted(root.rglob("frame_*.npz")) if root.exists() else []


def _selection_score(val: dict) -> float:
    """Checkpoint selection on the *validation* split only (test split is never looked at)."""
    c = val["clean"]["all"]
    x = val["full_chaos"]["all"]
    return (
        (c["occ_iou"] + x["occ_iou"])
        + 0.5 * (c["trav_macro_f1"] + x["trav_macro_f1"])
        - 0.05 * x["se3_rot_err_deg_mean"]
    )


def run_training(script_path: str, default_fusion_mode: str) -> None:
    from ..export import export_aegis_onnx
    from ..losses import AegisMultiTaskLoss
    from ..models import AegisBevNet, AegisModelConfig, count_parameters
    from ..subt_mrs import PhysicalCorruptionCurriculum, SubtMrsShardDataset
    from ..utils import SmartJobTracker

    parser = argparse.ArgumentParser(description="Train AegisBevNet (multi-robot, DDP, T4 x2).")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--fusion-mode", default=default_fusion_mode, choices=["precision_gated", "naive_concat"])
    parser.add_argument("--max-wall-minutes", type=float, default=600.0)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/aegis_ckpt"))
    args = parser.parse_args()

    # Auto-relaunch via torchrun if 2 GPUs are visible and not already in DDP
    if "RANK" not in os.environ and torch.cuda.device_count() > 1:
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            f"--nproc_per_node={torch.cuda.device_count()}",
            script_path,
            *sys.argv[1:],
        ]
        raise SystemExit(subprocess.call(cmd))

    rank, world_size, device = _setup_distributed()
    is_main = rank == 0

    all_shards = _discover_shards()
    if not all_shards:
        raise FileNotFoundError("No SubT-MRS frame_*.npz shards found under /kaggle/input!")
    split = split_shards_per_sequence(all_shards)
    train_shards = split.train

    cfg = AegisModelConfig(fusion_mode=args.fusion_mode)
    model = AegisBevNet(cfg).to(device)
    weight_hits = list(Path("/kaggle/input").rglob("resnet18_imagenet.pth")) if Path("/kaggle/input").exists() else []
    if weight_hits:
        sd = torch.load(weight_hits[0], map_location="cpu", weights_only=True)
        missing, unexpected = model.cam_backbone.load_state_dict(sd, strict=False)
        if is_main:
            print(f"[PRETRAINED] {weight_hits[0].name} -> cam_backbone (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    if world_size > 1:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    raw_model = model.module if isinstance(model, DDP) else model

    decalib_params = list(raw_model.decalib_head.parameters())
    decalib_ids = {id(p) for p in decalib_params}
    base_params = [p for p in model.parameters() if id(p) not in decalib_ids]
    optimizer = torch.optim.AdamW(
        [{"params": base_params, "lr": args.lr}, {"params": decalib_params, "lr": args.lr * 2.0}],
        weight_decay=1e-4,
    )
    warmup_epochs = min(5, max(1, args.epochs // 10))

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return 0.2 + 0.8 * (ep + 1) / float(warmup_epochs)
        progress = (ep - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    criterion = AegisMultiTaskLoss()
    curriculum = PhysicalCorruptionCurriculum()
    # Pure FP32 training (3.7M params, < 3 GB VRAM): avoids FP16 GradScaler under/overflow on the
    # sparse BEV scatter and SE(3) Lie-algebra gradients. TensorRT quantizes at deployment time.

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "aegis_bev_latest.pt"
    best_ckpt_path = args.out_dir / "aegis_bev_best.pt"
    history_path = args.out_dir / "train_history.json"
    start_epoch = 0
    history: list[dict] = []
    tracker = SmartJobTracker(args.out_dir, total_units=args.epochs, max_wall_minutes=args.max_wall_minutes) if is_main else None

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        for _ in range(start_epoch):
            scheduler.step()
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        if is_main:
            print(f"[SMART-RESUME] Resuming from epoch {start_epoch}/{args.epochs}", flush=True)

    if is_main:
        print(
            f"[Aegis-BEV] mode={args.fusion_mode} world={world_size} device={device} "
            f"params={count_parameters(raw_model):,} split={json.dumps(split.summary())}",
            flush=True,
        )

    t_start = time.perf_counter()
    best_score = max([h["score"] for h in history if "score" in h], default=-1e9)
    stopped_early = False
    for epoch in range(start_epoch, args.epochs):
        if tracker and tracker.should_stop_for_wall_limit():
            print("[SMART-STOP] Approaching max wall-clock limit; saving cleanly.", flush=True)
            stopped_early = True
        if world_size > 1:
            flag = torch.tensor([1 if stopped_early else 0], device=device)
            dist.broadcast(flag, src=0)
            stopped_early = bool(flag.item())
        if stopped_early:
            break

        # Ramp severity to 1.0 by half-schedule, then hold 1.0 to polish under full chaos
        ramp_epochs = max(1, args.epochs // 2)
        severity = min(1.0, 0.25 + 0.75 * ((epoch + 1) / float(ramp_epochs)))
        train_ds = SubtMrsShardDataset(train_shards, max_points=16384, image_hw=(480, 640), curriculum=curriculum, severity=severity)
        sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
        if sampler is not None:
            sampler.set_epoch(epoch)
        loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
            num_workers=2, pin_memory=True, drop_last=True, persistent_workers=False,
        )

        comp_sums: dict[str, float] = {}
        n_steps = 0
        n_skipped = 0
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            preds = model(batch["rgb"], batch["points_xyzi"], batch["point_valid_mask"], batch["T_cam_from_lidar"], batch["K_cam"])
            losses = criterion(preds, batch)
            loss = losses["loss_total"]
            # Non-finite guard must be collective under DDP: every rank must take the same branch.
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
        epoch_rec = {k: round(v / max(n_steps, 1), 5) for k, v in comp_sums.items()}
        epoch_rec.update({"epoch": epoch + 1, "severity": round(severity, 3), "steps": n_steps, "skipped": n_skipped,
                          "lr": optimizer.param_groups[0]["lr"]})

        if is_main:
            print(f"[EPOCH {epoch + 1}/{args.epochs}] loss={epoch_rec.get('loss_total', 0.0):.4f} "
                  f"steps={n_steps} skipped={n_skipped} lr={epoch_rec['lr']:.2e} severity={severity:.2f}", flush=True)
            torch.save(
                {"epoch": epoch + 1, "fusion_mode": args.fusion_mode, "model_state_dict": raw_model.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(), "loss": epoch_rec.get("loss_total", 0.0)},
                ckpt_path,
            )
            if (epoch + 1) % args.val_every == 0 or (epoch + 1) == args.epochs:
                val = evaluate_suite(raw_model, split.val, device, regimes=("clean", "full_chaos"))
                score = _selection_score(val)
                epoch_rec["score"] = round(score, 5)
                epoch_rec["val_clean"] = val["clean"]["all"]
                epoch_rec["val_full_chaos"] = val["full_chaos"]["all"]
                print(
                    f"[VAL @{epoch + 1}] clean_iou={val['clean']['all']['occ_iou']:.4f} "
                    f"chaos_iou={val['full_chaos']['all']['occ_iou']:.4f} "
                    f"chaos_f1={val['full_chaos']['all']['trav_macro_f1']:.4f} "
                    f"chaos_rot={val['full_chaos']['all']['se3_rot_err_deg_mean']:.3f}deg score={score:.4f}",
                    flush=True,
                )
                if score > best_score:
                    best_score = score
                    torch.save({"epoch": epoch + 1, "fusion_mode": args.fusion_mode,
                                "model_state_dict": raw_model.state_dict(), "score": score}, best_ckpt_path)
            history.append(epoch_rec)
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            assert tracker is not None
            tracker.mark_done(completed_units=epoch + 1, last_loss=epoch_rec.get("loss_total", 0.0), severity=round(severity, 2))

    # Tear down DDP collectively *before* the long single-process test evaluation so the idle
    # rank never sits inside a collective long enough to hit the NCCL watchdog timeout.
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    if not is_main:
        return

    best_epoch = None
    if best_ckpt_path.exists():
        best = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(best["model_state_dict"])
        best_epoch = best.get("epoch")
        print(f"[BEST-CKPT] epoch {best_epoch} (val score={best.get('score'):.4f})", flush=True)

    t_eval = time.perf_counter()
    test = evaluate_suite(raw_model, split.test, device)
    print(f"[TEST] full held-out suite evaluated in {time.perf_counter() - t_eval:.1f}s", flush=True)
    onnx_path = export_aegis_onnx(raw_model.cpu(), args.out_dir / "aegis_bev_plugin_v3.onnx", image_hw=(480, 640))
    summary = {
        "fusion_mode": args.fusion_mode,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "split": split.summary(),
        "robots": {s: ROBOT_OF_SEQUENCE.get(s, s) for s in split.test},
        "test": test,
        # Back-compat keys (pooled held-out test set)
        "val_clean": test["clean"]["all"],
        "val_corrupt": test["full_chaos"]["all"],
        "checkpoint": str(best_ckpt_path if best_ckpt_path.exists() else ckpt_path),
        "onnx": str(onnx_path),
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[TEST SUMMARY]", json.dumps(summary, indent=2), flush=True)
