"""Phase 2 Breakthrough Mega-Job: 6-DoF Observability-Gated Lie-Group SE(3) EKF Suite.

Runs cleanly inside GPU Slot 2 in isolated subprocesses:
  1. Arm A (`ekf_gated`): 60-epoch T4 x2 DDP training predicting twist + per-DoF log-variance
     under heteroscedastic beta-NLL on se(3) and blackout-independent knocks.
  2. Arm B (`ungated_lccnet`): byte-identical 60-epoch matched ungated regression baseline.
  3. Evaluation (`eval_only`): ONNX export (`aegis_bev_v2_ekf.onnx`), 5-regime held-out test
     suite on both arms, and 4-scenario closed-loop Lie-group EKF vs. Ungated rollouts.

Supports `--smoke-test` for full local CPU end-to-end execution before pushing to Kaggle.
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
            rng = np.random.default_rng(1000 * s_idx + i)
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


def _train_arm(args: argparse.Namespace, mode: str) -> None:
    import random
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, DistributedSampler

    from aegis_bev.ekf_se3 import AegisBevV2Net, AegisV2Loss, EKFCorruptionCurriculum
    from aegis_bev.models import AegisModelConfig, count_parameters
    from aegis_bev.subt_mrs import SubtMrsShardDataset
    from aegis_bev.training import evaluate_suite, split_shards_per_sequence
    from aegis_bev.utils import SmartJobTracker

    rank, world_size, device = _setup_distributed()
    seed = int(getattr(args, "seed", 0)) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    is_main = rank == 0
    shards = _discover_shards(args.shards_dir)
    split = split_shards_per_sequence(shards)
    train_shards = split.train
    image_hw = (args.image_h, args.image_w)

    cfg = AegisModelConfig(
        fusion_mode="precision_gated" if mode == "ekf_gated" else "naive_concat",
        pretrained_backbone=False,
    )
    model = AegisBevV2Net(mode=mode, cfg=cfg).to(device)

    weight_hits = list(Path("/kaggle/input").rglob("resnet18_imagenet.pth")) if Path("/kaggle/input").exists() else []
    if weight_hits and not args.no_pretrained:
        sd = torch.load(weight_hits[0], map_location="cpu", weights_only=True)
        missing, unexpected = model.cam_backbone.load_state_dict(sd, strict=False)
        if is_main:
            print(f"[{mode}] Loaded {weight_hits[0].name} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    if world_size > 1:
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=(mode != "ekf_gated"),
        )
    raw_model = model.module if isinstance(model, DDP) else model

    se3_params = list(raw_model.se3_head.parameters())
    se3_ids = {id(p) for p in se3_params}
    base_params = [p for p in model.parameters() if id(p) not in se3_ids]
    optimizer = torch.optim.AdamW(
        [{"params": base_params, "lr": args.lr}, {"params": se3_params, "lr": args.lr * 2.0}],
        weight_decay=1e-4,
    )
    warmup = min(5, max(1, args.epochs // 10))

    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return 0.2 + 0.8 * (ep + 1) / float(warmup)
        prog = (ep - warmup) / float(max(1, args.epochs - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    criterion = AegisV2Loss(mode=mode)
    curriculum = EKFCorruptionCurriculum()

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
            print(f"[{mode} EP {epoch + 1}/{args.epochs}] loss={rec.get('loss_total', 0.0):.4f} nll={rec.get('loss_se3_nll', 0.0):.4f} skipped={n_skipped}", flush=True)
            torch.save({"epoch": epoch + 1, "mode": mode, "model_state_dict": raw_model.state_dict(), "optimizer_state_dict": optimizer.state_dict()}, latest_ckpt)
            if (epoch + 1) % args.val_every == 0 or (epoch + 1) == args.epochs:
                val = evaluate_suite(
                    raw_model, split.val, device, regimes=("clean", "full_chaos"),
                    image_hw=image_hw, batch_size=min(args.batch_size, 4), num_workers=args.num_workers,
                )
                c, x = val["clean"]["all"], val["full_chaos"]["all"]
                score = (c["occ_iou"] + x["occ_iou"]) + 0.5 * (c["trav_macro_f1"] + x["trav_macro_f1"]) - 0.15 * x["se3_rot_err_deg_mean"]
                rec["score"] = round(score, 5)
                rec["val_clean_iou"] = c["occ_iou"]
                rec["val_chaos_rot_deg"] = x["se3_rot_err_deg_mean"]
                print(f"[{mode} VAL @{epoch + 1}] clean_iou={c['occ_iou']:.4f} chaos_iou={x['occ_iou']:.4f} chaos_rot={x['se3_rot_err_deg_mean']:.3f}deg score={score:.4f}", flush=True)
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
    from aegis_bev.ekf_se3 import AegisBevV2Net
    from aegis_bev.models import AegisModelConfig

    cfg = AegisModelConfig(fusion_mode="precision_gated" if mode == "ekf_gated" else "naive_concat", pretrained_backbone=False)
    model = AegisBevV2Net(mode=mode, cfg=cfg).to(device)
    ckpt = arm_dir / f"{mode}_best.pt"
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck.get("epoch")


def _run_eval_only(args: argparse.Namespace) -> None:
    import onnx
    import torch
    from aegis_bev.ekf_se3 import export_aegis_v2_onnx, run_closed_loop_benchmark
    from aegis_bev.training import ROBOT_OF_SEQUENCE, evaluate_suite, split_shards_per_sequence

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    shards = _discover_shards(args.shards_dir)
    split = split_shards_per_sequence(shards)
    image_hw = (args.image_h, args.image_w)

    ekf_model, ekf_ep = _load_best("ekf_gated", args.out_dir / "ekf_gated", device)
    ung_model, ung_ep = _load_best("ungated_lccnet", args.out_dir / "ungated_lccnet", device)

    stage_status: dict[str, str] = {}
    onnx_ok = False
    onnx_path = args.out_dir / "aegis_bev_v2_ekf.onnx"
    try:
        export_aegis_v2_onnx(ekf_model.cpu(), onnx_path, image_hw=image_hw)
        ekf_model.to(device)
        proto = onnx.load(str(onnx_path))
        has_plugin = any(n.op_type == "BevScatterPluginV3" for n in proto.graph.node)
        out_names = [o.name for o in proto.graph.output]
        onnx_ok = has_plugin and ("pred_xi_log_var" in out_names)
        stage_status["onnx_export"] = f"ok (outputs={out_names})"
    except Exception as exc:
        ekf_model.to(device)
        stage_status["onnx_export"] = f"error: {exc!r}"

    closed_loop: dict = {}
    try:
        closed_loop = run_closed_loop_benchmark(
            ekf_model, ung_model, split.test, device, args.out_dir,
            num_steps=args.closed_loop_steps, num_trials_per_robot=args.trials_per_robot, image_hw=image_hw,
        )
        stage_status["closed_loop"] = "ok"
    except Exception as exc:
        stage_status["closed_loop"] = f"error: {exc!r}"

    test_ekf: dict = {}
    test_ung: dict = {}
    try:
        test_ekf = evaluate_suite(
            ekf_model, split.test, device, image_hw=image_hw, batch_size=min(args.batch_size, 4), num_workers=args.num_workers
        )
        test_ung = evaluate_suite(
            ung_model, split.test, device, image_hw=image_hw, batch_size=min(args.batch_size, 4), num_workers=args.num_workers
        )
        stage_status["five_regime_suite"] = "ok"
    except Exception as exc:
        stage_status["five_regime_suite"] = f"error: {exc!r}"

    summary = {
        "split": split.summary(),
        "robots": {s: ROBOT_OF_SEQUENCE.get(s, s) for s in split.test},
        "ekf_gated_best_epoch": ekf_ep,
        "ungated_lccnet_best_epoch": ung_ep,
        "onnx_exported": onnx_ok,
        "closed_loop_ekf_vs_ungated": closed_loop,
        "test_ekf_gated": test_ekf,
        "test_ungated_lccnet": test_ung,
        "stage_status": stage_status,
    }
    (args.out_dir / "phase2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "stage_status.json").write_text(json.dumps(stage_status, indent=2), encoding="utf-8")
    print("[PHASE2 SUMMARY]", json.dumps(stage_status, indent=2), flush=True)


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
        raise RuntimeError(f"Phase 2 arm '{arm}' failed with exit code {proc.returncode}")


def main() -> None:
    _ensure_pkg()
    parser = argparse.ArgumentParser(description="Phase 2: 6-DoF Lie-Group SE(3) EKF Suite.")
    parser.add_argument("--arm", default="orchestrate", choices=["orchestrate", "ekf_gated", "ungated_lccnet", "eval_only"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--max-wall-minutes", type=float, default=260.0)
    parser.add_argument("--image-h", type=int, default=480)
    parser.add_argument("--image-w", type=int, default=640)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--closed-loop-steps", type=int, default=30)
    parser.add_argument("--trials-per-robot", type=int, default=6)
    parser.add_argument("--shards-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/phase2_out"))
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--reuse-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test and args.arm == "orchestrate":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        smoke_shards = _write_synthetic_smoke_shards(args.out_dir / "_smoke_shards", per_seq=40, image_hw=(128, 160))
        args.shards_dir = smoke_shards
        args.epochs = 1
        args.batch_size = 2
        args.val_every = 1
        args.image_h = 128
        args.image_w = 160
        args.num_workers = 0
        args.closed_loop_steps = 4
        args.trials_per_robot = 1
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
            "--closed-loop-steps", str(args.closed_loop_steps),
            "--trials-per-robot", str(args.trials_per_robot),
            "--out-dir", str(args.out_dir),
        ]
        if args.shards_dir is not None:
            fwd += ["--shards-dir", str(args.shards_dir)]
        if args.no_pretrained:
            fwd.append("--no-pretrained")
        fwd += ["--seed", str(args.seed)]

        script = os.path.abspath(__file__)
        for arm_name in ("ekf_gated", "ungated_lccnet"):
            pretrained_arm = None
            if args.reuse_pretrained and (not args.smoke_test) and Path("/kaggle/input").exists():
                hits = list(Path("/kaggle/input").rglob(f"{arm_name}_best.pt"))
                if hits:
                    pretrained_arm = hits[0]
            if pretrained_arm is not None:
                import shutil

                arm_dst = args.out_dir / arm_name / f"{arm_name}_best.pt"
                arm_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pretrained_arm, arm_dst)
                print(f"[ORCHESTRATOR] Reusing pre-trained {pretrained_arm} -> {arm_dst}", flush=True)
            else:
                _run_subprocess_arm(script, arm_name, fwd, use_ddp=True)
        _run_subprocess_arm(script, "eval_only", fwd, use_ddp=False)
        elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
        (args.out_dir / "orchestrator_done.json").write_text(
            json.dumps({"elapsed_minutes": elapsed_min, "status": "complete"}, indent=2), encoding="utf-8"
        )
        print(f"[ORCHESTRATOR] Phase 2 complete in {elapsed_min} min", flush=True)
    elif args.arm in ("ekf_gated", "ungated_lccnet"):
        _train_arm(args, args.arm)
    else:
        _run_eval_only(args)


if __name__ == "__main__":
    main()
