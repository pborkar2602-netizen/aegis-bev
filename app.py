"""Hugging Face Spaces Gradio app for live Aegis-BEV v2 inference & SE(3) Fisher-gate testing."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from aegis_bev.ekf_se3 import AegisBevV2Net, SE3LieGroupEKF
from aegis_bev.ekf_se3.lie_ekf import compute_visual_grad_energy
from aegis_bev.math_se3 import canonical_cam_rdf_from_lidar_flu
from aegis_bev.models import AegisModelConfig
from aegis_bev.subt_mrs.corruptions import PhysicalCorruptionCurriculum


DEFAULT_CKPT = REPO_ROOT / "outputs" / "phase2_v6" / "phase2_out" / "ekf_gated" / "ekf_gated_best.pt"
CKPT_CANDIDATES = [
    REPO_ROOT / "weights" / "ekf_gated_best.pt",
    REPO_ROOT / "ekf_gated_best.pt",
    DEFAULT_CKPT,
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model() -> tuple[AegisBevV2Net, str]:
    cfg = AegisModelConfig(fusion_mode="precision_gated", pretrained_backbone=False)
    model = AegisBevV2Net("ekf_gated", cfg).to(DEVICE).eval()
    ckpt_path = next((p for p in CKPT_CANDIDATES if p.exists()), None)
    if ckpt_path is not None:
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        return model, f"Loaded {ckpt_path.name} (epoch {ck.get('epoch', '?')})"
    return model, "Warning: checkpoint not found locally; running randomly initialized weights"


MODEL, CKPT_STATUS = _load_model()


def _synthetic_tunnel_scan(num_points: int = 8192) -> tuple[np.ndarray, torch.Tensor]:
    rng = np.random.default_rng(7)
    x = rng.uniform(1.5, 22.0, num_points).astype(np.float32)
    side = rng.choice([-1.0, 1.0], size=num_points).astype(np.float32)
    is_wall = rng.random(num_points) > 0.55
    y = np.where(is_wall, side * rng.uniform(1.5, 1.9, num_points), rng.uniform(-1.4, 1.4, num_points)).astype(np.float32)
    z = np.where(is_wall, rng.uniform(-0.8, 1.4, num_points), rng.uniform(-0.85, -0.72, num_points)).astype(np.float32)
    inten = rng.uniform(0.1, 0.9, num_points).astype(np.float32)
    pts = np.stack([x, y, z, inten], axis=-1)

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    ys, xs = np.mgrid[0:480, 0:640]
    ribs = ((np.sin(xs * 0.08) * np.cos(ys * 0.05)) * 28.0 + 70.0).clip(0, 255)
    img[:, :, 0] = ribs.astype(np.uint8)
    img[:, :, 1] = (ribs * 1.1).clip(0, 255).astype(np.uint8)
    img[:, :, 2] = (ribs * 1.25).clip(0, 255).astype(np.uint8)
    img[260:, :, :] = np.clip(img[260:, :, :].astype(np.int32) + ((ys[260:, :, None] % 16 < 3) * 45), 0, 255).astype(np.uint8)
    return img, torch.from_numpy(pts)


def run_aegis_demo(
    rgb_img: np.ndarray | None,
    knock_rot_deg: float,
    knock_trans_cm: float,
    smoke_optical_depth: float,
    kill_camera: bool,
) -> tuple[Image.Image, dict]:
    sample_img, pts = _synthetic_tunnel_scan()
    arr = sample_img if rgb_img is None else rgb_img
    pil = Image.fromarray(arr.astype(np.uint8)).convert("RGB").resize((640, 480), Image.BILINEAR)
    rgb = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1)

    if kill_camera:
        rgb.zero_()
    elif smoke_optical_depth > 0.05:
        rgb = PhysicalCorruptionCurriculum.apply_mie_smoke_plume(
            rgb, generator=torch.Generator().manual_seed(13), optical_depth_peak=float(smoke_optical_depth)
        )

    T_gt = canonical_cam_rdf_from_lidar_flu().matrix
    xi_err = torch.tensor(
        [
            float(knock_trans_cm) / 100.0,
            0.0,
            0.0,
            0.0,
            math.radians(float(knock_rot_deg) * 0.6),
            math.radians(float(knock_rot_deg) * 0.8),
        ],
        dtype=torch.float32,
    )
    T_pert, _ = PhysicalCorruptionCurriculum.inject_extrinsic_knock(T_gt, explicit_twist_rad_m=xi_err)
    K_cam = torch.tensor([[550.0, 0.0, 320.0], [0.0, 550.0, 240.0], [0.0, 0.0, 1.0]], dtype=torch.float32)

    pts_pad = torch.zeros((1, 16384, 4), dtype=torch.float32)
    mask = torch.zeros((1, 16384), dtype=torch.bool)
    pts_pad[0, : pts.shape[0]] = pts
    mask[0, : pts.shape[0]] = True

    with torch.no_grad():
        out = MODEL(
            rgb.unsqueeze(0).to(DEVICE),
            pts_pad.to(DEVICE),
            mask.to(DEVICE),
            T_pert.unsqueeze(0).to(DEVICE),
            K_cam.unsqueeze(0).to(DEVICE),
        )

    xi_np = out["pred_xi"][0].cpu().numpy()
    lv_np = out["pred_xi_log_var"][0].cpu().numpy()
    g_vis = compute_visual_grad_energy(rgb.numpy())
    ekf = SE3LieGroupEKF(T_pert.numpy().astype(np.float64))
    step_info = ekf.step(xi_np, lv_np, visual_grad_energy=g_vis)

    occ = torch.sigmoid(out["occupancy_logits"][0, 0]).cpu().numpy()
    trav = torch.argmax(out["traversability_logits"][0], dim=0).cpu().numpy()
    trust = out["cam_trust_weight"][0, 0].cpu().numpy()

    # Render side-by-side 256x256 Occupancy | Traversability | Camera Trust strip
    occ_rgb = np.stack([occ * 255, occ * 180, occ * 60], axis=-1).astype(np.uint8)
    trav_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    trav_rgb[trav == 0] = [40, 190, 120]
    trav_rgb[trav == 1] = [240, 180, 40]
    trav_rgb[trav == 2] = [235, 75, 75]
    trust_rgb = np.stack([trust * 50, trust * 190, trust * 255], axis=-1).astype(np.uint8)
    strip = np.concatenate([occ_rgb, trav_rgb, trust_rgb], axis=1)

    telemetry = {
        "checkpoint": CKPT_STATUS,
        "visual_grad_energy_g_vis": round(g_vis, 5),
        "blackout_gated": bool(step_info["blackout_gated"]),
        "autonomous_chi2_shock": bool(step_info["shock"]),
        "mahalanobis_sq": round(float(step_info["mahalanobis_sq"]), 3),
        "pred_xi_trans_cm": [round(float(v) * 100.0, 3) for v in xi_np[:3]],
        "pred_xi_rot_deg": [round(math.degrees(float(v)), 3) for v in xi_np[3:]],
        "kalman_gain_diag": [round(float(v), 4) for v in step_info["K_diag"]],
    }
    return Image.fromarray(strip), telemetry


def launch() -> None:
    import gradio as gr

    demo = gr.Interface(
        fn=run_aegis_demo,
        inputs=[
            gr.Image(label="Optional RGB Input (leave blank for synthetic SubT tunnel)", type="numpy"),
            gr.Slider(0.0, 5.0, value=3.0, step=0.5, label="Inject Extrinsic Knock Rotation (deg)"),
            gr.Slider(0.0, 10.0, value=5.0, step=1.0, label="Inject Extrinsic Knock Translation (cm)"),
            gr.Slider(0.0, 4.0, value=0.0, step=0.2, label="Mie Smoke Optical Depth"),
            gr.Checkbox(value=False, label="Kill Camera (Total Blackout -> Fisher Gate K=0)"),
        ],
        outputs=[
            gr.Image(label="BEV Output: Occupancy | Traversability | Camera Trust Weight"),
            gr.JSON(label="Live 6-DoF Lie-Group EKF & Observability Telemetry"),
        ],
        title="Aegis-BEV v2: Self-Calibrating 3D BEV Perception & Lie-Group EKF",
        description="Test real Aegis-BEV v2 inference under extrinsic knocks, Mie smoke, and total camera blackout.",
    )
    demo.launch()


if __name__ == "__main__":
    launch()
