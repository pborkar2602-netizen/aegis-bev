"""Frozen monocular geometry extraction (Depth Anything V2 Small -> edges + 3D normals)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


@dataclass
class CameraGeomFeatures:
    """2D camera geometry maps used for zero-shot 3D outline & surface alignment."""

    inv_depth: torch.Tensor         # (1, 1, H, W) normalized [0, 1] inverse depth
    inv_depth_coarse: torch.Tensor  # (1, 1, H, W) wide smoothed inv_depth (sigma=8)
    inv_depth_mid: torch.Tensor     # (1, 1, H, W) medium smoothed inv_depth (sigma=3)
    inv_depth_fine: torch.Tensor    # (1, 1, H, W) sharp inv_depth (sigma=0.8)
    edge_coarse: torch.Tensor       # (1, 1, H, W) wide attraction funnel
    edge_mid: torch.Tensor          # (1, 1, H, W) medium attraction funnel
    edge_fine: torch.Tensor         # (1, 1, H, W) sharp depth-discontinuity outlines
    normals_cam: torch.Tensor       # (1, 3, H, W) unit surface normals in camera RDF coords
    normal_conf: torch.Tensor       # (1, 1, H, W) confidence weight [0, 1]
    grad_energy: float              # mean normalized RGB gradient energy (0 on blackout)


class DepthAnythingV2Predictor:
    """Lazy-loaded frozen Depth Anything V2 Small predictor."""

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: torch.device | str = "cpu",
    ) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def predict_inv_depth(self, rgb_u8: np.ndarray) -> torch.Tensor:
        """Return `(1, 1, H, W)` normalized inverse depth in `[0, 1]` at input resolution."""
        h, w = rgb_u8.shape[:2]
        pil_img = Image.fromarray(rgb_u8)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model(**inputs).predicted_depth  # (1, h', w')
        pred = F.interpolate(
            out.unsqueeze(1).float(),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        p_min = pred.amin(dim=(-2, -1), keepdim=True)
        p_max = pred.amax(dim=(-2, -1), keepdim=True)
        return ((pred - p_min) / (p_max - p_min + 1e-6)).clamp(0.0, 1.0)


def _gaussian_kernel2d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(math_ceil(2.5 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    g1d = torch.exp(-0.5 * (coords / max(sigma, 1e-3)) ** 2)
    g1d = g1d / g1d.sum()
    g2d = g1d[:, None] * g1d[None, :]
    return g2d.view(1, 1, 2 * radius + 1, 2 * radius + 1)


def math_ceil(x: float) -> int:
    return int(np.ceil(x))


def _blur2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.1:
        return x
    k = _gaussian_kernel2d(sigma, x.device, x.dtype)
    pad = k.shape[-1] // 2
    return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="replicate"), k)


def _sobel_mag(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device, dtype=x.dtype) / 8.0
    ky = kx.t()
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(xp, kx.view(1, 1, 3, 3))
    gy = F.conv2d(xp, ky.view(1, 1, 3, 3))
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


def extract_camera_geometry(
    rgb_u8: np.ndarray,
    K_cam: np.ndarray,
    device: torch.device | str = "cpu",
    inv_depth_override: torch.Tensor | None = None,
    predictor: DepthAnythingV2Predictor | None = None,
) -> CameraGeomFeatures:
    """Compute depth edges (coarse + fine) and camera-frame 3D surface normals.

    If `rgb_u8` is blackout (near-zero gradient energy), returns zeroed attraction maps
    naturally so alignment sensitivity drops to 0 without ad-hoc flags.
    """
    dev = torch.device(device)
    rgb_t = torch.from_numpy(rgb_u8).to(dev).float() / 255.0  # (H, W, 3)
    lum = (0.299 * rgb_t[..., 0] + 0.587 * rgb_t[..., 1] + 0.114 * rgb_t[..., 2]).unsqueeze(0).unsqueeze(0)
    rgb_grad = _sobel_mag(lum)
    grad_energy = float(rgb_grad.mean().item())

    h, w = rgb_u8.shape[:2]
    if grad_energy < 5e-4:
        zeros_1 = torch.zeros((1, 1, h, w), device=dev, dtype=torch.float32)
        zeros_3 = torch.zeros((1, 3, h, w), device=dev, dtype=torch.float32)
        return CameraGeomFeatures(
            inv_depth=zeros_1,
            inv_depth_coarse=zeros_1,
            inv_depth_mid=zeros_1,
            inv_depth_fine=zeros_1,
            edge_coarse=zeros_1,
            edge_mid=zeros_1,
            edge_fine=zeros_1,
            normals_cam=zeros_3,
            normal_conf=zeros_1,
            grad_energy=grad_energy,
        )

    if inv_depth_override is not None:
        inv_depth = inv_depth_override.to(dev).float()
        if inv_depth.ndim == 2:
            inv_depth = inv_depth.unsqueeze(0).unsqueeze(0)
        elif inv_depth.ndim == 3:
            inv_depth = inv_depth.unsqueeze(1)
    else:
        if predictor is None:
            predictor = DepthAnythingV2Predictor(device=dev)
        inv_depth = predictor.predict_inv_depth(rgb_u8)

    # Combine monocular depth discontinuities with mild RGB structure edges
    d_grad = _sobel_mag(inv_depth)
    d_edge = (d_grad / (d_grad.amax(dim=(-2, -1), keepdim=True) + 1e-6)).pow(0.65)
    r_edge = (rgb_grad / (rgb_grad.amax(dim=(-2, -1), keepdim=True) + 1e-6)).pow(0.75)
    raw_edge = (0.80 * d_edge + 0.20 * r_edge).clamp(0.0, 1.0)

    edge_fine = _blur2d(raw_edge, 1.6)
    edge_fine = edge_fine / (edge_fine.amax(dim=(-2, -1), keepdim=True) + 1e-6)

    edge_mid = _blur2d(raw_edge, 4.0)
    edge_mid = edge_mid / (edge_mid.amax(dim=(-2, -1), keepdim=True) + 1e-6)
    edge_wide = _blur2d(raw_edge, 8.0)
    edge_wide = edge_wide / (edge_wide.amax(dim=(-2, -1), keepdim=True) + 1e-6)
    edge_coarse = (0.55 * edge_wide + 0.30 * edge_mid + 0.15 * edge_fine).clamp(0.0, 1.0)

    # Backproject smooth inverse depth to relative 3D points and compute normals in camera RDF
    depth_rel = 1.0 / (inv_depth + 0.08)
    depth_smooth = _blur2d(depth_rel, 1.2)[0, 0]  # (H, W)
    fx, fy = float(K_cam[0, 0]), float(K_cam[1, 1])
    cx, cy = float(K_cam[0, 2]), float(K_cam[1, 2])
    ys, xs = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.float32),
        torch.arange(w, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    X = (xs - cx) / max(fx, 1e-3) * depth_smooth
    Y = (ys - cy) / max(fy, 1e-3) * depth_smooth
    Z = depth_smooth
    pts3d = torch.stack([X, Y, Z], dim=0)  # (3, H, W)

    dx = F.pad(pts3d[:, :, 1:] - pts3d[:, :, :-1], (0, 1, 0, 0), mode="replicate")
    dy = F.pad(pts3d[:, 1:, :] - pts3d[:, :-1, :], (0, 0, 0, 1), mode="replicate")
    normals = torch.cross(dy, dx, dim=0)  # points roughly toward camera (-Z)
    norm_len = normals.norm(dim=0, keepdim=True).clamp_min(1e-6)
    normals = normals / norm_len
    # Ensure consistent sign facing camera (-Z)
    flip = torch.where(normals[2:3] > 0, -1.0, 1.0)
    normals = (normals * flip).unsqueeze(0)  # (1, 3, H, W)

    # Suppress normals right on sharp depth jumps or sky (top 10% low inv_depth)
    normal_conf = ((1.0 - d_edge) * (inv_depth > 0.05).float()).clamp(0.0, 1.0)

    inv_depth_coarse = _blur2d(inv_depth, 8.0)
    inv_depth_mid = _blur2d(inv_depth, 3.0)
    inv_depth_fine = _blur2d(inv_depth, 0.8)

    return CameraGeomFeatures(
        inv_depth=inv_depth,
        inv_depth_coarse=inv_depth_coarse,
        inv_depth_mid=inv_depth_mid,
        inv_depth_fine=inv_depth_fine,
        edge_coarse=edge_coarse,
        edge_mid=edge_mid,
        edge_fine=edge_fine,
        normals_cam=normals,
        normal_conf=normal_conf,
        grad_energy=grad_energy,
    )
