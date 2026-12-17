"""Sub-pixel Stage 2 SE(3) pose refinement against a live 3D Gaussian Splatting map."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

from ..math_se3 import se3_exp
from .gaussian_map import GaussianMap, render_gaussians


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    """Compute PSNR (dB) between `(3, H, W)` tensors in `[0, 1]`."""
    diff2 = (pred - target).pow(2)
    if mask is not None:
        m = mask.expand_as(diff2)
        mse = float((diff2 * m).sum().item() / m.sum().clamp_min(1.0).item())
    else:
        mse = float(diff2.mean().item())
    if mse < 1e-10:
        return 50.0
    return float(10.0 * torch.log10(torch.tensor(1.0 / mse)).item())


def compute_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute lightweight window SSIM between `(3, H, W)` tensors in `[0, 1]`."""
    p = pred.unsqueeze(0)
    t = target.unsqueeze(0)
    mu_p = F.avg_pool2d(p, 5, stride=1, padding=2)
    mu_t = F.avg_pool2d(t, 5, stride=1, padding=2)
    sig_p = F.avg_pool2d(p * p, 5, stride=1, padding=2) - mu_p * mu_p
    sig_t = F.avg_pool2d(t * t, 5, stride=1, padding=2) - mu_t * mu_t
    sig_pt = F.avg_pool2d(p * t, 5, stride=1, padding=2) - mu_p * mu_t
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu_p * mu_t + c1) * (2 * sig_pt + c2)) / (
        (mu_p * mu_p + mu_t * mu_t + c1) * (sig_p + sig_t + c2)
    )
    return float(ssim_map.mean().clamp(0.0, 1.0).item())


@dataclass
class SplatRefineResult:
    """Result of Stage 2 differentiable 3DGS pose locking."""

    T_locked: torch.Tensor
    psnr_before: float
    psnr_after: float
    ssim_before: float
    ssim_after: float


def photometric_gate_select(
    gmap: GaussianMap,
    rgb_target_u8,
    K_t: torch.Tensor,
    T_knock: torch.Tensor,
    T_stage1: torch.Tensor,
    render_hw: tuple[int, int] = (96, 192),
    max_gaussians_render: int = 4500,
) -> tuple[torch.Tensor, bool]:
    """Accept Stage 1's jump only if it improves or preserves 3DGS photometric consistency."""
    dev = gmap.xyz.device
    oh, ow = rgb_target_u8.shape[:2]
    tgt_full = torch.from_numpy(rgb_target_u8).to(dev).float().permute(2, 0, 1) / 255.0
    tgt = F.interpolate(tgt_full.unsqueeze(0), size=render_hw, mode="bilinear", align_corners=False)[0]
    with torch.no_grad():
        rk, _, ak = render_gaussians(gmap, K_t, T_knock, render_hw, (oh, ow), max_gaussians_render=max_gaussians_render)
        rs, _, as_ = render_gaussians(gmap, K_t, T_stage1, render_hw, (oh, ow), max_gaussians_render=max_gaussians_render)
        mk = (ak > 0.25).float()
        ms = (as_ > 0.25).float()
        if float(ms.mean().item()) < 0.10:
            return T_knock, False
        ek = float(((rk - tgt).abs() * mk).sum().item() / mk.sum().clamp_min(1.0).item())
        es = float(((rs - tgt).abs() * ms).sum().item() / ms.sum().clamp_min(1.0).item())
        if es <= ek * 1.03:
            return T_stage1, True
        return T_knock, False


class SplatPoseRefiner:
    """Refines Stage 1 SE(3) pose to sub-pixel sharpness using differentiable 3DGS rendering."""

    def __init__(
        self,
        steps: int = 25,
        lr: float = 0.015,
        render_hw: tuple[int, int] = (96, 192),
        max_gaussians_render: int = 4500,
    ) -> None:
        self.steps = int(steps)
        self.lr = float(lr)
        self.render_hw = render_hw
        self.max_gaussians_render = int(max_gaussians_render)

    def refine(
        self,
        gmap: GaussianMap,
        rgb_target_u8,
        K_cam: torch.Tensor,
        T_init: torch.Tensor,
        grad_energy: float,
        grad_thresh: float = 5e-4,
    ) -> SplatRefineResult:
        """Optimize SE(3) pose against `gmap` RGB render; locks at 0 drift on blackout."""
        dev = gmap.xyz.device
        oh, ow = rgb_target_u8.shape[:2]
        tgt_full = torch.from_numpy(rgb_target_u8).to(dev).float().permute(2, 0, 1) / 255.0
        tgt = F.interpolate(tgt_full.unsqueeze(0), size=self.render_hw, mode="bilinear", align_corners=False)[0]
        K_t = K_cam.to(dev).float()
        T_in = T_init.to(dev).float()

        with torch.no_grad():
            rgb0, _, alp0 = render_gaussians(
                gmap, K_t, T_in, self.render_hw, (oh, ow), max_gaussians_render=self.max_gaussians_render
            )
            mask0 = (alp0 > 0.25).float()
            psnr_bef = compute_psnr(rgb0, tgt, mask0) if float(mask0.sum().item()) >= 32.0 else 0.0
            ssim_bef = compute_ssim(rgb0 * mask0, tgt * mask0)

        if grad_energy < grad_thresh or gmap.xyz.shape[0] < 32:
            return SplatRefineResult(
                T_locked=T_in.clone(),
                psnr_before=psnr_bef,
                psnr_after=psnr_bef,
                ssim_before=ssim_bef,
                ssim_after=ssim_bef,
            )

        xi_raw = torch.zeros(6, device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([xi_raw], lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.steps, eta_min=self.lr * 0.1)
        scale = torch.tensor([0.35, 0.35, 0.35, 0.20, 0.20, 0.20], device=dev, dtype=torch.float32)

        best_loss = float("inf")
        best_xi = torch.zeros(6, device=dev, dtype=torch.float32)

        for _ in range(self.steps):
            opt.zero_grad(set_to_none=True)
            T_cur = se3_exp((xi_raw * scale).unsqueeze(0))[0] @ T_in
            rgb_r, _, alp_r = render_gaussians(
                gmap, K_t, T_cur, self.render_hw, (oh, ow), max_gaussians_render=self.max_gaussians_render
            )
            m = (alp_r > 0.25).float()
            l1 = ((rgb_r - tgt).abs() * m).sum() / m.sum().clamp_min(1.0)
            # Keep Gaussian coverage high on valid pixels
            loss = l1 + 0.05 * (1.0 - m.mean())
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                v = float(loss.item())
                if v < best_loss:
                    best_loss = v
                    best_xi = (xi_raw * scale).detach().clone()

        with torch.no_grad():
            T_locked = (se3_exp(best_xi.unsqueeze(0))[0] @ T_in).detach()
            rgb1, _, alp1 = render_gaussians(
                gmap, K_t, T_locked, self.render_hw, (oh, ow), max_gaussians_render=self.max_gaussians_render
            )
            mask1 = (alp1 > 0.25).float()
            psnr_aft = compute_psnr(rgb1, tgt, mask1) if float(mask1.sum().item()) >= 32.0 else 0.0
            ssim_aft = compute_ssim(rgb1 * mask1, tgt * mask1)

        return SplatRefineResult(
            T_locked=T_locked,
            psnr_before=psnr_bef,
            psnr_after=psnr_aft,
            ssim_before=ssim_bef,
            ssim_after=ssim_aft,
        )
