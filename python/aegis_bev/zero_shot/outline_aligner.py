"""Zero-shot coarse-to-fine SE(3) inverse-depth NCC + edge aligner with per-knob sensitivity."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

from ..math_se3 import se3_exp, se3_log
from .lidar_geom import LidarGeomFeatures
from .monocular_geom import CameraGeomFeatures


@dataclass
class AlignResult:
    """Output of zero-shot SE(3) alignment."""

    T_healed: torch.Tensor           # (4, 4) float32 estimated T_cam_from_lidar
    xi_correction: torch.Tensor      # (6,) [tx, ty, tz, rx, ry, rz] applied to T_init
    knob_sensitivity: torch.Tensor   # (6,) diagonal curvature of objective per knob
    hessian_6x6: torch.Tensor        # (6, 6) J^T W J local observability matrix
    eigvals: torch.Tensor            # (6,) ascending eigenvalues of hessian_6x6
    condition_number: float          # eigvals[-1] / (eigvals[0] + 1e-9)
    locked_axes: list[str]           # knobs automatically locked (low curvature / blackout)
    coarse_score: float
    fine_score: float


KNOB_NAMES = ["tx", "ty", "tz", "rx", "ry", "rz"]


class ZeroShotOutlineAligner:
    """Coarse-to-fine SE(3) aligner matching LiDAR 1/z & edges to DepthAnythingV2 inv_depth."""

    def __init__(
        self,
        coarse_rot_deg: float = 16.0,
        coarse_trans_m: float = 0.50,
        coarse_samples: int = 384,
        fine_steps: int = 35,
        fine_lr: float = 0.025,
        normal_weight: float = 0.0,
        edge_bonus: float = 0.12,
    ) -> None:
        self.coarse_rot_deg = float(coarse_rot_deg)
        self.coarse_trans_m = float(coarse_trans_m)
        self.coarse_samples = int(coarse_samples)
        self.fine_steps = int(fine_steps)
        self.fine_lr = float(fine_lr)
        self.normal_weight = float(normal_weight)
        self.edge_bonus = float(edge_bonus)

    @staticmethod
    def _project_and_score_batch(
        pts: torch.Tensor,          # (N, 3)
        edge_w: torch.Tensor,       # (N,)
        T_batch: torch.Tensor,      # (B, 4, 4)
        K_cam: torch.Tensor,        # (3, 3)
        inv_depth_map: torch.Tensor,# (1, 1, H, W)
        img_hw: tuple[int, int],
    ) -> torch.Tensor:
        """Vectorized batched NCC scoring of B candidate SE(3) poses against `inv_depth_map`."""
        B = T_batch.shape[0]
        h, w = img_hw
        R = T_batch[:, :3, :3]
        t = T_batch[:, :3, 3]
        pc = torch.einsum("bij,nj->bni", R, pts) + t[:, None, :]  # (B, N, 3)
        z = pc[..., 2]
        u = K_cam[0, 0] * (pc[..., 0] / z.clamp_min(0.2)) + K_cam[0, 2]
        v = K_cam[1, 1] * (pc[..., 1] / z.clamp_min(0.2)) + K_cam[1, 2]

        in_fov = (z > 0.5) & (u >= 1.0) & (u <= w - 2.0) & (v >= 1.0) & (v <= 0.85 * h)
        gx = (u / max(w - 1, 1)) * 2.0 - 1.0
        gy = (v / max(h - 1, 1)) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)  # (B, N, 1, 2)

        d_cam = F.grid_sample(
            inv_depth_map.expand(B, -1, -1, -1),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(1).squeeze(-1)  # (B, N)

        d_lid = 1.0 / z.clamp_min(0.5)
        w_pts = (1.0 + 2.0 * edge_w.unsqueeze(0)) * in_fov.float()
        w_sum = w_pts.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mx = (w_pts * d_lid).sum(dim=-1, keepdim=True) / w_sum
        my = (w_pts * d_cam).sum(dim=-1, keepdim=True) / w_sum
        dx = d_lid - mx
        dy = d_cam - my
        cov = (w_pts * dx * dy).sum(dim=-1)
        vx = (w_pts * dx * dx).sum(dim=-1).clamp_min(1e-8)
        vy = (w_pts * dy * dy).sum(dim=-1).clamp_min(1e-8)
        ncc = cov / torch.sqrt(vx * vy)
        cov_ratio = in_fov.float().mean(dim=-1).clamp_min(0.05)
        return ncc * torch.sqrt(cov_ratio)

    def _compute_loss(
        self,
        xi: torch.Tensor,            # (6,)
        T_base: torch.Tensor,        # (4, 4)
        lidar: LidarGeomFeatures,
        cam: CameraGeomFeatures,
        K_cam: torch.Tensor,
        img_hw: tuple[int, int],
        inv_d_map: torch.Tensor | None = None,
        edge_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable scale-invariant inverse-depth NCC + soft edge alignment loss."""
        T_cur = se3_exp(xi.unsqueeze(0))[0] @ T_base
        R = T_cur[:3, :3]
        t = T_cur[:3, 3]
        h, w = img_hw
        pc = lidar.points_xyz @ R.t() + t.unsqueeze(0)  # (N, 3)
        z = pc[:, 2]
        u = K_cam[0, 0] * (pc[:, 0] / z.clamp_min(0.2)) + K_cam[0, 2]
        v = K_cam[1, 1] * (pc[:, 1] / z.clamp_min(0.2)) + K_cam[1, 2]
        in_fov = (z > 0.5) & (u >= 1.0) & (u <= w - 2.0) & (v >= 1.0) & (v <= 0.85 * h)

        gx = (u / max(w - 1, 1)) * 2.0 - 1.0
        gy = (v / max(h - 1, 1)) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)

        target_d = cam.inv_depth_fine if inv_d_map is None else inv_d_map
        target_e = cam.edge_fine if edge_map is None else edge_map

        d_cam = F.grid_sample(
            target_d, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        ).view(-1)
        e_samp = F.grid_sample(
            target_e, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        ).view(-1)

        mask = in_fov.float()
        d_lid = 1.0 / z.clamp_min(0.5)
        w_pts = (1.0 + 2.0 * lidar.edge_weight) * mask
        w_sum = w_pts.sum().clamp_min(1.0)

        mx = (w_pts * d_lid).sum() / w_sum
        my = (w_pts * d_cam).sum() / w_sum
        dx = d_lid - mx
        dy = d_cam - my
        sx = torch.sqrt(((w_pts * dx * dx).sum() / w_sum).clamp_min(1e-8))
        sy = torch.sqrt(((w_pts * dy * dy).sum() / w_sum).clamp_min(1e-8))
        zx = dx / sx
        zy = dy / sy
        ncc = (w_pts * zx * zy).sum() / w_sum

        ew = lidar.edge_weight * mask
        edge_term = (e_samp * ew).sum() / lidar.edge_weight.sum().clamp_min(1.0)
        # Keep points inside FoV
        fov_keep = mask.mean()

        # Ground/floor-normal alignment prevents symmetric indoor tunnels from rolling
        ground_mask = (lidar.points_xyz[:, 2] < -0.25) & (lidar.normal_valid > 0.5) & in_fov
        ground_loss = torch.zeros((), device=pc.device, dtype=pc.dtype)
        if int(ground_mask.sum().item()) >= 24:
            n_samp = F.grid_sample(
                cam.normals_cam, grid, mode="bilinear", padding_mode="zeros", align_corners=True
            ).view(3, -1).t()
            n_samp = n_samp / torch.linalg.norm(n_samp, dim=-1, keepdim=True).clamp_min(1e-6)
            n_rot = lidar.normals_lidar @ R.t()
            g_cos = (n_rot[ground_mask] * n_samp[ground_mask]).sum(dim=-1).clamp(-1.0, 1.0)
            ground_loss = (1.0 - g_cos).mean()

        loss = (1.0 - ncc) - self.edge_bonus * edge_term + 0.15 * (1.0 - fov_keep) + 0.20 * ground_loss

        # Residual vector for 6x6 Gauss-Newton sensitivity: standardized depth mismatch
        residual = torch.sqrt((w_pts / w_sum).clamp_min(0.0)) * (zx - zy)
        return loss, residual

    def align(
        self,
        lidar: LidarGeomFeatures,
        cam: CameraGeomFeatures,
        K_cam: torch.Tensor,
        T_init: torch.Tensor,
        img_hw: tuple[int, int],
        seed: int = 0,
    ) -> AlignResult:
        """Run zero-shot coarse-to-fine SE(3) alignment + 6-knob sensitivity audit."""
        dev = lidar.points_xyz.device
        K_t = K_cam.to(dev).float()
        T_in = T_init.to(dev).float()

        if cam.grad_energy < 5e-4 or lidar.points_xyz.shape[0] < 32:
            z6 = torch.zeros(6, device=dev, dtype=torch.float32)
            z66 = torch.zeros((6, 6), device=dev, dtype=torch.float32)
            return AlignResult(
                T_healed=T_in.clone(),
                xi_correction=z6,
                knob_sensitivity=z6,
                hessian_6x6=z66,
                eigvals=z6,
                condition_number=1.0,
                locked_axes=list(KNOB_NAMES),
                coarse_score=0.0,
                fine_score=0.0,
            )

        # Stage 1: Structured 3D rotation anchor grid scored by depth NCC (sky-safe)
        anchor_deg = self.coarse_rot_deg * 0.55 if self.coarse_rot_deg > 7.0 else 0.0
        if anchor_deg > 0.5:
            vals = torch.tensor([-anchor_deg, 0.0, anchor_deg], device=dev, dtype=torch.float32) * (math.pi / 180.0)
            rx, ry, rz = torch.meshgrid(vals, vals, vals, indexing="ij")
            xi_rot = torch.stack([rx.reshape(-1), ry.reshape(-1), rz.reshape(-1)], dim=-1)
            xi_grid = torch.cat([torch.zeros((xi_rot.shape[0], 3), device=dev), xi_rot], dim=-1)
            with torch.no_grad():
                T_cands = se3_exp(xi_grid) @ T_in.unsqueeze(0)
                scores = self._project_and_score_batch(
                    lidar.points_xyz, lidar.edge_weight, T_cands, K_t, cam.inv_depth_coarse, img_hw
                )
                best_idx = int(torch.argmax(scores).item())
                coarse_score = float(scores[best_idx].item())
                T_base = T_cands[best_idx].detach()
        else:
            coarse_score = 0.0
            T_base = T_in.detach()

        # Stage 2: Two-phase decoupled pyramid:
        # Phase A (coarse & mid): lock rotation via Depth-NCC while keeping translation tight
        # Phase B (fine): joint 6-DoF refinement with edge attraction + gentle trans damping
        stages = [
            (
                cam.inv_depth_coarse,
                cam.edge_coarse,
                max(20, self.fine_steps // 2),
                self.fine_lr * 1.1,
                torch.tensor([0.08, 0.08, 0.08, 0.45, 0.45, 0.45], device=dev, dtype=torch.float32),
                0.08,
            ),
            (
                cam.inv_depth_mid,
                cam.edge_mid,
                max(20, self.fine_steps // 2),
                self.fine_lr * 0.65,
                torch.tensor([0.12, 0.12, 0.12, 0.35, 0.35, 0.35], device=dev, dtype=torch.float32),
                0.15,
            ),
            (
                cam.inv_depth_fine,
                cam.edge_fine,
                self.fine_steps,
                self.fine_lr * 0.40,
                torch.tensor([0.28, 0.28, 0.28, 0.18, 0.18, 0.18], device=dev, dtype=torch.float32),
                0.35,
            ),
        ]
        T_cur = T_base
        best_loss = float("inf")
        orig_edge_bonus = self.edge_bonus
        for d_map, e_map, n_steps, lr, scale, e_bonus in stages:
            self.edge_bonus = e_bonus
            xi_raw = torch.zeros(6, device=dev, dtype=torch.float32, requires_grad=True)
            opt = torch.optim.Adam([xi_raw], lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)
            stage_best = float("inf")
            stage_xi = torch.zeros(6, device=dev, dtype=torch.float32)
            for _ in range(n_steps):
                opt.zero_grad(set_to_none=True)
                xi_s = xi_raw * scale
                loss, _ = self._compute_loss(
                    xi_s, T_cur, lidar, cam, K_t, img_hw, inv_d_map=d_map, edge_map=e_map
                )
                # Mild trust-region penalty on translation drift from T_in
                t_drift = ((T_cur[:3, 3] + xi_s[:3]) - T_in[:3, 3]).pow(2).sum()
                loss = loss + 0.04 * t_drift
                loss.backward()
                opt.step()
                sched.step()
                with torch.no_grad():
                    val = float(loss.item())
                    if val < stage_best:
                        stage_best = val
                        stage_xi = xi_s.detach().clone()
            with torch.no_grad():
                T_cur = (se3_exp(stage_xi.unsqueeze(0))[0] @ T_cur).detach()
                best_loss = stage_best
        self.edge_bonus = orig_edge_bonus

        with torch.no_grad():
            T_healed = T_cur
            T_rel = T_healed @ torch.linalg.inv(T_in)
            xi_total = se3_log(T_rel.unsqueeze(0))[0].detach()

        # Decoupled 3x3 Translation & 3x3 Rotation sensitivity audit (DCReg-style block check)
        eps_vec = [0.02, 0.02, 0.02, 0.005, 0.005, 0.005]
        cols: list[torch.Tensor] = []
        with torch.no_grad():
            z0 = torch.zeros(6, device=dev, dtype=torch.float32)
            for k in range(6):
                dp = z0.clone()
                dm = z0.clone()
                dp[k] = eps_vec[k]
                dm[k] = -eps_vec[k]
                _, rp = self._compute_loss(dp, T_healed, lidar, cam, K_t, img_hw)
                _, rm = self._compute_loss(dm, T_healed, lidar, cam, K_t, img_hw)
                cols.append((rp - rm) / (2.0 * eps_vec[k]))
            J = torch.stack(cols, dim=1)
            H = J.t() @ J
            H_trans = H[:3, :3]
            H_rot = H[3:, 3:]
            eig_t = torch.linalg.eigvalsh(H_trans)
            eig_r = torch.linalg.eigvalsh(H_rot)
            diag = torch.diag(H)
            eigvals = torch.cat([eig_t, eig_r], dim=0)
            cond_t = float((eig_t[-1] / eig_t[0].clamp_min(1e-9)).item())
            cond_r = float((eig_r[-1] / eig_r[0].clamp_min(1e-9)).item())
            cond = max(cond_t, cond_r)
            t_max = diag[:3].max().clamp_min(1e-9)
            r_max = diag[3:].max().clamp_min(1e-9)
            locked: list[str] = []
            for k in range(3):
                if float(diag[k].item()) < 0.15 * float(t_max.item()):
                    locked.append(KNOB_NAMES[k])
            for k in range(3, 6):
                if float(diag[k].item()) < 0.15 * float(r_max.item()):
                    locked.append(KNOB_NAMES[k])

        return AlignResult(
            T_healed=T_healed,
            xi_correction=xi_total,
            knob_sensitivity=diag,
            hessian_6x6=H,
            eigvals=eigvals,
            condition_number=cond,
            locked_axes=locked,
            coarse_score=coarse_score,
            fine_score=-best_loss,
        )
