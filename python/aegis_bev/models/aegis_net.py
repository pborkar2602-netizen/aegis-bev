"""AegisBevNet: < 4.0M-parameter Uncertainty-Gated 3D Camera-LiDAR BEV Network.

Designed for 1:1 TensorRT 10 FP16/INT8 deployment:
- 2D Visual Stream: Truncated ResNet-18 (conv1..layer3, stride 8/16) + 64-ch FPN neck
  predicting spatial feature mean mu_cam and bounded log-variance s_cam in [-6.0, +6.0].
- 3D LiDAR Stream: PointPillars-Tiny per-point MLP + dynamic pillar scatter-reduction.
- Fused Operator Specification (`BevScatterFrustumRef` -> `bev_scatter_plugin.cu` IPluginV3):
  Accepts `T_cam_from_lidar` as a live (B, 4, 4) FP32 tensor input so online se(3)
  self-calibration updates frustum lifting every frame without rebuilding the TensorRT engine.
- Precision-Weighted Cross-Modal BEV Fusion:
  Bounded precision tau_m = exp(-s_m) in [0.0025, 403.4] guarantees zero IEEE-754 FP16
  overflow (max 65504.0) while preserving > 160,000x dynamic modality trust shift.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from ..subt_mrs.bev_gt import BevConfig


@dataclass(frozen=True)
class AegisModelConfig:
    bev: BevConfig = BevConfig()
    in_channels: int = 3  # 3 for RGB; extensible to 4 for RGB+Thermal in future work
    feat_channels: int = 64
    log_var_min: float = -6.0
    log_var_max: float = 6.0
    default_ground_z_m: float = -0.8
    pretrained_backbone: bool = False
    fusion_mode: str = "precision_gated"  # "precision_gated" or "naive_concat" (ablation baseline)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count total (or trainable) scalar parameters in a module."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


class BoundedLogVariance(nn.Module):
    """Smoothly bounds log-variance s in [s_min, s_max] so exp(-s) never overflows FP16 (65504)."""

    def __init__(self, s_min: float = -6.0, s_max: float = 6.0) -> None:
        super().__init__()
        self.s_min = float(s_min)
        self.s_span = float(s_max - s_min)

    def forward(self, raw_log_var: torch.Tensor) -> torch.Tensor:
        return self.s_min + self.s_span * torch.sigmoid(raw_log_var)


class CameraResNet18TruncFPN(nn.Module):
    """ResNet-18 Stages 1-3 (64, 128, 256 ch) + 64-ch stride-8 FPN neck (~2.86M params).

    Omits stride-32 `layer4` (which adds 8.4M params and smears thin industrial hazards)
    while remaining 100% compatible with official ResNet-18 pretrained weights (`strict=False`).
    """

    def __init__(
        self,
        out_channels: int = 64,
        in_channels: int = 3,
        s_min: float = -6.0,
        s_max: float = 6.0,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        backbone = resnet18(weights=weights)

        if in_channels != 3:
            self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        else:
            self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # 64 ch,  H/4
        self.layer2 = backbone.layer2  # 128 ch, H/8
        self.layer3 = backbone.layer3  # 256 ch, H/16

        self.lat2 = nn.Conv2d(128, out_channels, kernel_size=1, bias=False)
        self.lat3 = nn.Conv2d(256, out_channels, kernel_size=1, bias=False)
        self.smooth = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

        self.mu_head = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.log_var_head = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.bound_log_var = BoundedLogVariance(s_min=s_min, s_max=s_max)

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Args: rgb (B, 3, H, W) -> (mu_cam, s_cam) each (B, C, H/8, W/8)."""
        x = self.relu(self.bn1(self.conv1(rgb)))
        x = self.maxpool(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)  # (B, 128, H/8, W/8)
        c3 = self.layer3(c2)  # (B, 256, H/16, W/16)

        p3_up = F.interpolate(self.lat3(c3), size=c2.shape[-2:], mode="bilinear", align_corners=False)
        fpn = self.smooth(self.lat2(c2) + p3_up)

        mu_cam = self.mu_head(fpn)
        s_cam = self.bound_log_var(self.log_var_head(fpn))
        return mu_cam, s_cam


def compute_point_features_9d(
    points_xyzi: torch.Tensor,
    point_valid_mask: torch.Tensor,
    bev: BevConfig,
    default_ground_z_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single canonical 9D point feature builder shared identically by training and ONNX/TRT export.

    Features per point: [x, y, z, intensity, dx_cell, dy_cell, z - default_ground_z, r_xy, in_bounds].
    Returns (pt_feats_9d, cell_idx, in_bounds).
    """
    H, W = bev.grid_h, bev.grid_w
    x = points_xyzi[..., 0]
    y = points_xyzi[..., 1]
    z = points_xyzi[..., 2]
    intensity = points_xyzi[..., 3]

    ix = torch.floor((x - bev.x_min) / bev.resolution).long()
    iy = torch.floor((y - bev.y_min) / bev.resolution).long()
    in_bounds = (
        point_valid_mask
        & (x >= bev.x_min)
        & (x < bev.x_max)
        & (y >= bev.y_min)
        & (y < bev.y_max)
        & (z >= bev.z_min)
        & (z <= bev.z_max)
        & (ix >= 0)
        & (ix < H)
        & (iy >= 0)
        & (iy < W)
    )

    ix_safe = ix.clamp(0, H - 1)
    iy_safe = iy.clamp(0, W - 1)
    cell_idx = ix_safe * W + iy_safe

    valid_f = in_bounds.to(points_xyzi.dtype)
    cell_cx = bev.x_min + (ix_safe.to(points_xyzi.dtype) + 0.5) * bev.resolution
    cell_cy = bev.y_min + (iy_safe.to(points_xyzi.dtype) + 0.5) * bev.resolution

    dx = (x - cell_cx) * valid_f
    dy = (y - cell_cy) * valid_f
    dz = (z - default_ground_z_m) * valid_f
    r_xy = torch.sqrt(x * x + y * y + 1e-6) * valid_f

    pt_feats_9d = torch.stack(
        [x * valid_f, y * valid_f, z * valid_f, intensity * valid_f, dx, dy, dz, r_xy, valid_f],
        dim=-1,
    )
    return pt_feats_9d, cell_idx, in_bounds


class PointPillarsTinyEncoder(nn.Module):
    """Lightweight per-point geometric augmentation + shared PointNet MLP."""

    def __init__(self, out_channels: int = 64) -> None:
        super().__init__()
        # Input 9 features per point: [x, y, z, intensity, dx_center, dy_center, dz_mean, range_xy, valid_flag]
        self.mlp = nn.Sequential(
            nn.Linear(9, 64, bias=False),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Linear(64, out_channels, bias=False),
            nn.LayerNorm(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, point_feats_9d: torch.Tensor) -> torch.Tensor:
        """Args: (B, N, 9) -> (B, N, C)."""
        return self.mlp(point_feats_9d)


class BevScatterFrustumRef(nn.Module):
    """PyTorch reference specification for the custom TensorRT 10 `BevScatterPlugin` (`IPluginV3`).

    Performs two fused operations per frame:
    1. Dynamic 3D point-to-pillar scatter pooling (max + mean -> learned projection + heteroscedastic log-var).
    2. Dynamic `T_cam_from_lidar` (B, 4, 4) frustum projection lifting 2D `(mu_cam, s_cam)` onto BEV pillars.
    """

    def __init__(self, cfg: AegisModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        C = cfg.feat_channels
        self.point_encoder = PointPillarsTinyEncoder(out_channels=C)
        self.lidar_mu_proj = nn.Conv2d(C, C, kernel_size=1)
        self.lidar_log_var_proj = nn.Conv2d(C, C, kernel_size=1)
        self.bound_log_var = BoundedLogVariance(s_min=cfg.log_var_min, s_max=cfg.log_var_max)

        # Precompute static BEV cell centers (1, H, W, 2)
        bev = cfg.bev
        xs = torch.linspace(bev.x_min + 0.5 * bev.resolution, bev.x_max - 0.5 * bev.resolution, bev.grid_h)
        ys = torch.linspace(bev.y_min + 0.5 * bev.resolution, bev.y_max - 0.5 * bev.resolution, bev.grid_w)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        self.register_buffer("bev_grid_xy", torch.stack([gx, gy], dim=-1).unsqueeze(0), persistent=False)

    def forward(
        self,
        points_xyzi: torch.Tensor,
        point_valid_mask: torch.Tensor,
        cam_mu: torch.Tensor,
        cam_log_var: torch.Tensor,
        T_cam_from_lidar: torch.Tensor,
        K_cam: torch.Tensor,
        image_hw: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            points_xyzi:      (B, N, 4) padded LiDAR FLU points [x, y, z, intensity]
            point_valid_mask: (B, N) bool mask for valid (non-padded) points
            cam_mu:           (B, C, Hf, Wf) 2D visual feature mean
            cam_log_var:      (B, C, Hf, Wf) 2D visual bounded log-variance
            T_cam_from_lidar: (B, 4, 4) live SE(3) extrinsic matrix (FP32)
            K_cam:            (B, 3, 3) pinhole intrinsics for `image_hw`
            image_hw:         (H_img, W_img) original RGB resolution
        """
        B, N, _ = points_xyzi.shape
        bev = self.cfg.bev
        H, W = bev.grid_h, bev.grid_w
        C = self.cfg.feat_channels
        num_cells = H * W
        dtype = cam_mu.dtype
        device = points_xyzi.device

        z = points_xyzi[..., 2]
        pt_feats_9d, cell_idx, in_bounds = compute_point_features_9d(
            points_xyzi, point_valid_mask, bev, self.cfg.default_ground_z_m
        )

        # Mean z per pillar for 3D frustum centroid lifting
        z_sum = torch.zeros((B, num_cells), dtype=torch.float32, device=device)
        hit_cnt = torch.zeros((B, num_cells), dtype=torch.float32, device=device)
        valid_f = in_bounds.to(torch.float32)
        z_sum.scatter_add_(1, cell_idx, z.float() * valid_f)
        hit_cnt.scatter_add_(1, cell_idx, valid_f)

        pillar_has_hits = hit_cnt > 0.5
        pillar_mean_z = torch.where(
            pillar_has_hits,
            z_sum / torch.clamp(hit_cnt, min=1.0),
            torch.full_like(z_sum, self.cfg.default_ground_z_m),
        )  # (B, H*W)

        encoded_pts = self.point_encoder(pt_feats_9d.to(dtype))  # (B, N, C)
        encoded_pts = encoded_pts * in_bounds.unsqueeze(-1).to(dtype)

        # Scatter-mean into BEV grid (FP32 accumulator to avoid FP16 sum overflow on dense floor pillars!)
        bev_feat_sum = torch.zeros((B, num_cells, C), dtype=torch.float32, device=device)
        idx_expand = cell_idx.unsqueeze(-1).expand(-1, -1, C)
        bev_feat_sum.scatter_add_(1, idx_expand, encoded_pts.float())
        bev_pillar_raw = (bev_feat_sum / torch.clamp(hit_cnt.unsqueeze(-1), min=1.0)).to(dtype)
        bev_pillar_map = bev_pillar_raw.transpose(1, 2).reshape(B, C, H, W)

        pillar_hit_mask = pillar_has_hits.view(B, 1, H, W)
        lidar_mu = self.lidar_mu_proj(bev_pillar_map) * pillar_hit_mask.to(dtype)
        lidar_s_pred = self.bound_log_var(self.lidar_log_var_proj(bev_pillar_map))
        # Empty LiDAR cells receive maximum uncertainty (+s_max) so camera dominates if in-frustum
        lidar_log_var = torch.where(
            pillar_hit_mask,
            lidar_s_pred,
            torch.full_like(lidar_s_pred, self.cfg.log_var_max),
        )

        # --- Dynamic SE(3) Frustum Lifting (Always project in FP32, then sample feature map) ---
        grid_xy = self.bev_grid_xy.to(device=device, dtype=torch.float32).expand(B, -1, -1, -1)  # (B, H, W, 2)
        grid_z = pillar_mean_z.view(B, H, W, 1)
        anchors_lidar = torch.cat([grid_xy, grid_z], dim=-1).reshape(B, num_cells, 3)  # (B, H*W, 3)

        T_f = T_cam_from_lidar.float()
        K_f = K_cam.float()
        R = T_f[:, :3, :3]
        t = T_f[:, :3, 3]
        pts_cam = anchors_lidar @ R.transpose(-1, -2) + t.unsqueeze(1)  # (B, H*W, 3)

        depth = pts_cam[..., 2]
        z_safe = torch.clamp(depth, min=0.25)
        fx = K_f[:, 0, 0].unsqueeze(1)
        fy = K_f[:, 1, 1].unsqueeze(1)
        cx = K_f[:, 0, 2].unsqueeze(1)
        cy = K_f[:, 1, 2].unsqueeze(1)

        u = fx * (pts_cam[..., 0] / z_safe) + cx
        v = fy * (pts_cam[..., 1] / z_safe) + cy

        H_img, W_img = image_hw
        in_frustum = (
            (depth >= 0.25)
            & (u >= 0.0)
            & (u <= float(W_img - 1))
            & (v >= 0.0)
            & (v <= float(H_img - 1))
        )

        u_norm = 2.0 * (u / max(float(W_img - 1), 1.0)) - 1.0
        v_norm = 2.0 * (v / max(float(H_img - 1), 1.0)) - 1.0
        # Park out-of-frustum sample coords safely outside [-1, 1] and mask afterward
        sample_grid = torch.stack([u_norm, v_norm], dim=-1).view(B, H, W, 2)
        sample_grid = torch.where(
            in_frustum.view(B, H, W, 1),
            sample_grid,
            torch.full_like(sample_grid, 2.0),
        ).to(dtype)

        cam_bev_mu = F.grid_sample(
            cam_mu, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        cam_bev_s = F.grid_sample(
            cam_log_var, sample_grid, mode="bilinear", padding_mode="border", align_corners=True
        )

        frustum_mask_4d = in_frustum.view(B, 1, H, W)
        cam_bev_mu = cam_bev_mu * frustum_mask_4d.to(dtype)
        cam_bev_log_var = torch.where(
            frustum_mask_4d,
            cam_bev_s,
            torch.full_like(cam_bev_s, self.cfg.log_var_max),
        )

        return {
            "lidar_mu": lidar_mu,
            "lidar_log_var": lidar_log_var,
            "cam_bev_mu": cam_bev_mu,
            "cam_bev_log_var": cam_bev_log_var,
            "pillar_hit_mask": pillar_hit_mask,
            "in_frustum_mask": frustum_mask_4d,
        }


class PrecisionWeightedBevFusion(nn.Module):
    """Heteroscedastic precision-weighted BEV fusion safe under IEEE-754 FP16 quantization."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(
        self,
        cam_mu: torch.Tensor,
        cam_log_var: torch.Tensor,
        lidar_mu: torch.Tensor,
        lidar_log_var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse (mu_cam, s_cam) and (mu_lidar, s_lidar) via precision weights tau = exp(-s).

        Because s in [-6.0, +6.0], tau in [0.00248, 403.43], tau_cam + tau_lidar <= 806.9,
        which is > 80x below FP16 max (65504.0). We still compute the normalization ratio
        cleanly to prevent any precision loss.
        """
        orig_dtype = cam_mu.dtype
        # Precision weights
        tau_cam = torch.exp(-cam_log_var.float())
        tau_lidar = torch.exp(-lidar_log_var.float())
        tau_sum = tau_cam + tau_lidar + 1e-4

        w_cam = (tau_cam / tau_sum).to(orig_dtype)
        w_lidar = (tau_lidar / tau_sum).to(orig_dtype)

        mu_fused = w_cam * cam_mu + w_lidar * lidar_mu
        fused_log_var = -torch.log(tau_sum).to(orig_dtype)
        out_feat = self.refine(mu_fused)
        return out_feat, fused_log_var, w_cam.mean(dim=1, keepdim=True)


class NaiveConcatBevFusion(nn.Module):
    """Ablation baseline: standard 1x1 concat + conv fusion without uncertainty gating."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(
        self,
        cam_mu: torch.Tensor,
        cam_log_var: torch.Tensor,
        lidar_mu: torch.Tensor,
        lidar_log_var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fused = self.proj(torch.cat([cam_mu, lidar_mu], dim=1))
        zero_lv = torch.zeros_like(cam_log_var)
        uniform_w = torch.full((cam_mu.shape[0], 1, cam_mu.shape[2], cam_mu.shape[3]), 0.5, dtype=cam_mu.dtype, device=cam_mu.device)
        return fused, zero_lv, uniform_w


class OnlineSE3DecalibrationHead(nn.Module):
    """Targetless auxiliary alignment head with an Uncertainty-Gated 9x9 Cross-Correlation Cost Volume.

    Downsamples the forward overlapping frustum (rows H//2 : H) by 2x (0.40 m/cell),
    computes an explicit 81-lag (dx, dy in [-4, +4]) local cross-correlation volume
    covering +/- 1.6 m (+/- 9 deg at 10 m), and gates every spatial vote by joint
    modality certainty so smoke-blinded camera regions never corrupt se(3) regression.
    """

    def __init__(
        self,
        channels: int = 64,
        max_rot_rad: float = 0.12,
        max_trans_m: float = 0.15,
        corr_radius: int = 4,
    ) -> None:
        super().__init__()
        self.max_rot_rad = max_rot_rad
        self.max_trans_m = max_trans_m
        self.corr_radius = int(corr_radius)
        corr_ch = (2 * self.corr_radius + 1) ** 2  # 81 lags for radius=4

        self.cam_proj = nn.Conv2d(channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.lidar_proj = nn.Conv2d(channels, 32, kernel_size=3, stride=2, padding=1, bias=False)

        # Input: 81 (cost volume) + 4 (frustum mask, pillar mask, normalized xy coords) = 85 ch
        self.encoder = nn.Sequential(
            nn.Conv2d(corr_ch + 4, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.Upsample(size=(4, 4), mode="bilinear", align_corners=False),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 4 * 4, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 6),
        )
        nn.init.zeros_(self.regressor[-1].bias)
        nn.init.normal_(self.regressor[-1].weight, mean=0.0, std=1e-3)

    def forward(
        self,
        cam_bev_mu: torch.Tensor,
        lidar_bev_mu: torch.Tensor,
        in_frustum_mask: torch.Tensor,
        pillar_hit_mask: torch.Tensor,
        cam_bev_log_var: torch.Tensor | None = None,
        lidar_log_var: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            cam_f = cam_bev_mu.float()
            lidar_f = lidar_bev_mu.float()
            B, _, H, W = cam_f.shape
            device = cam_f.device

            # Crop forward frustum half (x >= 0 => rows H//2 : H)
            h0 = H // 2
            c_feat = F.normalize(self.cam_proj(cam_f[:, :, h0:, :]), dim=1, eps=1e-5)
            l_feat = F.normalize(self.lidar_proj(lidar_f[:, :, h0:, :]), dim=1, eps=1e-5)

            _, _, Hc, Wc = c_feat.shape
            f_mask = F.avg_pool2d(in_frustum_mask[:, :, h0:, :].float(), kernel_size=2, stride=2)
            p_mask = F.avg_pool2d(pillar_hit_mask[:, :, h0:, :].float(), kernel_size=2, stride=2)

            # Uncertainty gate: suppress cost-volume votes where either modality is blinded
            if cam_bev_log_var is not None and lidar_log_var is not None:
                cam_lv_ds = F.avg_pool2d(cam_bev_log_var[:, :, h0:, :].float().mean(dim=1, keepdim=True), kernel_size=2, stride=2)
                lidar_lv_ds = F.avg_pool2d(lidar_log_var[:, :, h0:, :].float().mean(dim=1, keepdim=True), kernel_size=2, stride=2)
                joint_certainty = torch.sigmoid(-0.5 * (cam_lv_ds + lidar_lv_ds))
            else:
                joint_certainty = torch.ones_like(f_mask)

            # Explicit TensorRT-native 2D local cross-correlation volume over (2R+1)x(2R+1) shifts
            R = self.corr_radius
            c_pad = F.pad(c_feat, (R, R, R, R), mode="constant", value=0.0)
            corr_slices = []
            for dy in range(2 * R + 1):
                for dx in range(2 * R + 1):
                    shifted_cam = c_pad[:, :, dy : dy + Hc, dx : dx + Wc]
                    sim = (shifted_cam * l_feat).sum(dim=1, keepdim=True)
                    corr_slices.append(sim)
            cost_volume = torch.cat(corr_slices, dim=1) * joint_certainty

            xs = torch.linspace(0.0, 1.0, Hc, device=device, dtype=torch.float32)
            ys = torch.linspace(-1.0, 1.0, Wc, device=device, dtype=torch.float32)
            gx, gy = torch.meshgrid(xs, ys, indexing="ij")
            coords = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)

            x = torch.cat([cost_volume, f_mask, p_mask, coords], dim=1)
            feat = self.encoder(x)
            raw_xi = self.regressor(feat).float()  # Always output FP32 twist [rho(3), phi(3)]

            rho = self.max_trans_m * torch.tanh(raw_xi[:, :3])
            phi = self.max_rot_rad * torch.tanh(raw_xi[:, 3:])
            return torch.cat([rho, phi], dim=-1)


class CompactBevDecoder(nn.Module):
    """Compact multi-scale 2D residual BEV neck + multi-task occupancy/traversability/elevation heads."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.down1 = nn.Sequential(
            nn.Conv2d(channels, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
        )
        self.up2 = nn.Conv2d(128, 96, kernel_size=1, bias=False)
        self.up1 = nn.Conv2d(96, channels, kernel_size=1, bias=False)
        self.fuse_neck = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

        self.occupancy_head = nn.Conv2d(channels, 1, kernel_size=1)
        self.traversability_head = nn.Conv2d(channels, 3, kernel_size=1)
        self.elevation_head = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, bev_feat: torch.Tensor) -> dict[str, torch.Tensor]:
        d1 = self.down1(bev_feat)
        d2 = self.down2(d1)
        u1 = d1 + F.interpolate(self.up2(d2), size=d1.shape[-2:], mode="bilinear", align_corners=False)
        u0 = bev_feat + F.interpolate(self.up1(u1), size=bev_feat.shape[-2:], mode="bilinear", align_corners=False)
        neck = self.fuse_neck(u0)
        return {
            "occupancy_logits": self.occupancy_head(neck),         # (B, 1, H, W)
            "traversability_logits": self.traversability_head(neck),  # (B, 3, H, W)
            "elevation_pred": self.elevation_head(neck),           # (B, 1, H, W)
        }


class AegisBevNet(nn.Module):
    """End-to-end Degradation-Aware 3D Camera-LiDAR BEV Network (~3.6M parameters)."""

    def __init__(self, cfg: AegisModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AegisModelConfig()
        C = self.cfg.feat_channels

        self.cam_backbone = CameraResNet18TruncFPN(
            out_channels=C,
            in_channels=self.cfg.in_channels,
            s_min=self.cfg.log_var_min,
            s_max=self.cfg.log_var_max,
            pretrained=self.cfg.pretrained_backbone,
        )
        self.bev_scatter_frustum = BevScatterFrustumRef(self.cfg)
        if self.cfg.fusion_mode == "naive_concat":
            self.fusion: nn.Module = NaiveConcatBevFusion(channels=C)
        else:
            self.fusion = PrecisionWeightedBevFusion(channels=C)
        self.decalib_head = OnlineSE3DecalibrationHead(channels=C)
        self.decoder = CompactBevDecoder(channels=C)

    def forward(
        self,
        rgb: torch.Tensor,
        points_xyzi: torch.Tensor,
        point_valid_mask: torch.Tensor,
        T_cam_from_lidar: torch.Tensor,
        K_cam: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        image_hw = (rgb.shape[-2], rgb.shape[-1])
        cam_mu, cam_log_var = self.cam_backbone(rgb)

        lifted = self.bev_scatter_frustum(
            points_xyzi=points_xyzi,
            point_valid_mask=point_valid_mask,
            cam_mu=cam_mu,
            cam_log_var=cam_log_var,
            T_cam_from_lidar=T_cam_from_lidar,
            K_cam=K_cam,
            image_hw=image_hw,
        )

        fused_bev, fused_log_var, cam_trust_map = self.fusion(
            cam_mu=lifted["cam_bev_mu"],
            cam_log_var=lifted["cam_bev_log_var"],
            lidar_mu=lifted["lidar_mu"],
            lidar_log_var=lifted["lidar_log_var"],
        )

        pred_xi = self.decalib_head(
            cam_bev_mu=lifted["cam_bev_mu"],
            lidar_bev_mu=lifted["lidar_mu"],
            in_frustum_mask=lifted["in_frustum_mask"],
            pillar_hit_mask=lifted["pillar_hit_mask"],
            cam_bev_log_var=lifted["cam_bev_log_var"],
            lidar_log_var=lifted["lidar_log_var"],
        )

        preds = self.decoder(fused_bev)
        preds.update(
            {
                "pred_xi": pred_xi,                          # (B, 6) FP32 se(3) twist
                "fused_log_var": fused_log_var,              # (B, C, H, W)
                "cam_bev_log_var": lifted["cam_bev_log_var"],
                "lidar_log_var": lifted["lidar_log_var"],
                "cam_trust_weight": cam_trust_map,           # (B, 1, H, W) in [0, 1]
            }
        )
        return preds
