"""Aegis-BEV v2.0 models, beta-NLL Lie-group loss, blackout-independent curriculum, and ONNX export."""

from __future__ import annotations

import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..export.export_trt_onnx import _BevScatterPluginV3Op
from ..losses.multitask_loss import AegisLossWeights, AegisMultiTaskLoss
from ..math_se3.lie import se3_exp, se3_inverse, se3_log
from ..models.aegis_net import (
    AegisBevNet,
    AegisModelConfig,
    compute_point_features_9d,
)
from ..subt_mrs.corruptions import CorruptedSample, PhysicalCorruptionCurriculum


class _CostVolumeSE3Base(nn.Module):
    """Two-scale coarse-to-fine cross-correlation cost-volume + soft-argmax flow encoder for SE(3)."""

    def __init__(self, channels: int = 64, corr_radius: int = 4, fine_radius: int = 2, use_uncertainty_gate: bool = True) -> None:
        super().__init__()
        self.corr_radius = int(corr_radius)
        self.fine_radius = int(fine_radius)
        self.use_uncertainty_gate = bool(use_uncertainty_gate)
        corr_ch_c = (2 * self.corr_radius + 1) ** 2
        corr_ch_f = (2 * self.fine_radius + 1) ** 2

        # Coarse stream: stride-2 (0.40 m/cell) covering +-1.6 m for large knocks
        self.cam_proj = nn.Conv2d(channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.lidar_proj = nn.Conv2d(channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.encoder = nn.Sequential(
            nn.Conv2d(corr_ch_c + 6, 64, kernel_size=3, stride=2, padding=1, bias=False),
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
        self.coarse_stem = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 4 * 4, 128),
            nn.SiLU(inplace=True),
        )

        # Fine stream: full-res (0.20 m/cell) near-field crop covering +-0.40 m for sub-0.3 deg precision
        self.cam_proj_fine = nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.lidar_proj_fine = nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.fine_encoder = nn.Sequential(
            nn.Conv2d(corr_ch_f + 6, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Upsample(size=(4, 4), mode="bilinear", align_corners=False),
        )
        self.fine_stem = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.SiLU(inplace=True),
        )
        self.fuse_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
        )

        d_c = torch.arange(-self.corr_radius, self.corr_radius + 1, dtype=torch.float32) / max(float(self.corr_radius), 1.0)
        gy_c, gx_c = torch.meshgrid(d_c, d_c, indexing="ij")
        self.register_buffer("disp_y_c", gy_c.reshape(1, corr_ch_c, 1, 1), persistent=False)
        self.register_buffer("disp_x_c", gx_c.reshape(1, corr_ch_c, 1, 1), persistent=False)

        d_f = torch.arange(-self.fine_radius, self.fine_radius + 1, dtype=torch.float32) / max(float(self.fine_radius), 1.0)
        gy_f, gx_f = torch.meshgrid(d_f, d_f, indexing="ij")
        self.register_buffer("disp_y_f", gy_f.reshape(1, corr_ch_f, 1, 1), persistent=False)
        self.register_buffer("disp_x_f", gx_f.reshape(1, corr_ch_f, 1, 1), persistent=False)

    @staticmethod
    def _correlate_and_flow(
        c_feat: torch.Tensor,
        l_feat: torch.Tensor,
        certainty: torch.Tensor,
        radius: int,
        disp_y: torch.Tensor,
        disp_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, Hc, Wc = c_feat.shape
        c_pad = F.pad(c_feat, (radius, radius, radius, radius), mode="constant", value=0.0)
        corr_slices = []
        for dy in range(2 * radius + 1):
            for dx in range(2 * radius + 1):
                shifted = c_pad[:, :, dy : dy + Hc, dx : dx + Wc]
                corr_slices.append((shifted * l_feat).sum(dim=1, keepdim=True))
        raw_vol = torch.cat(corr_slices, dim=1)
        prob = torch.softmax(raw_vol * 8.0, dim=1)
        flow_y = (prob * disp_y.to(device=raw_vol.device, dtype=raw_vol.dtype)).sum(dim=1, keepdim=True)
        flow_x = (prob * disp_x.to(device=raw_vol.device, dtype=raw_vol.dtype)).sum(dim=1, keepdim=True)
        gated_vol = raw_vol * certainty
        gated_flow = torch.cat([flow_y, flow_x], dim=1) * certainty
        return gated_vol, gated_flow

    def encode_cost_volume(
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

            h0 = H // 2
            c_feat = F.normalize(self.cam_proj(cam_f[:, :, h0:, :]), dim=1, eps=1e-5)
            l_feat = F.normalize(self.lidar_proj(lidar_f[:, :, h0:, :]), dim=1, eps=1e-5)

            _, _, Hc, Wc = c_feat.shape
            f_mask = F.avg_pool2d(in_frustum_mask[:, :, h0:, :].float(), kernel_size=2, stride=2)
            p_mask = F.avg_pool2d(pillar_hit_mask[:, :, h0:, :].float(), kernel_size=2, stride=2)

            if self.use_uncertainty_gate and cam_bev_log_var is not None and lidar_log_var is not None:
                cam_lv_full = cam_bev_log_var[:, :, h0:, :].float().mean(dim=1, keepdim=True)
                lid_lv_full = lidar_log_var[:, :, h0:, :].float().mean(dim=1, keepdim=True)
                joint_cert_full = torch.sigmoid(-0.5 * (cam_lv_full + lid_lv_full))
                joint_certainty = F.avg_pool2d(joint_cert_full, kernel_size=2, stride=2)
            else:
                joint_cert_full = torch.ones_like(in_frustum_mask[:, :, h0:, :].float())
                joint_certainty = torch.ones_like(f_mask)

            cost_c, flow_c = self._correlate_and_flow(
                c_feat, l_feat, joint_certainty, self.corr_radius, self.disp_y_c, self.disp_x_c
            )
            xs_c = torch.linspace(0.0, 1.0, Hc, device=device, dtype=torch.float32)
            ys_c = torch.linspace(-1.0, 1.0, Wc, device=device, dtype=torch.float32)
            gx_c, gy_c = torch.meshgrid(xs_c, ys_c, indexing="ij")
            coords_c = torch.stack([gx_c, gy_c], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
            h_coarse = self.coarse_stem(self.encoder(torch.cat([cost_c, flow_c, f_mask, p_mask, coords_c], dim=1)))

            # Fine near-field crop: x in [0, 12.8 m], y in [-12.8, 12.8 m] (resolution-safe)
            h_f_end = min(H, h0 + max(8, H // 4))
            w_pad = W // 4
            w_f_end = W - w_pad
            cf_fine = F.normalize(self.cam_proj_fine(cam_f[:, :, h0:h_f_end, w_pad:w_f_end]), dim=1, eps=1e-5)
            lf_fine = F.normalize(self.lidar_proj_fine(lidar_f[:, :, h0:h_f_end, w_pad:w_f_end]), dim=1, eps=1e-5)
            _, _, Hf, Wf = cf_fine.shape
            f_mask_f = in_frustum_mask[:, :, h0:h_f_end, w_pad:w_f_end].float()
            p_mask_f = pillar_hit_mask[:, :, h0:h_f_end, w_pad:w_f_end].float()
            cert_f = joint_cert_full[:, :, : (h_f_end - h0), w_pad:w_f_end]
            cost_f, flow_f = self._correlate_and_flow(
                cf_fine, lf_fine, cert_f, self.fine_radius, self.disp_y_f, self.disp_x_f
            )
            xs_f = torch.linspace(0.0, 0.5, Hf, device=device, dtype=torch.float32)
            ys_f = torch.linspace(-0.5, 0.5, Wf, device=device, dtype=torch.float32)
            gx_f, gy_f = torch.meshgrid(xs_f, ys_f, indexing="ij")
            coords_f = torch.stack([gx_f, gy_f], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
            h_fine = self.fine_stem(self.fine_encoder(torch.cat([cost_f, flow_f, f_mask_f, p_mask_f, coords_f], dim=1)))

            return self.fuse_head(torch.cat([h_coarse, h_fine], dim=1)).float()


class HeteroscedasticSE3Head(_CostVolumeSE3Base):
    """Predicts `(pred_xi (B, 6), pred_xi_log_var (B, 6))` gated by cross-modal certainty."""

    def __init__(
        self,
        channels: int = 64,
        max_rot_rad: float = 0.12,
        max_trans_m: float = 0.15,
        log_var_min: float = -10.0,
        log_var_max: float = 2.0,
        corr_radius: int = 4,
    ) -> None:
        super().__init__(channels=channels, corr_radius=corr_radius, fine_radius=2, use_uncertainty_gate=True)
        self.max_rot_rad = max_rot_rad
        self.max_trans_m = max_trans_m
        self.lv_mid = 0.5 * (log_var_max + log_var_min)
        self.lv_half = 0.5 * (log_var_max - log_var_min)

        self.xi_head = nn.Linear(128, 6)
        self.lv_head = nn.Linear(128, 6)
        nn.init.zeros_(self.xi_head.bias)
        nn.init.normal_(self.xi_head.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.lv_head.bias, 0.0)
        nn.init.normal_(self.lv_head.weight, mean=0.0, std=1e-3)

    def forward(
        self,
        cam_bev_mu: torch.Tensor,
        lidar_bev_mu: torch.Tensor,
        in_frustum_mask: torch.Tensor,
        pillar_hit_mask: torch.Tensor,
        cam_bev_log_var: torch.Tensor | None = None,
        lidar_log_var: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            h = self.encode_cost_volume(
                cam_bev_mu, lidar_bev_mu, in_frustum_mask, pillar_hit_mask, cam_bev_log_var, lidar_log_var
            )
            raw_xi = self.xi_head(h)
            rho = self.max_trans_m * torch.tanh(raw_xi[:, :3])
            phi = self.max_rot_rad * torch.tanh(raw_xi[:, 3:])
            pred_xi = torch.cat([rho, phi], dim=-1)
            pred_lv = self.lv_mid + self.lv_half * torch.tanh(self.lv_head(h))
            return pred_xi, pred_lv


class UngatedSE3Head(_CostVolumeSE3Base):
    """Matched LCCNet-style ungated SE(3) regression baseline (no uncertainty gate or log_var)."""

    def __init__(
        self,
        channels: int = 64,
        max_rot_rad: float = 0.12,
        max_trans_m: float = 0.15,
        corr_radius: int = 4,
    ) -> None:
        super().__init__(channels=channels, corr_radius=corr_radius, use_uncertainty_gate=False)
        self.max_rot_rad = max_rot_rad
        self.max_trans_m = max_trans_m
        self.xi_head = nn.Linear(128, 6)
        nn.init.zeros_(self.xi_head.bias)
        nn.init.normal_(self.xi_head.weight, mean=0.0, std=1e-3)

    def forward(
        self,
        cam_bev_mu: torch.Tensor,
        lidar_bev_mu: torch.Tensor,
        in_frustum_mask: torch.Tensor,
        pillar_hit_mask: torch.Tensor,
        cam_bev_log_var: torch.Tensor | None = None,
        lidar_log_var: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            h = self.encode_cost_volume(cam_bev_mu, lidar_bev_mu, in_frustum_mask, pillar_hit_mask, None, None)
            raw_xi = self.xi_head(h)
            rho = self.max_trans_m * torch.tanh(raw_xi[:, :3])
            phi = self.max_rot_rad * torch.tanh(raw_xi[:, 3:])
            pred_xi = torch.cat([rho, phi], dim=-1)
            return pred_xi, torch.zeros_like(pred_xi)


class AegisBevV2Net(nn.Module):
    """Aegis-BEV v2.0 supporting `mode='ekf_gated'` and `mode='ungated_lccnet'`."""

    def __init__(
        self,
        mode: str = "ekf_gated",
        cfg: AegisModelConfig | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("ekf_gated", "ungated_lccnet"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        if cfg is None:
            cfg = AegisModelConfig(fusion_mode="precision_gated" if mode == "ekf_gated" else "naive_concat")
        self.cfg = cfg

        core = AegisBevNet(cfg)
        self.cam_backbone = core.cam_backbone
        self.bev_scatter_frustum = core.bev_scatter_frustum
        self.fusion = core.fusion
        self.decoder = core.decoder
        # Do not hold unused `core.decalib_head` parameters so DDP has zero unused params.
        C = self.cfg.feat_channels
        if mode == "ekf_gated":
            self.se3_head: nn.Module = HeteroscedasticSE3Head(channels=C)
        else:
            self.se3_head = UngatedSE3Head(channels=C)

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
        pred_xi, pred_xi_log_var = self.se3_head(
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
                "pred_xi": pred_xi,
                "pred_xi_log_var": pred_xi_log_var,
                "fused_log_var": fused_log_var,
                "cam_bev_log_var": lifted["cam_bev_log_var"],
                "lidar_log_var": lifted["lidar_log_var"],
                "cam_trust_weight": cam_trust_map,
            }
        )
        return preds


class AegisV2Loss(nn.Module):
    """Multi-task BEV loss + heteroscedastic beta-NLL (beta=0.5) on se(3)."""

    def __init__(
        self,
        mode: str = "ekf_gated",
        weights: AegisLossWeights | None = None,
        beta: float = 0.0,
        w_se3_nll: float = 0.05,
        log_var_min: float = -10.0,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.w = weights or AegisLossWeights()
        self.beta = float(beta)
        self.w_se3_nll = float(w_se3_nll)
        self.log_var_min = float(log_var_min)

    def forward(self, preds: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        occ_loss = AegisMultiTaskLoss.masked_focal_bce(
            preds["occupancy_logits"], targets["occupancy"], targets["observed_mask"]
        )
        trav_logits = preds["traversability_logits"].float()
        trav_targets = targets["traversability"].long()
        if (trav_targets != 255).any():
            cls_w = torch.tensor(self.w.trav_class_weights, dtype=trav_logits.dtype, device=trav_logits.device)
            trav_loss = F.cross_entropy(
                trav_logits, trav_targets, weight=cls_w, ignore_index=255, label_smoothing=self.w.trav_label_smoothing
            )
        else:
            trav_loss = trav_logits.sum() * 0.0

        elev_pred = preds["elevation_pred"].squeeze(1).float()
        elev_mask = targets["elevation_mask"].float()
        elev_raw = F.smooth_l1_loss(elev_pred, targets["elevation"].float(), reduction="none", beta=0.10)
        elev_loss = (elev_raw * elev_mask).sum() / torch.clamp(elev_mask.sum(), min=1.0)

        occ_err_det = F.binary_cross_entropy_with_logits(
            preds["occupancy_logits"].squeeze(1).float().detach(), targets["occupancy"].float(), reduction="none"
        )
        mean_lv = preds["fused_log_var"].float().mean(dim=1)
        obs_f = targets["observed_mask"].float()
        uncert_reg = ((torch.exp(-mean_lv) * occ_err_det + 0.5 * mean_lv) * obs_f).sum() / torch.clamp(obs_f.sum(), min=1.0)

        # Geodesic residual r = log(exp(pred_xi^) @ exp(target_xi^)^{-1})^vee
        T_res = se3_exp(preds["pred_xi"].float()) @ se3_inverse(se3_exp(targets["xi_target"].float()))
        xi_res = se3_log(T_res)
        se3_trans_l1 = F.smooth_l1_loss(xi_res[:, :3], torch.zeros_like(xi_res[:, :3]), beta=0.005)
        se3_rot_l1 = F.smooth_l1_loss(xi_res[:, 3:], torch.zeros_like(xi_res[:, 3:]), beta=0.002)

        if self.mode == "ekf_gated":
            lv = preds["pred_xi_log_var"].float()
            var = torch.exp(lv)
            r_sq = xi_res.detach() * xi_res.detach()
            nll = 0.5 * (torch.clamp(r_sq / var, max=100.0) + (lv - self.log_var_min))
            se3_nll = nll.mean()
            se3_term = self.w_se3_nll * se3_nll + self.w.w_se3_trans * se3_trans_l1 + self.w.w_se3_rot * se3_rot_l1
        else:
            se3_nll = xi_res.sum() * 0.0
            se3_term = self.w.w_se3_trans * se3_trans_l1 + self.w.w_se3_rot * se3_rot_l1

        total = (
            self.w.w_occupancy * occ_loss
            + self.w.w_traversability * trav_loss
            + self.w.w_elevation * elev_loss
            + se3_term
            + self.w.w_uncertainty_reg * uncert_reg
        )
        return {
            "loss_total": total,
            "loss_occupancy": occ_loss,
            "loss_traversability": trav_loss,
            "loss_elevation": elev_loss,
            "loss_se3_nll": se3_nll,
            "loss_se3_trans": se3_trans_l1,
            "loss_se3_rot": se3_rot_l1,
            "loss_uncertainty_reg": uncert_reg,
        }


class EKFCorruptionCurriculum:
    """Applies `PhysicalCorruptionCurriculum` visual/LiDAR degradations plus *independent*
    extrinsic knocks even under blackout, teaching beta-NLL to predict high variance when
    cross-modal alignment is unobservable instead of guessing or holding stale zero targets.
    """

    def __init__(self, p_extrinsic_knock: float = 0.85, max_rot_deg: float = 5.0, max_trans_m: float = 0.10) -> None:
        self._base = PhysicalCorruptionCurriculum()
        self.p_extrinsic_knock = float(p_extrinsic_knock)
        self.max_rot_deg = float(max_rot_deg)
        self.max_trans_m = float(max_trans_m)

    def __call__(
        self,
        rgb: torch.Tensor,
        points: torch.Tensor,
        T_cam_from_lidar_gt: torch.Tensor,
        severity: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> CorruptedSample:
        # Run image/LiDAR corruptions with base knock disabled, then apply knock independently
        orig_p = self._base.cfg
        no_knock_cfg = type(orig_p)(
            p_smoke_plume=orig_p.p_smoke_plume,
            p_camera_blackout=orig_p.p_camera_blackout,
            p_low_light_noise=orig_p.p_low_light_noise,
            p_lidar_dropout=orig_p.p_lidar_dropout,
            p_dust_clutter=orig_p.p_dust_clutter,
            p_extrinsic_knock=0.0,
            max_rot_deg=orig_p.max_rot_deg,
            max_trans_m=orig_p.max_trans_m,
        )
        sample = PhysicalCorruptionCurriculum(no_knock_cfg)(
            rgb, points, T_cam_from_lidar_gt, severity=severity, generator=generator
        )
        tags = list(sample.corruption_tags)
        do_knock = float(torch.rand(1, generator=generator, device=rgb.device).item()) < (self.p_extrinsic_knock * severity)
        if do_knock:
            T_pert, xi_target = PhysicalCorruptionCurriculum.inject_extrinsic_knock(
                T_cam_from_lidar_gt,
                max_rot_deg=self.max_rot_deg * max(0.2, severity),
                max_trans_m=self.max_trans_m * max(0.2, severity),
                generator=generator,
            )
            tags.append("extrinsic_se3_knock")
        else:
            T_pert = T_cam_from_lidar_gt.to(torch.float32).clone()
            xi_target = torch.zeros(6, dtype=torch.float32, device=T_pert.device)
        return CorruptedSample(
            rgb=sample.rgb,
            points=sample.points,
            T_cam_from_lidar_pert=T_pert,
            xi_target=xi_target,
            corruption_tags=tags,
        )


class _AegisV2TrtExportWrapper(nn.Module):
    def __init__(self, model: AegisBevV2Net, image_hw: tuple[int, int] = (480, 640)) -> None:
        super().__init__()
        self.model = model
        self.image_hw = image_hw

    def forward(
        self,
        rgb: torch.Tensor,
        points_xyzi: torch.Tensor,
        point_valid_mask: torch.Tensor,
        T_cam_from_lidar: torch.Tensor,
        K_cam: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        cfg = self.model.cfg
        bev = cfg.bev
        cam_mu, cam_log_var = self.model.cam_backbone(rgb)
        pt_feats_9d, _, _ = compute_point_features_9d(points_xyzi, point_valid_mask, bev, cfg.default_ground_z_m)
        encoded_pts = self.model.bev_scatter_frustum.point_encoder(pt_feats_9d.to(cam_mu.dtype))

        lidar_bev_raw, cam_bev_mu, cam_bev_log_var, pillar_hit_mask, in_frustum_mask = _BevScatterPluginV3Op.apply(
            encoded_pts,
            points_xyzi,
            point_valid_mask,
            cam_mu,
            cam_log_var,
            T_cam_from_lidar,
            K_cam,
            bev.x_min,
            bev.x_max,
            bev.y_min,
            bev.y_max,
            bev.z_min,
            bev.z_max,
            bev.resolution,
            bev.grid_h,
            bev.grid_w,
            self.image_hw[0],
            self.image_hw[1],
            cfg.default_ground_z_m,
            cfg.log_var_max,
        )
        scatter_mod = self.model.bev_scatter_frustum
        lidar_mu = scatter_mod.lidar_mu_proj(lidar_bev_raw) * pillar_hit_mask
        lidar_s_pred = scatter_mod.bound_log_var(scatter_mod.lidar_log_var_proj(lidar_bev_raw))
        lidar_log_var = torch.where(
            pillar_hit_mask > 0.5, lidar_s_pred, torch.full_like(lidar_s_pred, cfg.log_var_max)
        )
        fused_bev, _, cam_trust_map = self.model.fusion(
            cam_mu=cam_bev_mu, cam_log_var=cam_bev_log_var, lidar_mu=lidar_mu, lidar_log_var=lidar_log_var
        )
        pred_xi, pred_lv = self.model.se3_head(
            cam_bev_mu=cam_bev_mu,
            lidar_bev_mu=lidar_mu,
            in_frustum_mask=in_frustum_mask,
            pillar_hit_mask=pillar_hit_mask,
            cam_bev_log_var=cam_bev_log_var,
            lidar_log_var=lidar_log_var,
        )
        preds = self.model.decoder(fused_bev)
        return (
            preds["occupancy_logits"],
            preds["traversability_logits"],
            preds["elevation_pred"],
            pred_xi,
            pred_lv,
            cam_trust_map,
        )


def export_aegis_v2_onnx(
    model: AegisBevV2Net,
    onnx_path: str | Path,
    image_hw: tuple[int, int] = (480, 640),
    num_points: int = 16384,
    opset_version: int = 17,
) -> Path:
    """Export `AegisBevV2Net` to ONNX with `BevScatterPluginV3` and `pred_xi_log_var`."""
    model.eval()
    wrapper = _AegisV2TrtExportWrapper(model, image_hw=image_hw).eval()
    H_img, W_img = image_hw
    rgb = torch.zeros((1, 3, H_img, W_img), dtype=torch.float32)
    pts = torch.zeros((1, num_points, 4), dtype=torch.float32)
    mask = torch.ones((1, num_points), dtype=torch.bool)
    T_cl = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    K_cam = torch.eye(3, dtype=torch.float32).unsqueeze(0)

    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (rgb, pts, mask, T_cl, K_cam),
        str(out_path),
        opset_version=opset_version,
        input_names=["rgb", "points_xyzi", "point_valid_mask", "T_cam_from_lidar", "K_cam"],
        output_names=[
            "occupancy_logits",
            "traversability_logits",
            "elevation_pred",
            "pred_xi",
            "pred_xi_log_var",
            "cam_trust_weight",
        ],
        dynamic_axes={
            "rgb": {0: "batch"},
            "points_xyzi": {0: "batch", 1: "num_points"},
            "point_valid_mask": {0: "batch", 1: "num_points"},
            "T_cam_from_lidar": {0: "batch"},
            "K_cam": {0: "batch"},
            "occupancy_logits": {0: "batch"},
            "traversability_logits": {0: "batch"},
            "elevation_pred": {0: "batch"},
            "pred_xi": {0: "batch"},
            "pred_xi_log_var": {0: "batch"},
            "cam_trust_weight": {0: "batch"},
        },
        dynamo=False,
    )
    return out_path
