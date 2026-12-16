"""FP16/AMP-safe multi-task supervision for AegisBevNet.

All losses run reductions and Lie-group logarithms in FP32 so mixed-precision DDP
training on Tesla T4 x2 never encounters NaN gradients under extreme sensor blackouts.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..math_se3.lie import se3_exp, se3_inverse, se3_log


@dataclass(frozen=True)
class AegisLossWeights:
    w_occupancy: float = 1.0
    w_traversability: float = 1.0
    w_elevation: float = 0.5
    w_se3_trans: float = 10.0
    w_se3_rot: float = 20.0
    w_uncertainty_reg: float = 0.05
    # Free / Rough-Slope / Hazard balanced after masked-slope GT repair
    trav_class_weights: tuple[float, float, float] = (1.2, 1.5, 1.5)
    trav_label_smoothing: float = 0.02


class AegisMultiTaskLoss(nn.Module):
    """Combined masked geometric BEV loss + geodesic SE(3) self-calibration loss."""

    def __init__(self, weights: AegisLossWeights | None = None) -> None:
        super().__init__()
        self.w = weights or AegisLossWeights()

    @staticmethod
    def masked_focal_bce(
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        alpha: float = 0.25,
        gamma: float = 2.0,
    ) -> torch.Tensor:
        logits_f = logits.squeeze(1).float()
        targets_f = targets.float()
        mask_f = valid_mask.float()

        bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        probs = torch.sigmoid(logits_f)
        p_t = probs * targets_f + (1.0 - probs) * (1.0 - targets_f)
        alpha_t = alpha * targets_f + (1.0 - alpha) * (1.0 - targets_f)
        focal = alpha_t * ((1.0 - p_t) ** gamma) * bce

        denom = torch.clamp(mask_f.sum(), min=1.0)
        return (focal * mask_f).sum() / denom

    @staticmethod
    def geodesic_se3_loss(pred_xi: torch.Tensor, target_xi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact geodesic residual on SE(3): log(exp(pred_xi^) @ exp(target_xi^)^{-1})^vee."""
        T_pred = se3_exp(pred_xi.float())
        T_targ = se3_exp(target_xi.float())
        T_res = T_pred @ se3_inverse(T_targ)
        xi_res = se3_log(T_res)  # (B, 6) [rho_res, phi_res]
        trans_loss = F.smooth_l1_loss(xi_res[:, :3], torch.zeros_like(xi_res[:, :3]), beta=0.02)
        rot_loss = F.smooth_l1_loss(xi_res[:, 3:], torch.zeros_like(xi_res[:, 3:]), beta=0.01)
        return trans_loss, rot_loss

    def forward(
        self,
        preds: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Expected `targets` keys:
          - occupancy:      (B, H, W) float in {0, 1}
          - observed_mask:  (B, H, W) bool
          - traversability: (B, H, W) int64 in {0, 1, 2, 255}
          - elevation:      (B, H, W) float
          - elevation_mask: (B, H, W) bool
          - xi_target:      (B, 6) float
        """
        occ_loss = self.masked_focal_bce(
            preds["occupancy_logits"], targets["occupancy"], targets["observed_mask"]
        )

        trav_logits = preds["traversability_logits"].float()
        trav_targets = targets["traversability"].long()
        if (trav_targets != 255).any():
            cls_w = torch.tensor(self.w.trav_class_weights, dtype=trav_logits.dtype, device=trav_logits.device)
            trav_loss = F.cross_entropy(
                trav_logits,
                trav_targets,
                weight=cls_w,
                ignore_index=255,
                label_smoothing=self.w.trav_label_smoothing,
            )
        else:
            trav_loss = trav_logits.sum() * 0.0

        elev_pred = preds["elevation_pred"].squeeze(1).float()
        elev_mask = targets["elevation_mask"].float()
        elev_raw = F.smooth_l1_loss(elev_pred, targets["elevation"].float(), reduction="none", beta=0.10)
        elev_loss = (elev_raw * elev_mask).sum() / torch.clamp(elev_mask.sum(), min=1.0)

        se3_trans_loss, se3_rot_loss = self.geodesic_se3_loss(preds["pred_xi"], targets["xi_target"])

        # Heteroscedastic coupling: encourage fused uncertainty to increase where occupancy error is high,
        # while preventing degenerate variance explosion via Kendall & Gal NLL weighting:
        occ_err_detached = F.binary_cross_entropy_with_logits(
            preds["occupancy_logits"].squeeze(1).float().detach(),
            targets["occupancy"].float(),
            reduction="none",
        )
        mean_cell_log_var = preds["fused_log_var"].float().mean(dim=1)  # (B, H, W)
        obs_f = targets["observed_mask"].float()
        hetero_term = torch.exp(-mean_cell_log_var) * occ_err_detached + 0.5 * mean_cell_log_var
        uncert_reg = (hetero_term * obs_f).sum() / torch.clamp(obs_f.sum(), min=1.0)

        total = (
            self.w.w_occupancy * occ_loss
            + self.w.w_traversability * trav_loss
            + self.w.w_elevation * elev_loss
            + self.w.w_se3_trans * se3_trans_loss
            + self.w.w_se3_rot * se3_rot_loss
            + self.w.w_uncertainty_reg * uncert_reg
        )

        return {
            "loss_total": total,
            "loss_occupancy": occ_loss,
            "loss_traversability": trav_loss,
            "loss_elevation": elev_loss,
            "loss_se3_trans": se3_trans_loss,
            "loss_se3_rot": se3_rot_loss,
            "loss_uncertainty_reg": uncert_reg,
        }
