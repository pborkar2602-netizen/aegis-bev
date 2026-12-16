"""Quantitative BEV perception, uncertainty calibration (ECE), and SE(3) drift metrics."""

from __future__ import annotations

import math
import torch

from ..math_se3.lie import se3_exp, se3_inverse, se3_log


def compute_bev_metrics(
    preds: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    num_ece_bins: int = 10,
) -> dict[str, float]:
    """Compute Occupancy IoU, Traversability macro-F1, Expected Calibration Error (ECE),
    and geodesic SE(3) rotation (deg) & translation (cm) residual errors.
    """
    obs_mask = targets["observed_mask"].bool()
    occ_prob = torch.sigmoid(preds["occupancy_logits"].squeeze(1).float())
    occ_pred = occ_prob > 0.5
    occ_gt = targets["occupancy"].float() > 0.5

    inter = (occ_pred & occ_gt & obs_mask).sum().float()
    union = ((occ_pred | occ_gt) & obs_mask).sum().float()
    occ_iou = float((inter / torch.clamp(union, min=1.0)).item())

    # Traversability macro-F1 across classes {0: Free, 1: Rough, 2: Hazard}
    trav_pred = torch.argmax(preds["traversability_logits"].float(), dim=1)
    trav_gt = targets["traversability"].long()
    valid_trav = trav_gt != 255
    f1_scores = []
    for cls_id in (0, 1, 2):
        tp = ((trav_pred == cls_id) & (trav_gt == cls_id) & valid_trav).sum().float()
        fp = ((trav_pred == cls_id) & (trav_gt != cls_id) & valid_trav).sum().float()
        fn = ((trav_pred != cls_id) & (trav_gt == cls_id) & valid_trav).sum().float()
        denom = 2.0 * tp + fp + fn
        if denom > 0:
            f1_scores.append(float((2.0 * tp / denom).item()))
    trav_macro_f1 = sum(f1_scores) / max(len(f1_scores), 1)

    # Expected Calibration Error (ECE) on observed occupancy predictions
    conf = torch.where(occ_pred, occ_prob, 1.0 - occ_prob)[obs_mask]
    correct = (occ_pred == occ_gt)[obs_mask].float()
    ece = 0.0
    if conf.numel() > 0:
        bin_edges = torch.linspace(0.5, 1.0, num_ece_bins + 1, device=conf.device)
        total_n = float(conf.numel())
        for b in range(num_ece_bins):
            in_bin = (conf >= bin_edges[b]) & (conf <= bin_edges[b + 1] if b == num_ece_bins - 1 else conf < bin_edges[b + 1])
            cnt = int(in_bin.sum().item())
            if cnt > 0:
                acc_b = float(correct[in_bin].mean().item())
                conf_b = float(conf[in_bin].mean().item())
                ece += (cnt / total_n) * abs(acc_b - conf_b)

    # Geodesic SE(3) residual error
    T_res = se3_exp(preds["pred_xi"].float()) @ se3_inverse(se3_exp(targets["xi_target"].float()))
    xi_res = se3_log(T_res)
    trans_err_cm = float(torch.linalg.norm(xi_res[:, :3], dim=-1).mean().item() * 100.0)
    rot_err_deg = float(torch.linalg.norm(xi_res[:, 3:], dim=-1).mean().item() * (180.0 / math.pi))

    return {
        "occ_iou": occ_iou,
        "trav_macro_f1": trav_macro_f1,
        "ece": ece,
        "se3_trans_err_cm": trans_err_cm,
        "se3_rot_err_deg": rot_err_deg,
    }


class BevMetricAccumulator:
    """Dataset-level (not batch-averaged) BEV + SE(3) metrics.

    Confusion counts are summed over every evaluated cell before IoU / F1 / ECE are formed, so
    results do not depend on batch size or batch composition. Definitions match the C++
    TensorRT parity evaluator in `csrc/tests/trt_e2e_bench.cpp` (occupancy: logit > 0 on observed
    cells; traversability: argmax over cells with label != 255).
    """

    def __init__(self, num_ece_bins: int = 10) -> None:
        self.num_ece_bins = num_ece_bins
        self.occ_inter = 0.0
        self.occ_union = 0.0
        self.occ_tp = 0.0
        self.occ_fp = 0.0
        self.occ_fn = 0.0
        self.trav_tp = [0.0, 0.0, 0.0]
        self.trav_fp = [0.0, 0.0, 0.0]
        self.trav_fn = [0.0, 0.0, 0.0]
        self.ece_cnt = torch.zeros(num_ece_bins, dtype=torch.float64)
        self.ece_conf = torch.zeros(num_ece_bins, dtype=torch.float64)
        self.ece_corr = torch.zeros(num_ece_bins, dtype=torch.float64)
        self.rot_err_deg: list[float] = []
        self.trans_err_cm: list[float] = []
        self.num_frames = 0

    @torch.no_grad()
    def update(self, preds: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> None:
        obs = targets["observed_mask"].bool()
        occ_prob = torch.sigmoid(preds["occupancy_logits"].squeeze(1).float())
        occ_pred = occ_prob > 0.5
        occ_gt = targets["occupancy"].float() > 0.5
        self.occ_inter += float((occ_pred & occ_gt & obs).sum().item())
        self.occ_union += float(((occ_pred | occ_gt) & obs).sum().item())
        self.occ_tp += float((occ_pred & occ_gt & obs).sum().item())
        self.occ_fp += float((occ_pred & ~occ_gt & obs).sum().item())
        self.occ_fn += float((~occ_pred & occ_gt & obs).sum().item())

        trav_pred = torch.argmax(preds["traversability_logits"].float(), dim=1)
        trav_gt = targets["traversability"].long()
        valid = trav_gt != 255
        for c in range(3):
            p = (trav_pred == c) & valid
            g = (trav_gt == c) & valid
            self.trav_tp[c] += float((p & g).sum().item())
            self.trav_fp[c] += float((p & ~g).sum().item())
            self.trav_fn[c] += float((~p & g).sum().item())

        conf = torch.where(occ_pred, occ_prob, 1.0 - occ_prob)[obs].double().cpu()
        corr = (occ_pred == occ_gt)[obs].double().cpu()
        if conf.numel() > 0:
            idx = torch.clamp(((conf - 0.5) / 0.5 * self.num_ece_bins).long(), 0, self.num_ece_bins - 1)
            self.ece_cnt += torch.bincount(idx, minlength=self.num_ece_bins).double()
            self.ece_conf += torch.bincount(idx, weights=conf, minlength=self.num_ece_bins)
            self.ece_corr += torch.bincount(idx, weights=corr, minlength=self.num_ece_bins)

        T_res = se3_exp(preds["pred_xi"].float()) @ se3_inverse(se3_exp(targets["xi_target"].float()))
        xi_res = se3_log(T_res)
        self.trans_err_cm += (torch.linalg.norm(xi_res[:, :3], dim=-1) * 100.0).cpu().tolist()
        self.rot_err_deg += (torch.linalg.norm(xi_res[:, 3:], dim=-1) * (180.0 / math.pi)).cpu().tolist()
        self.num_frames += int(obs.shape[0])

    def merge(self, other: "BevMetricAccumulator") -> "BevMetricAccumulator":
        """Pool another accumulator's counts into this one (returns self)."""
        self.occ_inter += other.occ_inter
        self.occ_union += other.occ_union
        self.occ_tp += other.occ_tp
        self.occ_fp += other.occ_fp
        self.occ_fn += other.occ_fn
        for c in range(3):
            self.trav_tp[c] += other.trav_tp[c]
            self.trav_fp[c] += other.trav_fp[c]
            self.trav_fn[c] += other.trav_fn[c]
        self.ece_cnt += other.ece_cnt
        self.ece_conf += other.ece_conf
        self.ece_corr += other.ece_corr
        self.rot_err_deg += other.rot_err_deg
        self.trans_err_cm += other.trans_err_cm
        self.num_frames += other.num_frames
        return self

    def compute(self) -> dict[str, float]:
        f1 = []
        per_cls = {}
        for c, name in enumerate(("free", "rough", "hazard")):
            denom = 2.0 * self.trav_tp[c] + self.trav_fp[c] + self.trav_fn[c]
            if denom > 0:
                v = 2.0 * self.trav_tp[c] / denom
                f1.append(v)
                per_cls[f"trav_f1_{name}"] = round(v, 4)
        total = float(self.ece_cnt.sum().item())
        ece = 0.0
        if total > 0:
            nz = self.ece_cnt > 0
            acc = self.ece_corr[nz] / self.ece_cnt[nz]
            cf = self.ece_conf[nz] / self.ece_cnt[nz]
            ece = float(((self.ece_cnt[nz] / total) * (acc - cf).abs()).sum().item())

        def _pct(xs: list[float], q: float) -> float:
            if not xs:
                return 0.0
            return float(torch.quantile(torch.tensor(xs, dtype=torch.float64), q).item())

        rot = self.rot_err_deg
        trans = self.trans_err_cm
        out = {
            "num_frames": self.num_frames,
            "occ_iou": round(self.occ_inter / max(self.occ_union, 1.0), 4),
            "occ_precision": round(self.occ_tp / max(self.occ_tp + self.occ_fp, 1.0), 4),
            "occ_recall": round(self.occ_tp / max(self.occ_tp + self.occ_fn, 1.0), 4),
            "trav_macro_f1": round(sum(f1) / max(len(f1), 1), 4),
            **per_cls,
            "ece": round(ece, 4),
            "se3_rot_err_deg_mean": round(sum(rot) / max(len(rot), 1), 4),
            "se3_rot_err_deg_median": round(_pct(rot, 0.5), 4),
            "se3_rot_err_deg_p95": round(_pct(rot, 0.95), 4),
            "se3_trans_err_cm_mean": round(sum(trans) / max(len(trans), 1), 4),
            "se3_trans_err_cm_median": round(_pct(trans, 0.5), 4),
            "se3_trans_err_cm_p95": round(_pct(trans, 0.95), 4),
        }
        return out
