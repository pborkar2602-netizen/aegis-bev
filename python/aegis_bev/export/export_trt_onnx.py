"""Export AegisBevNet to ONNX with the custom `BevScatterPluginV3` TensorRT 10 node.

Instead of exporting brittle scatter/grid_sample subgraphs that fail TensorRT FP16
or bake static extrinsics, `AegisTrtExportWrapper` emits a single custom ONNX node
(`BevScatterPluginV3`, domain `aegis`) carrying all 13 `BevScatterParams` attributes
and taking live `T_cam_from_lidar` (B, 4, 4) as a dynamic runtime tensor input.
"""

from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn

from ..models.aegis_net import AegisBevNet, AegisModelConfig, compute_point_features_9d


class _BevScatterPluginV3Op(torch.autograd.Function):
    """Symbolic ONNX bridge for `aegis_bev::BevScatterPluginV3`."""

    @staticmethod
    def symbolic(
        g: torch.Graph,
        encoded_pts: torch.Value,
        points_xyzi: torch.Value,
        point_valid_mask: torch.Value,
        cam_mu: torch.Value,
        cam_log_var: torch.Value,
        T_cam_from_lidar: torch.Value,
        K_cam: torch.Value,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        z_min: float,
        z_max: float,
        resolution: float,
        grid_h: int,
        grid_w: int,
        image_h: int,
        image_w: int,
        default_ground_z: float,
        log_var_max: float,
    ) -> tuple[torch.Value, ...]:
        outs = g.op(
            "aegis::BevScatterPluginV3",
            encoded_pts,
            points_xyzi,
            point_valid_mask,
            cam_mu,
            cam_log_var,
            T_cam_from_lidar,
            K_cam,
            x_min_f=float(x_min),
            x_max_f=float(x_max),
            y_min_f=float(y_min),
            y_max_f=float(y_max),
            z_min_f=float(z_min),
            z_max_f=float(z_max),
            resolution_f=float(resolution),
            grid_h_i=int(grid_h),
            grid_w_i=int(grid_w),
            image_h_i=int(image_h),
            image_w_i=int(image_w),
            default_ground_z_f=float(default_ground_z),
            log_var_max_f=float(log_var_max),
            outputs=5,
        )
        # Propagate known (B, C, grid_h, grid_w) and (B, 1, grid_h, grid_w) shapes to downstream ONNX ops
        pts_type = encoded_pts.type()
        batch_dim = pts_type.sizes()[0] if pts_type.sizes() is not None else None
        chan_dim = pts_type.sizes()[2] if pts_type.sizes() is not None else 64
        feat_type = pts_type.with_sizes([batch_dim, chan_dim, int(grid_h), int(grid_w)])
        mask_type = pts_type.with_sizes([batch_dim, 1, int(grid_h), int(grid_w)])
        outs[0].setType(feat_type)
        outs[1].setType(feat_type)
        outs[2].setType(feat_type)
        outs[3].setType(mask_type)
        outs[4].setType(mask_type)
        return outs

    @staticmethod
    def forward(
        ctx: object,
        encoded_pts: torch.Tensor,
        points_xyzi: torch.Tensor,
        point_valid_mask: torch.Tensor,
        cam_mu: torch.Tensor,
        cam_log_var: torch.Tensor,
        T_cam_from_lidar: torch.Tensor,
        K_cam: torch.Tensor,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        z_min: float,
        z_max: float,
        resolution: float,
        grid_h: int,
        grid_w: int,
        image_h: int,
        image_w: int,
        default_ground_z: float,
        log_var_max: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, C = encoded_pts.shape
        device = encoded_pts.device
        dtype = encoded_pts.dtype
        lidar_bev = torch.zeros((B, C, grid_h, grid_w), dtype=dtype, device=device)
        cam_bev_mu = torch.zeros((B, C, grid_h, grid_w), dtype=dtype, device=device)
        cam_bev_lv = torch.full((B, C, grid_h, grid_w), log_var_max, dtype=dtype, device=device)
        pillar_hit = torch.zeros((B, 1, grid_h, grid_w), dtype=dtype, device=device)
        in_frustum = torch.zeros((B, 1, grid_h, grid_w), dtype=dtype, device=device)
        return lidar_bev, cam_bev_mu, cam_bev_lv, pillar_hit, in_frustum


class AegisTrtExportWrapper(nn.Module):
    """ONNX-traceable wrapper around a trained `AegisBevNet`."""

    def __init__(self, model: AegisBevNet, image_hw: tuple[int, int] = (480, 640)) -> None:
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg: AegisModelConfig = self.model.cfg
        bev = cfg.bev

        cam_mu, cam_log_var = self.model.cam_backbone(rgb)

        # Identical 9D point features to training (zero train-vs-deploy skew)
        pt_feats_9d, _, _ = compute_point_features_9d(
            points_xyzi, point_valid_mask, bev, cfg.default_ground_z_m
        )
        encoded_pts = self.model.bev_scatter_frustum.point_encoder(pt_feats_9d.to(cam_mu.dtype))

        (
            lidar_bev_raw,
            cam_bev_mu,
            cam_bev_log_var,
            pillar_hit_mask,
            in_frustum_mask,
        ) = _BevScatterPluginV3Op.apply(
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
            pillar_hit_mask > 0.5,
            lidar_s_pred,
            torch.full_like(lidar_s_pred, cfg.log_var_max),
        )

        fused_bev, fused_log_var, cam_trust_map = self.model.fusion(
            cam_mu=cam_bev_mu,
            cam_log_var=cam_bev_log_var,
            lidar_mu=lidar_mu,
            lidar_log_var=lidar_log_var,
        )

        pred_xi = self.model.decalib_head(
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
            cam_trust_map,
        )


def export_aegis_onnx(
    model: AegisBevNet,
    onnx_path: str | Path,
    image_hw: tuple[int, int] = (480, 640),
    num_points: int = 16384,
    opset_version: int = 17,
) -> Path:
    """Export `AegisBevNet` to an ONNX file with dynamic batch & dynamic point-count axes."""
    model.eval()
    wrapper = AegisTrtExportWrapper(model, image_hw=image_hw).eval()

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
            "cam_trust_weight": {0: "batch"},
        },
        dynamo=False,
    )
    return out_path
