#pragma once

#include <cstdint>

namespace aegis4d {

struct GaussianBuffers {
    const float* d_xyz;      // (G, 3)
    const float* d_rgb;      // (G, 3)
    const float* d_scale;    // (G,)
    const float* d_opacity;  // (G,)
    int32_t num_gaussians;
};

struct CameraIntrinsics {
    float fx, fy, cx, cy;
    int32_t width, height;
};

// Render all G Gaussians into d_rgb_out (3, H, W) and d_alpha_out (1, H, W)
// d_accum must be preallocated with size 4 * H * W floats (R, G, B, W).
void launch_splat_3dgs_forward(
    const GaussianBuffers& g,
    const float* d_T_cw_3x4,
    const CameraIntrinsics& cam,
    float* d_accum_4hw,
    float* d_rgb_out_3hw,
    float* d_alpha_out_hw,
    void* cuda_stream = nullptr);

// Compute analytical 6-DoF se(3) gradient dL/d_xi[6] = [tx, ty, tz, rx, ry, rz]
// and scalar masked L1 loss over all G Gaussians.
// d_grad_xi_7 must be preallocated with 7 floats: [g0..g5, loss_sum_and_count_packed -> 6 grads + loss_sum + count (8 floats)].
void launch_splat_3dgs_pose_grad(
    const GaussianBuffers& g,
    const float* d_T_cw_3x4,
    const CameraIntrinsics& cam,
    const float* d_rgb_pred_3hw,
    const float* d_alpha_hw,
    const float* d_rgb_tgt_3hw,
    const float* d_accum_4hw,
    float* d_grad_xi_8,
    void* cuda_stream = nullptr);

// Stage 1: Evaluate inverse-depth NCC & 6-DoF gradient on GPU over N LiDAR points.
// d_stats_12 accumulates [n_fov, sum_x, sum_y, sum_xx, sum_yy, sum_xy, g0..g5].
void launch_depth_ncc_stage1(
    const float* d_pts_xyz_3n,
    const float* d_edge_w_n,
    int32_t num_pts,
    const float* d_T_cl_3x4,
    const CameraIntrinsics& cam,
    const float* d_inv_depth_hw,
    float* d_stats_12,
    void* cuda_stream = nullptr);

}  // namespace aegis4d
