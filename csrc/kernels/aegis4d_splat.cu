#include "aegis4d_splat.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

namespace aegis4d {

namespace {

__global__ void splat_accumulate_kernel(
    const float* __restrict__ xyz,
    const float* __restrict__ rgb,
    const float* __restrict__ scale,
    const float* __restrict__ opacity,
    int32_t G,
    const float* __restrict__ T_cw,  // 12 floats row-major 3x4
    CameraIntrinsics cam,
    float* __restrict__ accum_4hw) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= G) return;

    const float x = xyz[idx * 3 + 0];
    const float y = xyz[idx * 3 + 1];
    const float z = xyz[idx * 3 + 2];

    const float xc = T_cw[0] * x + T_cw[1] * y + T_cw[2] * z + T_cw[3];
    const float yc = T_cw[4] * x + T_cw[5] * y + T_cw[6] * z + T_cw[7];
    const float zc = T_cw[8] * x + T_cw[9] * y + T_cw[10] * z + T_cw[11];
    if (zc <= 0.5f) return;

    const float inv_z = 1.0f / zc;
    const float u = cam.fx * (xc * inv_z) + cam.cx;
    const float v = cam.fy * (yc * inv_z) + cam.cy;

    float sig = scale[idx] * cam.fx * inv_z;
    sig = fminf(fmaxf(sig, 0.85f), 5.5f);
    const float inv_2var = 0.5f / (sig * sig);
    const int rad = static_cast<int>(ceilf(2.3f * sig));

    const int u0 = max(0, static_cast<int>(floorf(u)) - rad);
    const int u1 = min(cam.width - 1, static_cast<int>(ceilf(u)) + rad);
    const int v0 = max(0, static_cast<int>(floorf(v)) - rad);
    const int v1 = min(cam.height - 1, static_cast<int>(ceilf(v)) + rad);
    if (u0 > u1 || v0 > v1) return;

    const float op = fminf(fmaxf(opacity[idx], 0.05f), 0.98f);
    const float r_c = rgb[idx * 3 + 0];
    const float g_c = rgb[idx * 3 + 1];
    const float b_c = rgb[idx * 3 + 2];
    const int hw = cam.width * cam.height;

    for (int py = v0; py <= v1; ++py) {
        const float dy = static_cast<float>(py) - v;
        const float dy2 = dy * dy;
        const int row_off = py * cam.width;
        for (int px = u0; px <= u1; ++px) {
            const float dx = static_cast<float>(px) - u;
            const float d2 = dx * dx + dy2;
            const float w = __expf(-d2 * inv_2var) * op;
            if (w < 1e-4f) continue;
            const int p = row_off + px;
            atomicAdd(&accum_4hw[0 * hw + p], w * r_c);
            atomicAdd(&accum_4hw[1 * hw + p], w * g_c);
            atomicAdd(&accum_4hw[2 * hw + p], w * b_c);
            atomicAdd(&accum_4hw[3 * hw + p], w);
        }
    }
}

__global__ void splat_normalize_kernel(
    int32_t hw,
    const float* __restrict__ accum_4hw,
    float* __restrict__ rgb_out_3hw,
    float* __restrict__ alpha_out_hw) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= hw) return;
    const float w_sum = accum_4hw[3 * hw + p];
    const float alpha = fminf(fmaxf(1.0f - __expf(-w_sum), 0.0f), 1.0f);
    const float inv_w = (w_sum > 1e-6f) ? (alpha / w_sum) : 0.0f;
    rgb_out_3hw[0 * hw + p] = accum_4hw[0 * hw + p] * inv_w;
    rgb_out_3hw[1 * hw + p] = accum_4hw[1 * hw + p] * inv_w;
    rgb_out_3hw[2 * hw + p] = accum_4hw[2 * hw + p] * inv_w;
    alpha_out_hw[p] = alpha;
}

__global__ void splat_pose_grad_kernel(
    const float* __restrict__ xyz,
    const float* __restrict__ rgb,
    const float* __restrict__ scale,
    const float* __restrict__ opacity,
    int32_t G,
    const float* __restrict__ T_cw,
    CameraIntrinsics cam,
    const float* __restrict__ rgb_pred_3hw,
    const float* __restrict__ alpha_hw,
    const float* __restrict__ rgb_tgt_3hw,
    const float* __restrict__ accum_4hw,
    float* __restrict__ grad_xi_8) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= G) return;

    const float x = xyz[idx * 3 + 0];
    const float y = xyz[idx * 3 + 1];
    const float z = xyz[idx * 3 + 2];

    const float xc = T_cw[0] * x + T_cw[1] * y + T_cw[2] * z + T_cw[3];
    const float yc = T_cw[4] * x + T_cw[5] * y + T_cw[6] * z + T_cw[7];
    const float zc = T_cw[8] * x + T_cw[9] * y + T_cw[10] * z + T_cw[11];
    if (zc <= 0.5f) return;

    const float inv_z = 1.0f / zc;
    const float u = cam.fx * (xc * inv_z) + cam.cx;
    const float v = cam.fy * (yc * inv_z) + cam.cy;

    float sig = scale[idx] * cam.fx * inv_z;
    sig = fminf(fmaxf(sig, 0.85f), 5.5f);
    const float inv_2var = 0.5f / (sig * sig);
    const int rad = static_cast<int>(ceilf(2.0f * sig));

    const int u0 = max(0, static_cast<int>(floorf(u)) - rad);
    const int u1 = min(cam.width - 1, static_cast<int>(ceilf(u)) + rad);
    const int v0 = max(0, static_cast<int>(floorf(v)) - rad);
    const int v1 = min(cam.height - 1, static_cast<int>(ceilf(v)) + rad);
    if (u0 > u1 || v0 > v1) return;

    const float op = fminf(fmaxf(opacity[idx], 0.05f), 0.98f);
    const float r_c = rgb[idx * 3 + 0];
    const float g_c = rgb[idx * 3 + 1];
    const float b_c = rgb[idx * 3 + 2];
    const int hw = cam.width * cam.height;

    float dL_du = 0.0f;
    float dL_dv = 0.0f;

    for (int py = v0; py <= v1; ++py) {
        const float dy = static_cast<float>(py) - v;
        const float dy2 = dy * dy;
        const int row_off = py * cam.width;
        for (int px = u0; px <= u1; ++px) {
            const int p = row_off + px;
            const float alp = alpha_hw[p];
            if (alp < 0.25f) continue;

            const float w_sum = fmaxf(accum_4hw[3 * hw + p], 1e-5f);
            const float dx = static_cast<float>(px) - u;
            const float d2 = dx * dx + dy2;
            const float w = __expf(-d2 * inv_2var) * op;
            if (w < 1e-4f) continue;

            // L1 derivative sign wrt rgb_pred
            const float pr = rgb_pred_3hw[0 * hw + p];
            const float pg = rgb_pred_3hw[1 * hw + p];
            const float pb = rgb_pred_3hw[2 * hw + p];
            const float tr = rgb_tgt_3hw[0 * hw + p];
            const float tg = rgb_tgt_3hw[1 * hw + p];
            const float tb = rgb_tgt_3hw[2 * hw + p];

            const float sr = (pr >= tr) ? 1.0f : -1.0f;
            const float sg = (pg >= tg) ? 1.0f : -1.0f;
            const float sb = (pb >= tb) ? 1.0f : -1.0f;

            // dL/dw_g ≈ (s_c * (c_g - pr_c) / w_sum)
            const float dL_dw = (sr * (r_c - pr) + sg * (g_c - pg) + sb * (b_c - pb)) / (3.0f * w_sum);
            // dw / du = w * 2 * (px - u) * inv_2var = w * dx / sig^2
            const float factor = dL_dw * w * (2.0f * inv_2var);
            dL_du += factor * dx;
            dL_dv += factor * dy;
        }
    }

    // Chain rule through camera projection + left-perturbation se(3):
    // pc' = pc + xi_t + xi_r x pc
    const float du_dxc = cam.fx * inv_z;
    const float du_dzc = -cam.fx * xc * inv_z * inv_z;
    const float dv_dyc = cam.fy * inv_z;
    const float dv_dzc = -cam.fy * yc * inv_z * inv_z;

    const float g_xc = dL_du * du_dxc;
    const float g_yc = dL_dv * dv_dyc;
    const float g_zc = dL_du * du_dzc + dL_dv * dv_dzc;

    // [tx, ty, tz, rx, ry, rz] where d_pc = t + r x pc
    const float g_rx = g_yc * (-zc) + g_zc * yc;
    const float g_ry = g_xc * zc + g_zc * (-xc);
    const float g_rz = g_xc * (-yc) + g_yc * xc;

    atomicAdd(&grad_xi_8[0], g_xc);
    atomicAdd(&grad_xi_8[1], g_yc);
    atomicAdd(&grad_xi_8[2], g_zc);
    atomicAdd(&grad_xi_8[3], g_rx);
    atomicAdd(&grad_xi_8[4], g_ry);
    atomicAdd(&grad_xi_8[5], g_rz);
}

__global__ void l1_loss_kernel(
    int32_t hw,
    const float* __restrict__ rgb_pred_3hw,
    const float* __restrict__ alpha_hw,
    const float* __restrict__ rgb_tgt_3hw,
    float* __restrict__ grad_xi_8) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= hw) return;
    if (alpha_hw[p] < 0.25f) return;
    const float l1 = (fabsf(rgb_pred_3hw[0 * hw + p] - rgb_tgt_3hw[0 * hw + p]) +
                      fabsf(rgb_pred_3hw[1 * hw + p] - rgb_tgt_3hw[1 * hw + p]) +
                      fabsf(rgb_pred_3hw[2 * hw + p] - rgb_tgt_3hw[2 * hw + p])) / 3.0f;
    atomicAdd(&grad_xi_8[6], l1);
    atomicAdd(&grad_xi_8[7], 1.0f);
}

__global__ void depth_ncc_stage1_kernel(
    const float* __restrict__ pts_3n,
    const float* __restrict__ edge_w_n,
    int32_t N,
    const float* __restrict__ T_cl,
    CameraIntrinsics cam,
    const float* __restrict__ inv_depth_hw,
    float* __restrict__ stats_12) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const float x = pts_3n[i * 3 + 0];
    const float y = pts_3n[i * 3 + 1];
    const float z = pts_3n[i * 3 + 2];
    const float xc = T_cl[0] * x + T_cl[1] * y + T_cl[2] * z + T_cl[3];
    const float yc = T_cl[4] * x + T_cl[5] * y + T_cl[6] * z + T_cl[7];
    const float zc = T_cl[8] * x + T_cl[9] * y + T_cl[10] * z + T_cl[11];
    if (zc <= 0.5f) return;

    const float inv_z = 1.0f / zc;
    const float u = cam.fx * (xc * inv_z) + cam.cx;
    const float v = cam.fy * (yc * inv_z) + cam.cy;
    if (u < 1.0f || u > static_cast<float>(cam.width - 2) ||
        v < 1.0f || v > 0.85f * static_cast<float>(cam.height)) {
        return;
    }

    const int u0 = static_cast<int>(floorf(u));
    const int v0 = static_cast<int>(floorf(v));
    const float du = u - static_cast<float>(u0);
    const float dv = v - static_cast<float>(v0);

    const int row0 = v0 * cam.width;
    const int row1 = (v0 + 1) * cam.width;
    const float d00 = inv_depth_hw[row0 + u0];
    const float d10 = inv_depth_hw[row0 + u0 + 1];
    const float d01 = inv_depth_hw[row1 + u0];
    const float d11 = inv_depth_hw[row1 + u0 + 1];

    const float d_cam = (1.0f - dv) * ((1.0f - du) * d00 + du * d10) + dv * ((1.0f - du) * d01 + du * d11);
    const float dd_du = (1.0f - dv) * (d10 - d00) + dv * (d11 - d01);
    const float dd_dv = (1.0f - du) * (d01 - d00) + du * (d11 - d10);

    const float w = 1.0f + 2.0f * edge_w_n[i];
    const float d_lid = inv_z;

    atomicAdd(&stats_12[0], w);
    atomicAdd(&stats_12[1], w * d_lid);
    atomicAdd(&stats_12[2], w * d_cam);
    atomicAdd(&stats_12[3], w * d_lid * d_lid);
    atomicAdd(&stats_12[4], w * d_cam * d_cam);
    atomicAdd(&stats_12[5], w * d_lid * d_cam);

    // Local gradient proxy of -(d_lid * dd_du, d_lid * dd_dv)
    const float g_u = -w * d_lid * dd_du;
    const float g_v = -w * d_lid * dd_dv;
    const float g_xc = g_u * cam.fx * inv_z;
    const float g_yc = g_v * cam.fy * inv_z;
    const float g_zc = g_u * (-cam.fx * xc * inv_z * inv_z) + g_v * (-cam.fy * yc * inv_z * inv_z);

    atomicAdd(&stats_12[6], g_xc);
    atomicAdd(&stats_12[7], g_yc);
    atomicAdd(&stats_12[8], g_zc);
    atomicAdd(&stats_12[9], g_yc * (-zc) + g_zc * yc);
    atomicAdd(&stats_12[10], g_xc * zc + g_zc * (-xc));
    atomicAdd(&stats_12[11], g_xc * (-yc) + g_yc * xc);
}

}  // namespace

void launch_splat_3dgs_forward(
    const GaussianBuffers& g,
    const float* d_T_cw_3x4,
    const CameraIntrinsics& cam,
    float* d_accum_4hw,
    float* d_rgb_out_3hw,
    float* d_alpha_out_hw,
    void* cuda_stream) {
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const int hw = cam.width * cam.height;
    cudaMemsetAsync(d_accum_4hw, 0, static_cast<size_t>(4 * hw) * sizeof(float), stream);

    const int threads = 256;
    const int blocks_g = (g.num_gaussians + threads - 1) / threads;
    if (blocks_g > 0) {
        splat_accumulate_kernel<<<blocks_g, threads, 0, stream>>>(
            g.d_xyz, g.d_rgb, g.d_scale, g.d_opacity, g.num_gaussians, d_T_cw_3x4, cam, d_accum_4hw);
    }
    const int blocks_p = (hw + threads - 1) / threads;
    if (blocks_p > 0) {
        splat_normalize_kernel<<<blocks_p, threads, 0, stream>>>(
            hw, d_accum_4hw, d_rgb_out_3hw, d_alpha_out_hw);
    }
}

void launch_splat_3dgs_pose_grad(
    const GaussianBuffers& g,
    const float* d_T_cw_3x4,
    const CameraIntrinsics& cam,
    const float* d_rgb_pred_3hw,
    const float* d_alpha_hw,
    const float* d_rgb_tgt_3hw,
    const float* d_accum_4hw,
    float* d_grad_xi_8,
    void* cuda_stream) {
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const int hw = cam.width * cam.height;
    cudaMemsetAsync(d_grad_xi_8, 0, 8 * sizeof(float), stream);

    const int threads = 256;
    const int blocks_g = (g.num_gaussians + threads - 1) / threads;
    if (blocks_g > 0) {
        splat_pose_grad_kernel<<<blocks_g, threads, 0, stream>>>(
            g.d_xyz, g.d_rgb, g.d_scale, g.d_opacity, g.num_gaussians, d_T_cw_3x4, cam,
            d_rgb_pred_3hw, d_alpha_hw, d_rgb_tgt_3hw, d_accum_4hw, d_grad_xi_8);
    }
    const int blocks_p = (hw + threads - 1) / threads;
    if (blocks_p > 0) {
        l1_loss_kernel<<<blocks_p, threads, 0, stream>>>(
            hw, d_rgb_pred_3hw, d_alpha_hw, d_rgb_tgt_3hw, d_grad_xi_8);
    }
}

void launch_depth_ncc_stage1(
    const float* d_pts_xyz_3n,
    const float* d_edge_w_n,
    int32_t num_pts,
    const float* d_T_cl_3x4,
    const CameraIntrinsics& cam,
    const float* d_inv_depth_hw,
    float* d_stats_12,
    void* cuda_stream) {
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    cudaMemsetAsync(d_stats_12, 0, 12 * sizeof(float), stream);
    const int threads = 256;
    const int blocks = (num_pts + threads - 1) / threads;
    if (blocks > 0) {
        depth_ncc_stage1_kernel<<<blocks, threads, 0, stream>>>(
            d_pts_xyz_3n, d_edge_w_n, num_pts, d_T_cl_3x4, cam, d_inv_depth_hw, d_stats_12);
    }
}

}  // namespace aegis4d
