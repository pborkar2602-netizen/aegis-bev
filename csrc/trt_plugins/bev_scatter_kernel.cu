#include "bev_scatter_plugin.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace aegis_bev {
namespace {

template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ float from_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half(v);
}

// Kernel 2A: Scatter per-point features into FP32 BEV accumulators using warp-level
// __match_any_sync / __shfl_down_sync reduction on sm_75+ to slash atomic contention
// when dense floor/wall points hit the same BEV pillar.
template <typename FeatT>
__global__ void scatter_points_to_bev_kernel(
    const FeatT* __restrict__ encoded_pts,      // (B, N, C)
    const float* __restrict__ points_xyzi,      // (B, N, 4)
    const uint8_t* __restrict__ valid_mask,     // (B, N)
    float* __restrict__ feat_sum_ws,            // (B, H*W, C) FP32
    float* __restrict__ z_sum_ws,               // (B, H*W) FP32
    float* __restrict__ hit_cnt_ws,             // (B, H*W) FP32
    int32_t B,
    int32_t N,
    int32_t C,
    BevScatterParams p
) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t total_pts = B * N;
    const int32_t lane = threadIdx.x & 31;

    int32_t b = 0;
    int32_t cell = -1;
    bool valid = false;
    float z_val = 0.0f;

    if (idx < total_pts) {
        b = idx / N;
        if (valid_mask[idx] != 0) {
            const float4 pt = reinterpret_cast<const float4*>(points_xyzi)[idx];
            const float x = pt.x;
            const float y = pt.y;
            z_val = pt.z;

            if (x >= p.x_min && x < p.x_max &&
                y >= p.y_min && y < p.y_max &&
                z_val >= p.z_min && z_val <= p.z_max) {
                const int32_t ix = static_cast<int32_t>(floorf((x - p.x_min) / p.resolution));
                const int32_t iy = static_cast<int32_t>(floorf((y - p.y_min) / p.resolution));
                if (ix >= 0 && ix < p.grid_h && iy >= 0 && iy < p.grid_w) {
                    cell = ix * p.grid_w + iy;
                    valid = true;
                }
            }
        }
    }

    const int32_t num_cells = p.grid_h * p.grid_w;
    const int32_t global_cell = valid ? (b * num_cells + cell) : -1;

    // Unified single-PC warp-aggregated reduction (Turing sm_75 ITS safe: no diverged __shfl_sync).
    // All active lanes in `peers` execute the exact same shuffle sequence, slashing global
    // atomicAdd traffic by up to 32x on dense floor/wall pillars.
    const unsigned active = __activemask();
    const unsigned peers = valid ? __match_any_sync(active, global_cell) : 0U;
    const int32_t leader = valid ? (__ffs(peers) - 1) : -1;

    if (valid) {
        // 1. Reduce scalar z_val and hit count across warp peers
        // Iterate bit positions of `peers` identically on all lanes in `peers`.
        float z_sum_peers = 0.0f;
        float cnt_peers = 0.0f;
        unsigned m = peers;
        while (m != 0U) {
            const int32_t src_lane = __ffs(m) - 1;
            z_sum_peers += __shfl_sync(peers, z_val, src_lane);
            cnt_peers += 1.0f;
            m &= (m - 1U);
        }
        if (lane == leader) {
            atomicAdd(&z_sum_ws[global_cell], z_sum_peers);
            atomicAdd(&hit_cnt_ws[global_cell], cnt_peers);
        }

        // 2. Reduce all C feature channels across warp peers before a single leader atomicAdd
        const FeatT* pt_feat = encoded_pts + static_cast<size_t>(idx) * C;
        float* dst = feat_sum_ws + static_cast<size_t>(global_cell) * C;
        for (int32_t c = 0; c < C; ++c) {
            const float f_val = to_float(pt_feat[c]);
            float f_sum = 0.0f;
            unsigned mc = peers;
            while (mc != 0U) {
                const int32_t src_lane = __ffs(mc) - 1;
                f_sum += __shfl_sync(peers, f_val, src_lane);
                mc &= (mc - 1U);
            }
            if (lane == leader) {
                atomicAdd(&dst[c], f_sum);
            }
        }
    }
}

// Kernel 2B: Normalize BEV pillar means, project pillar centroids via live T_cam_from_lidar
// and K_cam, and bilinearly sample 2D (cam_mu, cam_log_var) into BEV space.
template <typename FeatT>
__global__ void normalize_and_lift_frustum_kernel(
    const float* __restrict__ feat_sum_ws,       // (B, H*W, C)
    const float* __restrict__ z_sum_ws,          // (B, H*W)
    const float* __restrict__ hit_cnt_ws,        // (B, H*W)
    const FeatT* __restrict__ cam_mu,            // (B, C, Hf, Wf)
    const FeatT* __restrict__ cam_log_var,       // (B, C, Hf, Wf)
    const float* __restrict__ T_cam_from_lidar,  // (B, 4, 4)
    const float* __restrict__ K_cam,             // (B, 3, 3)
    FeatT* __restrict__ lidar_bev_out,           // (B, C, H, W)
    FeatT* __restrict__ cam_bev_mu_out,          // (B, C, H, W)
    FeatT* __restrict__ cam_bev_log_var_out,     // (B, C, H, W)
    FeatT* __restrict__ pillar_hit_mask_out,     // (B, 1, H, W)
    FeatT* __restrict__ in_frustum_mask_out,     // (B, 1, H, W)
    int32_t B,
    int32_t C,
    int32_t Hf,
    int32_t Wf,
    BevScatterParams p
) {
    const int32_t num_cells = p.grid_h * p.grid_w;
    const int32_t global_cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_cell >= B * num_cells) {
        return;
    }

    const int32_t b = global_cell / num_cells;
    const int32_t cell = global_cell % num_cells;
    const int32_t ix = cell / p.grid_w;
    const int32_t iy = cell % p.grid_w;

    const float cnt = hit_cnt_ws[global_cell];
    const bool has_hits = (cnt > 0.5f);
    const float inv_cnt = has_hits ? (1.0f / cnt) : 0.0f;
    const float mean_z = has_hits ? (z_sum_ws[global_cell] * inv_cnt) : p.default_ground_z;

    pillar_hit_mask_out[global_cell] = from_float<FeatT>(has_hits ? 1.0f : 0.0f);

    // 1. Write normalized LiDAR BEV channels (B, C, H, W)
    const float* src_feat = feat_sum_ws + static_cast<size_t>(global_cell) * C;
    for (int32_t c = 0; c < C; ++c) {
        const size_t out_idx = (static_cast<size_t>(b) * C + c) * num_cells + cell;
        lidar_bev_out[out_idx] = from_float<FeatT>(has_hits ? (src_feat[c] * inv_cnt) : 0.0f);
    }

    // 2. Project pillar anchor (cx, cy, mean_z) through dynamic T_cam_from_lidar & K_cam
    const float cx_lidar = p.x_min + (static_cast<float>(ix) + 0.5f) * p.resolution;
    const float cy_lidar = p.y_min + (static_cast<float>(iy) + 0.5f) * p.resolution;

    const float* T = T_cam_from_lidar + b * 16;
    const float xc = T[0] * cx_lidar + T[1] * cy_lidar + T[2] * mean_z + T[3];
    const float yc = T[4] * cx_lidar + T[5] * cy_lidar + T[6] * mean_z + T[7];
    const float zc = T[8] * cx_lidar + T[9] * cy_lidar + T[10] * mean_z + T[11];

    const float* K = K_cam + b * 9;
    const float z_safe = fmaxf(zc, 0.25f);
    const float u_img = K[0] * (xc / z_safe) + K[2];
    const float v_img = K[4] * (yc / z_safe) + K[5];

    const bool in_frustum = (zc >= 0.25f) &&
                            (u_img >= 0.0f) && (u_img <= static_cast<float>(p.image_w - 1)) &&
                            (v_img >= 0.0f) && (v_img <= static_cast<float>(p.image_h - 1));

    in_frustum_mask_out[global_cell] = from_float<FeatT>(in_frustum ? 1.0f : 0.0f);

    if (!in_frustum) {
        const FeatT zero_val = from_float<FeatT>(0.0f);
        const FeatT max_lv = from_float<FeatT>(p.log_var_max);
        for (int32_t c = 0; c < C; ++c) {
            const size_t out_idx = (static_cast<size_t>(b) * C + c) * num_cells + cell;
            cam_bev_mu_out[out_idx] = zero_val;
            cam_bev_log_var_out[out_idx] = max_lv;
        }
        return;
    }

    // Align-corners=True mapping from original image pixels -> (Hf, Wf) feature map
    const float uf = (u_img / fmaxf(static_cast<float>(p.image_w - 1), 1.0f)) * static_cast<float>(Wf - 1);
    const float vf = (v_img / fmaxf(static_cast<float>(p.image_h - 1), 1.0f)) * static_cast<float>(Hf - 1);

    const int32_t u0 = max(0, min(Wf - 1, static_cast<int32_t>(floorf(uf))));
    const int32_t v0 = max(0, min(Hf - 1, static_cast<int32_t>(floorf(vf))));
    const int32_t u1 = min(Wf - 1, u0 + 1);
    const int32_t v1 = min(Hf - 1, v0 + 1);

    const float du = uf - static_cast<float>(u0);
    const float dv = vf - static_cast<float>(v0);
    const float w00 = (1.0f - du) * (1.0f - dv);
    const float w01 = du * (1.0f - dv);
    const float w10 = (1.0f - du) * dv;
    const float w11 = du * dv;

    const size_t plane_stride = static_cast<size_t>(Hf) * Wf;
    for (int32_t c = 0; c < C; ++c) {
        const size_t base = (static_cast<size_t>(b) * C + c) * plane_stride;
        const size_t idx00 = base + v0 * Wf + u0;
        const size_t idx01 = base + v0 * Wf + u1;
        const size_t idx10 = base + v1 * Wf + u0;
        const size_t idx11 = base + v1 * Wf + u1;

        const float mu_val = w00 * to_float(cam_mu[idx00]) + w01 * to_float(cam_mu[idx01]) +
                             w10 * to_float(cam_mu[idx10]) + w11 * to_float(cam_mu[idx11]);
        const float lv_val = w00 * to_float(cam_log_var[idx00]) + w01 * to_float(cam_log_var[idx01]) +
                             w10 * to_float(cam_log_var[idx10]) + w11 * to_float(cam_log_var[idx11]);

        const size_t out_idx = (static_cast<size_t>(b) * C + c) * num_cells + cell;
        cam_bev_mu_out[out_idx] = from_float<FeatT>(mu_val);
        cam_bev_log_var_out[out_idx] = from_float<FeatT>(lv_val);
    }
}

template <typename FeatT>
cudaError_t dispatch_typed(
    const void* encoded_pts,
    const float* points_xyzi,
    const uint8_t* point_valid_mask,
    const void* cam_mu,
    const void* cam_log_var,
    const float* T_cam_from_lidar,
    const float* K_cam,
    void* lidar_bev_out,
    void* cam_bev_mu_out,
    void* cam_bev_log_var_out,
    void* pillar_hit_mask_out,
    void* in_frustum_mask_out,
    void* workspace,
    int32_t B,
    int32_t N,
    int32_t C,
    int32_t Hf,
    int32_t Wf,
    const BevScatterParams& params,
    cudaStream_t stream
) {
    const size_t cells = static_cast<size_t>(B) * params.grid_h * params.grid_w;
    const size_t feat_ws_elems = cells * static_cast<size_t>(C);
    const size_t total_ws_bytes = (feat_ws_elems + 2 * cells) * sizeof(float);

    cudaError_t err = cudaMemsetAsync(workspace, 0, total_ws_bytes, stream);
    if (err != cudaSuccess) return err;

    float* feat_sum_ws = static_cast<float*>(workspace);
    float* z_sum_ws = feat_sum_ws + feat_ws_elems;
    float* hit_cnt_ws = z_sum_ws + cells;

    constexpr int32_t kBlock = 256;
    const int32_t total_pts = B * N;
    if (total_pts > 0) {
        const int32_t grid_pts = (total_pts + kBlock - 1) / kBlock;
        scatter_points_to_bev_kernel<FeatT><<<grid_pts, kBlock, 0, stream>>>(
            static_cast<const FeatT*>(encoded_pts),
            points_xyzi,
            point_valid_mask,
            feat_sum_ws,
            z_sum_ws,
            hit_cnt_ws,
            B,
            N,
            C,
            params
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    const int32_t grid_cells = (static_cast<int32_t>(cells) + kBlock - 1) / kBlock;
    normalize_and_lift_frustum_kernel<FeatT><<<grid_cells, kBlock, 0, stream>>>(
        feat_sum_ws,
        z_sum_ws,
        hit_cnt_ws,
        static_cast<const FeatT*>(cam_mu),
        static_cast<const FeatT*>(cam_log_var),
        T_cam_from_lidar,
        K_cam,
        static_cast<FeatT*>(lidar_bev_out),
        static_cast<FeatT*>(cam_bev_mu_out),
        static_cast<FeatT*>(cam_bev_log_var_out),
        static_cast<FeatT*>(pillar_hit_mask_out),
        static_cast<FeatT*>(in_frustum_mask_out),
        B,
        C,
        Hf,
        Wf,
        params
    );
    return cudaGetLastError();
}

}  // namespace

cudaError_t launch_bev_scatter_and_frustum(
    const void* encoded_pts,
    const float* points_xyzi,
    const uint8_t* point_valid_mask,
    const void* cam_mu,
    const void* cam_log_var,
    const float* T_cam_from_lidar,
    const float* K_cam,
    void* lidar_bev_out,
    void* cam_bev_mu_out,
    void* cam_bev_log_var_out,
    void* pillar_hit_mask_out,
    void* in_frustum_mask_out,
    void* workspace,
    int32_t batch_size,
    int32_t num_points,
    int32_t channels,
    int32_t feat_h,
    int32_t feat_w,
    const BevScatterParams& params,
    bool is_fp16,
    cudaStream_t stream
) {
    if (is_fp16) {
        return dispatch_typed<__half>(
            encoded_pts, points_xyzi, point_valid_mask, cam_mu, cam_log_var,
            T_cam_from_lidar, K_cam, lidar_bev_out, cam_bev_mu_out, cam_bev_log_var_out,
            pillar_hit_mask_out, in_frustum_mask_out, workspace,
            batch_size, num_points, channels, feat_h, feat_w, params, stream
        );
    }
    return dispatch_typed<float>(
        encoded_pts, points_xyzi, point_valid_mask, cam_mu, cam_log_var,
        T_cam_from_lidar, K_cam, lidar_bev_out, cam_bev_mu_out, cam_bev_log_var_out,
        pillar_hit_mask_out, in_frustum_mask_out, workspace,
        batch_size, num_points, channels, feat_h, feat_w, params, stream
    );
}

}  // namespace aegis_bev
