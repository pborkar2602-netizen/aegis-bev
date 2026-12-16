#include "imu_deskew.hpp"

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace aegis_bev {
namespace {

constexpr int32_t kMaxSharedKnots = 64;
constexpr float kSmallAngleEps = 1e-4f;

__device__ __forceinline__ void quat_normalize(float& qx, float& qy, float& qz, float& qw) {
    float inv_norm = rsqrtf(qx * qx + qy * qy + qz * qz + qw * qw + 1e-12f);
    qx *= inv_norm;
    qy *= inv_norm;
    qz *= inv_norm;
    qw *= inv_norm;
}

__device__ __forceinline__ void quat_mul(
    float ax, float ay, float az, float aw,
    float bx, float by, float bz, float bw,
    float& ox, float& oy, float& oz, float& ow
) {
    ox = aw * bx + ax * bw + ay * bz - az * by;
    oy = aw * by - ax * bz + ay * bw + az * bx;
    oz = aw * bz + ax * by - ay * bx + az * bw;
    ow = aw * bw - ax * bx - ay * by - az * bz;
}

__device__ __forceinline__ void quat_rotate(
    float qx, float qy, float qz, float qw,
    float vx, float vy, float vz,
    float& ox, float& oy, float& oz
) {
    // v' = v + 2 * q_vec x (q_vec x v + qw * v)
    float tx = 2.0f * (qy * vz - qz * vy);
    float ty = 2.0f * (qz * vx - qx * vz);
    float tz = 2.0f * (qx * vy - qy * vx);
    ox = vx + qw * tx + (qy * tz - qz * ty);
    oy = vy + qw * ty + (qz * tx - qx * tz);
    oz = vz + qw * tz + (qx * ty - qy * tx);
}

__device__ __forceinline__ void quat_from_axis_angle(
    float wx, float wy, float wz,
    float& qx, float& qy, float& qz, float& qw
) {
    float theta_sq = wx * wx + wy * wy + wz * wz;
    if (theta_sq < kSmallAngleEps * kSmallAngleEps) {
        float half_theta_sq = 0.25f * theta_sq;
        float s = 0.5f - half_theta_sq / 12.0f;
        qx = s * wx;
        qy = s * wy;
        qz = s * wz;
        qw = 1.0f - 0.5f * half_theta_sq;
    } else {
        float theta = sqrtf(theta_sq);
        float half = 0.5f * theta;
        float s = sinf(half) / theta;
        qx = s * wx;
        qy = s * wy;
        qz = s * wz;
        qw = cosf(half);
    }
    quat_normalize(qx, qy, qz, qw);
}

__device__ __forceinline__ void quat_slerp(
    float ax, float ay, float az, float aw,
    float bx, float by, float bz, float bw,
    float alpha,
    float& ox, float& oy, float& oz, float& ow
) {
    float dot = ax * bx + ay * by + az * bz + aw * bw;
    if (dot < 0.0f) {
        bx = -bx;
        by = -by;
        bz = -bz;
        bw = -bw;
        dot = -dot;
    }
    if (dot > 0.9995f) {
        ox = ax + alpha * (bx - ax);
        oy = ay + alpha * (by - ay);
        oz = az + alpha * (bz - az);
        ow = aw + alpha * (bw - aw);
        quat_normalize(ox, oy, oz, ow);
        return;
    }
    dot = fminf(fmaxf(dot, -1.0f), 1.0f);
    float theta_0 = acosf(dot);
    float theta = theta_0 * alpha;
    float sin_theta_0 = sinf(theta_0);
    float s0 = cosf(theta) - dot * sinf(theta) / sin_theta_0;
    float s1 = sinf(theta) / sin_theta_0;
    ox = s0 * ax + s1 * bx;
    oy = s0 * ay + s1 * by;
    oz = s0 * az + s1 * bz;
    ow = s0 * aw + s1 * bw;
}

__device__ __forceinline__ void se3_transform_point(
    const float* __restrict__ T,
    float x, float y, float z,
    float& ox, float& oy, float& oz
) {
    ox = T[0] * x + T[1] * y + T[2] * z + T[3];
    oy = T[4] * x + T[5] * y + T[6] * z + T[7];
    oz = T[8] * x + T[9] * y + T[10] * z + T[11];
}

// Kernel 1A: Single-block sequential IMU midpoint preintegration into ImuKnot[num_imu].
// For 200 Hz IMU over 100 ms, num_imu ~= 21 samples (< 15 microseconds).
__global__ void imu_preintegrate_kernel(
    const ImuSample* __restrict__ imu_samples,
    int32_t num_imu,
    const float* __restrict__ v0_imu,
    const float* __restrict__ gravity_imu0,
    ImuKnot* __restrict__ knots_out
) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || num_imu <= 0) {
        return;
    }

    double t0 = imu_samples[0].timestamp_sec;
    float qx = 0.0f, qy = 0.0f, qz = 0.0f, qw = 1.0f;
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float vx = v0_imu ? v0_imu[0] : 0.0f;
    float vy = v0_imu ? v0_imu[1] : 0.0f;
    float vz = v0_imu ? v0_imu[2] : 0.0f;

    float gx = gravity_imu0 ? gravity_imu0[0] : 0.0f;
    float gy = gravity_imu0 ? gravity_imu0[1] : 0.0f;
    float gz = gravity_imu0 ? gravity_imu0[2] : 0.0f;

    knots_out[0] = ImuKnot{qx, qy, qz, qw, px, py, pz, 0.0f};

    for (int32_t k = 0; k < num_imu - 1; ++k) {
        const ImuSample s0 = imu_samples[k];
        const ImuSample s1 = imu_samples[k + 1];
        float dt = static_cast<float>(s1.timestamp_sec - s0.timestamp_sec);
        if (dt < 0.0f) dt = 0.0f;

        float wx = 0.5f * (s0.wx + s1.wx) * dt;
        float wy = 0.5f * (s0.wy + s1.wy) * dt;
        float wz = 0.5f * (s0.wz + s1.wz) * dt;

        float dqx, dqy, dqz, dqw;
        quat_from_axis_angle(wx, wy, wz, dqx, dqy, dqz, dqw);

        float nqx, nqy, nqz, nqw;
        quat_mul(qx, qy, qz, qw, dqx, dqy, dqz, dqw, nqx, nqy, nqz, nqw);
        quat_normalize(nqx, nqy, nqz, nqw);

        float a0x, a0y, a0z, a1x, a1y, a1z;
        quat_rotate(qx, qy, qz, qw, s0.ax, s0.ay, s0.az, a0x, a0y, a0z);
        quat_rotate(nqx, nqy, nqz, nqw, s1.ax, s1.ay, s1.az, a1x, a1y, a1z);

        float amx = 0.5f * (a0x + a1x) + gx;
        float amy = 0.5f * (a0y + a1y) + gy;
        float amz = 0.5f * (a0z + a1z) + gz;

        px += vx * dt + 0.5f * amx * dt * dt;
        py += vy * dt + 0.5f * amy * dt * dt;
        pz += vz * dt + 0.5f * amz * dt * dt;

        vx += amx * dt;
        vy += amy * dt;
        vz += amz * dt;

        qx = nqx; qy = nqy; qz = nqz; qw = nqw;

        float rel_t = static_cast<float>(s1.timestamp_sec - t0);
        knots_out[k + 1] = ImuKnot{qx, qy, qz, qw, px, py, pz, rel_t};
    }
}

// Kernel 1B: Shared-memory knot binary-search + SO(3) SLERP per-point LiDAR deskewing.
// Target: < 0.3 ms for 100k points on Tesla T4 (sm_75), zero register spills.
__global__ void lidar_deskew_kernel(
    const ImuKnot* __restrict__ knots,
    int32_t num_knots,
    const LidarPointRaw* __restrict__ pts_in,
    LidarPointRaw* __restrict__ pts_out,
    int32_t num_points,
    const float* __restrict__ T_imu_from_lidar,
    const float* __restrict__ T_lidar_from_imu
) {
    __shared__ ImuKnot s_knots[kMaxSharedKnots];
    __shared__ float s_Til[12];
    __shared__ float s_Tli[12];

    const int32_t clamped_knots = min(num_knots, kMaxSharedKnots);
    if (threadIdx.x < clamped_knots) {
        s_knots[threadIdx.x] = knots[threadIdx.x];
    }
    if (threadIdx.x < 12) {
        s_Til[threadIdx.x] = T_imu_from_lidar[threadIdx.x];
        s_Tli[threadIdx.x] = T_lidar_from_imu[threadIdx.x];
    }
    __syncthreads();

    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points || clamped_knots < 2) {
        return;
    }

    const LidarPointRaw p_raw = pts_in[idx];
    const float t_start = s_knots[0].rel_time_sec;
    const float t_end = s_knots[clamped_knots - 1].rel_time_sec;
    const float t_pt = fminf(fmaxf(p_raw.rel_time_sec, t_start), t_end);

    // 5-step binary search in __shared__ memory (zero global memory traffic)
    int32_t lo = 0;
    int32_t hi = clamped_knots - 1;
    while (hi - lo > 1) {
        int32_t mid = (lo + hi) >> 1;
        if (s_knots[mid].rel_time_sec <= t_pt) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    const ImuKnot k0 = s_knots[lo];
    const ImuKnot k1 = s_knots[hi];
    const float denom = fmaxf(k1.rel_time_sec - k0.rel_time_sec, 1e-9f);
    const float alpha = fminf(fmaxf((t_pt - k0.rel_time_sec) / denom, 0.0f), 1.0f);

    float qx, qy, qz, qw;
    quat_slerp(k0.qx, k0.qy, k0.qz, k0.qw, k1.qx, k1.qy, k1.qz, k1.qw, alpha, qx, qy, qz, qw);

    const float p0tau_x = k0.px + alpha * (k1.px - k0.px);
    const float p0tau_y = k0.py + alpha * (k1.py - k0.py);
    const float p0tau_z = k0.pz + alpha * (k1.pz - k0.pz);

    // Step 1: LiDAR(tau) -> IMU(tau)
    float ix, iy, iz;
    se3_transform_point(s_Til, p_raw.x, p_raw.y, p_raw.z, ix, iy, iz);

    // Step 2: IMU(tau) -> IMU(t0)
    float rx, ry, rz;
    quat_rotate(qx, qy, qz, qw, ix, iy, iz, rx, ry, rz);
    const float p0_x = rx + p0tau_x;
    const float p0_y = ry + p0tau_y;
    const float p0_z = rz + p0tau_z;

    // Step 3: IMU(t0) -> IMU(t_end) using conjugate of end quaternion
    const ImuKnot kend = s_knots[clamped_knots - 1];
    const float dx = p0_x - kend.px;
    const float dy = p0_y - kend.py;
    const float dz = p0_z - kend.pz;
    float ex, ey, ez;
    quat_rotate(-kend.qx, -kend.qy, -kend.qz, kend.qw, dx, dy, dz, ex, ey, ez);

    // Step 4: IMU(t_end) -> LiDAR(t_end)
    float out_x, out_y, out_z;
    se3_transform_point(s_Tli, ex, ey, ez, out_x, out_y, out_z);

    LidarPointRaw out = p_raw;
    out.x = out_x;
    out.y = out_y;
    out.z = out_z;
    out.rel_time_sec = t_end;
    pts_out[idx] = out;
}

}  // namespace

cudaError_t launch_imu_preintegrate_and_deskew(
    const ImuSample* d_imu_samples,
    int32_t num_imu,
    const LidarPointRaw* d_points_in,
    LidarPointRaw* d_points_out,
    int32_t num_points,
    const float* d_T_imu_from_lidar_4x4,
    const float* d_T_lidar_from_imu_4x4,
    const float* d_v0_imu,
    const float* d_gravity_imu0,
    ImuKnot* d_workspace_knots,
    cudaStream_t stream
) {
    if (num_imu <= 1 || num_points <= 0) {
        return cudaSuccess;
    }

    const int32_t clamped_imu = num_imu > kMaxSharedKnots ? kMaxSharedKnots : num_imu;
    imu_preintegrate_kernel<<<1, 1, 0, stream>>>(
        d_imu_samples, clamped_imu, d_v0_imu, d_gravity_imu0, d_workspace_knots
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    constexpr int32_t kBlockSize = 256;
    const int32_t grid_size = (num_points + kBlockSize - 1) / kBlockSize;
    lidar_deskew_kernel<<<grid_size, kBlockSize, 0, stream>>>(
        d_workspace_knots,
        clamped_imu,
        d_points_in,
        d_points_out,
        num_points,
        d_T_imu_from_lidar_4x4,
        d_T_lidar_from_imu_4x4
    );
    return cudaGetLastError();
}

}  // namespace aegis_bev
