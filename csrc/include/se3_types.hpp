#pragma once

#include <cstdint>

namespace aegis_bev {

// Plain-Old-Data (POD) structs shared across Host C++17, CUDA Kernels, and TensorRT Plugins.
// Aligned to 16 bytes for coalesced vectorized global/shared memory loads.

struct alignas(16) ImuSample {
    double timestamp_sec;   // Monotonic sensor timestamp [s]
    float wx, wy, wz;       // Angular velocity in IMU body FLU frame [rad/s]
    float ax, ay, az;       // Linear acceleration in IMU body FLU frame [m/s^2]
    float pad0;
};

struct alignas(16) ImuKnot {
    float qx, qy, qz, qw;   // Relative rotation quaternion R_{t0 <- tk}
    float px, py, pz;       // Relative position p_{t0 <- tk} [m]
    float rel_time_sec;     // Offset from sweep start (t_k - t_0) [s]
};

struct alignas(16) LidarPointRaw {
    float x, y, z;          // Raw point in LiDAR FLU frame [m]
    float intensity;        // Normalized reflectance [0, 1]
    float rel_time_sec;     // Per-point offset from sweep start [0, dt_sweep] [s]
    float pad0, pad1, pad2;
};

struct BevGridConfig {
    float x_min = -25.6f;
    float x_max =  25.6f;
    float y_min = -25.6f;
    float y_max =  25.6f;
    float z_min =  -3.0f;
    float z_max =   2.0f;
    float resolution = 0.20f;
    int32_t grid_h = 256;
    int32_t grid_w = 256;
    int32_t max_pillars = 16384;
    int32_t max_points_per_pillar = 32;
};

}  // namespace aegis_bev
