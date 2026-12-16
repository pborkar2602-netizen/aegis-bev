#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "se3_types.hpp"

namespace aegis_bev {

// Preintegrate 200 Hz IMU samples over a LiDAR sweep on the host or GPU into knots.
// Here we provide the CUDA kernel launcher that takes pre-staged ImuSample[num_imu]
// or preintegrated ImuKnot[num_knots] and undistorts raw points in < 0.3 ms on T4.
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
);

}  // namespace aegis_bev
