#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "latency_profiler.hpp"
#include "se3_types.hpp"

namespace aegis_bev {

struct EngineRunResult {
    double deskew_ms = 0.0;
    double trt_infer_ms = 0.0;
    double ekf_ms = 0.0;
    double total_ms = 0.0;
    float pred_xi[6] = {0};
    float pred_xi_log_var[6] = {0};
    bool has_log_var = false;
    bool ekf_shock = false;
    double ekf_mahalanobis_sq = 0.0;
};

// Pure C++17 / CUDA / TensorRT 10 double-buffered pinned-memory perception runner.
// Zero Python in the runtime loop.
class PerceptionEngine {
public:
    PerceptionEngine(int32_t image_h = 480, int32_t image_w = 640, int32_t max_points = 131072);
    ~PerceptionEngine();

    PerceptionEngine(const PerceptionEngine&) = delete;
    PerceptionEngine& operator=(const PerceptionEngine&) = delete;

    bool load_engine(const std::string& plan_path);
    bool has_log_var_output() const;
    void set_calibration(const float* T_cam_from_lidar_4x4, const float* K_cam_3x3, const float* T_imu_from_lidar_4x4);
    void set_intrinsics(const float* K_cam_3x3);
    void reset_ekf_from_current_T(bool shock_prior = false);

    // Run continuous-time GPU IMU deskewing + TensorRT FP16/INT8 inference + damped or Lie-EKF SE(3) update.
    bool infer_frame(
        const ImuSample* imu_samples,
        int32_t num_imu,
        const LidarPointRaw* raw_points,
        int32_t num_points,
        const float* rgb_chw_fp32,
        EngineRunResult& out_result,
        bool update_online_extrinsics = true,
        float se3_alpha = 0.25f,
        bool use_lie_ekf = false
    );

    void get_current_T_cam_from_lidar(float* out_4x4) const;
    void get_last_bev_outputs(uint8_t* out_trav_cls_256x256, float* out_cam_trust_256x256) const;
    // Raw network heads of the last frame (for C++ accuracy-parity evaluation vs. ground truth).
    // Either pointer may be null. occ: 256*256 logits, trav: 3*256*256 logits (CHW).
    void get_last_raw_logits(float* out_occ_logits_256x256, float* out_trav_logits_3x256x256) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aegis_bev
