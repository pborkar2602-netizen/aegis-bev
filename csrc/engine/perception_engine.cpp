#include "perception_engine.hpp"
#include "bev_scatter_plugin.hpp"
#include "se3_lie_ekf.hpp"

#include <NvInferPlugin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

#include "imu_deskew.hpp"

namespace aegis_bev {
namespace {

class EngineLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, char const* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[AegisTRT] " << msg << std::endl;
        }
    }
};

void invert_se3_4x4(const float* T, float* T_inv) {
    // R^T
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            T_inv[r * 4 + c] = T[c * 4 + r];
        }
        T_inv[r * 4 + 3] = -(T_inv[r * 4 + 0] * T[3] + T_inv[r * 4 + 1] * T[7] + T_inv[r * 4 + 2] * T[11]);
    }
    T_inv[12] = 0.0f; T_inv[13] = 0.0f; T_inv[14] = 0.0f; T_inv[15] = 1.0f;
}

void se3_exp_4x4(const float* xi6, float* T_out) {
    const float rx = xi6[0], ry = xi6[1], rz = xi6[2];
    const float px = xi6[3], py = xi6[4], pz = xi6[5];
    const float theta_sq = px * px + py * py + pz * pz;

    float A, B, C;
    if (theta_sq < 1e-8f) {
        A = 1.0f - theta_sq / 6.0f;
        B = 0.5f - theta_sq / 24.0f;
        C = 1.0f / 6.0f - theta_sq / 120.0f;
    } else {
        const float theta = std::sqrt(theta_sq);
        A = std::sin(theta) / theta;
        B = (1.0f - std::cos(theta)) / theta_sq;
        C = (1.0f - A) / theta_sq;
    }

    const float K[9] = {0.f, -pz, py, pz, 0.f, -px, -py, px, 0.f};
    float K2[9]{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                K2[i * 3 + j] += K[i * 3 + k] * K[k * 3 + j];

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const float eye = (i == j) ? 1.0f : 0.0f;
            T_out[i * 4 + j] = eye + A * K[i * 3 + j] + B * K2[i * 3 + j];
        }
    }
    for (int i = 0; i < 3; ++i) {
        float t_val = 0.0f;
        for (int j = 0; j < 3; ++j) {
            const float eye = (i == j) ? 1.0f : 0.0f;
            const float V_ij = eye + B * K[i * 3 + j] + C * K2[i * 3 + j];
            const float rho_j = (j == 0) ? rx : ((j == 1) ? ry : rz);
            t_val += V_ij * rho_j;
        }
        T_out[i * 4 + 3] = t_val;
    }
    T_out[12] = 0.0f; T_out[13] = 0.0f; T_out[14] = 0.0f; T_out[15] = 1.0f;
}

void matmul_4x4(const float* A, const float* B, float* C) {
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < 4; ++k) {
                acc += A[i * 4 + k] * B[k * 4 + j];
            }
            C[i * 4 + j] = acc;
        }
    }
}

// Gram-Schmidt SO(3) re-orthonormalization on column vectors of 4x4 SE(3) matrix
// so recurrent online updates never drift off the rotation manifold.
void reorthonormalize_so3_in_place(float* T) {
    float c0[3] = {T[0], T[4], T[8]};
    float c1[3] = {T[1], T[5], T[9]};

    auto dot3 = [](const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    auto norm3 = [&](float* v) {
        const float inv = 1.0f / std::sqrt(std::max(dot3(v, v), 1e-12f));
        v[0] *= inv; v[1] *= inv; v[2] *= inv;
    };

    norm3(c0);
    const float proj = dot3(c0, c1);
    c1[0] -= proj * c0[0]; c1[1] -= proj * c0[1]; c1[2] -= proj * c0[2];
    norm3(c1);

    // c2 = c0 x c1 guarantees det(R) = +1
    const float c2[3] = {
        c0[1] * c1[2] - c0[2] * c1[1],
        c0[2] * c1[0] - c0[0] * c1[2],
        c0[0] * c1[1] - c0[1] * c1[0]
    };

    T[0] = c0[0]; T[4] = c0[1]; T[8]  = c0[2];
    T[1] = c1[0]; T[5] = c1[1]; T[9]  = c1[2];
    T[2] = c2[0]; T[6] = c2[1]; T[10] = c2[2];
    T[12] = 0.0f; T[13] = 0.0f; T[14] = 0.0f; T[15] = 1.0f;
}

}  // namespace

struct PerceptionEngine::Impl {
    int32_t image_h;
    int32_t image_w;
    int32_t max_points;

    EngineLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;

    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr, ev_mid = nullptr, ev_end = nullptr;

    // Pinned host staging buffers (zero-copy DMA)
    ImuSample* h_imu = nullptr;
    LidarPointRaw* h_pts = nullptr;
    float* h_rgb = nullptr;
    float* h_pred_xi = nullptr;
    float* h_pred_xi_lv = nullptr;

    // Device buffers
    ImuSample* d_imu = nullptr;
    ImuKnot* d_knots = nullptr;
    LidarPointRaw* d_pts_raw = nullptr;
    LidarPointRaw* d_pts_deskew = nullptr;
    float* d_rgb = nullptr;
    float* d_pts_xyzi = nullptr;
    uint8_t* d_valid_mask = nullptr;
    float* d_Tcl = nullptr;
    float* d_K = nullptr;
    float* d_Til = nullptr;
    float* d_Tli = nullptr;

    float* d_out_occ = nullptr;
    float* d_out_trav = nullptr;
    float* d_out_elev = nullptr;
    float* d_out_xi = nullptr;
    float* d_out_xi_lv = nullptr;
    float* d_out_trust = nullptr;

    bool has_log_var_out = false;
    Se3LieGroupEkf ekf;

    float h_Tcl[16]{};
    float h_K[9]{};
    float h_Til[16]{};
    float h_Tli[16]{};

    Impl(int32_t ih, int32_t iw, int32_t mp) : image_h(ih), image_w(iw), max_points(mp) {
        cudaStreamCreate(&stream);
        cudaEventCreate(&ev_start);
        cudaEventCreate(&ev_mid);
        cudaEventCreate(&ev_end);

        cudaHostAlloc(&h_imu, 64 * sizeof(ImuSample), cudaHostAllocDefault);
        cudaHostAlloc(&h_pts, max_points * sizeof(LidarPointRaw), cudaHostAllocDefault);
        cudaHostAlloc(&h_rgb, 3ULL * image_h * image_w * sizeof(float), cudaHostAllocDefault);
        cudaHostAlloc(&h_pred_xi, 6 * sizeof(float), cudaHostAllocDefault);
        cudaHostAlloc(&h_pred_xi_lv, 6 * sizeof(float), cudaHostAllocDefault);

        cudaMalloc(&d_imu, 64 * sizeof(ImuSample));
        cudaMalloc(&d_knots, 64 * sizeof(ImuKnot));
        cudaMalloc(&d_pts_raw, max_points * sizeof(LidarPointRaw));
        cudaMalloc(&d_pts_deskew, max_points * sizeof(LidarPointRaw));
        cudaMalloc(&d_rgb, 3ULL * image_h * image_w * sizeof(float));
        cudaMalloc(&d_pts_xyzi, max_points * 4ULL * sizeof(float));
        cudaMalloc(&d_valid_mask, max_points * sizeof(uint8_t));
        cudaMalloc(&d_Tcl, 16 * sizeof(float));
        cudaMalloc(&d_K, 9 * sizeof(float));
        cudaMalloc(&d_Til, 16 * sizeof(float));
        cudaMalloc(&d_Tli, 16 * sizeof(float));

        constexpr size_t kBevCells = 256ULL * 256ULL;
        cudaMalloc(&d_out_occ, kBevCells * sizeof(float));
        cudaMalloc(&d_out_trav, 3ULL * kBevCells * sizeof(float));
        cudaMalloc(&d_out_elev, kBevCells * sizeof(float));
        cudaMalloc(&d_out_xi, 6 * sizeof(float));
        cudaMalloc(&d_out_xi_lv, 6 * sizeof(float));
        cudaMalloc(&d_out_trust, kBevCells * sizeof(float));
    }

    ~Impl() {
        cudaFree(d_imu); cudaFree(d_knots); cudaFree(d_pts_raw); cudaFree(d_pts_deskew);
        cudaFree(d_rgb); cudaFree(d_pts_xyzi); cudaFree(d_valid_mask);
        cudaFree(d_Tcl); cudaFree(d_K); cudaFree(d_Til); cudaFree(d_Tli);
        cudaFree(d_out_occ); cudaFree(d_out_trav); cudaFree(d_out_elev);
        cudaFree(d_out_xi); cudaFree(d_out_xi_lv); cudaFree(d_out_trust);

        cudaFreeHost(h_imu); cudaFreeHost(h_pts); cudaFreeHost(h_rgb);
        cudaFreeHost(h_pred_xi); cudaFreeHost(h_pred_xi_lv);
        cudaEventDestroy(ev_start); cudaEventDestroy(ev_mid); cudaEventDestroy(ev_end);
        cudaStreamDestroy(stream);
    }
};

PerceptionEngine::PerceptionEngine(int32_t image_h, int32_t image_w, int32_t max_points)
    : impl_(std::make_unique<Impl>(image_h, image_w, max_points)) {}

PerceptionEngine::~PerceptionEngine() = default;

bool PerceptionEngine::load_engine(const std::string& plan_path) {
    std::ifstream ifs(plan_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return false;
    }
    const size_t size = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<char> buf(size);
    ifs.read(buf.data(), size);

    initLibNvInferPlugins(&impl_->logger, "");
    register_aegis_plugins();
    impl_->runtime.reset(nvinfer1::createInferRuntime(impl_->logger));
    if (!impl_->runtime) return false;

    impl_->engine.reset(impl_->runtime->deserializeCudaEngine(buf.data(), size));
    if (!impl_->engine) return false;

    impl_->has_log_var_out = false;
    for (int32_t i = 0; i < impl_->engine->getNbIOTensors(); ++i) {
        const char* name = impl_->engine->getIOTensorName(i);
        if (name && std::strcmp(name, "pred_xi_log_var") == 0 &&
            impl_->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT) {
            impl_->has_log_var_out = true;
            break;
        }
    }

    impl_->context.reset(impl_->engine->createExecutionContext());
    return impl_->context != nullptr;
}

bool PerceptionEngine::has_log_var_output() const {
    return impl_->has_log_var_out;
}

void PerceptionEngine::reset_ekf_from_current_T(bool shock_prior) {
    impl_->ekf.reset_from_T_f32(impl_->h_Tcl, shock_prior);
}

void PerceptionEngine::set_calibration(
    const float* T_cam_from_lidar_4x4,
    const float* K_cam_3x3,
    const float* T_imu_from_lidar_4x4
) {
    std::memcpy(impl_->h_Tcl, T_cam_from_lidar_4x4, 16 * sizeof(float));
    std::memcpy(impl_->h_K, K_cam_3x3, 9 * sizeof(float));
    std::memcpy(impl_->h_Til, T_imu_from_lidar_4x4, 16 * sizeof(float));
    invert_se3_4x4(impl_->h_Til, impl_->h_Tli);
    impl_->ekf.reset_from_T_f32(impl_->h_Tcl, false);

    cudaMemcpyAsync(impl_->d_Tcl, impl_->h_Tcl, 16 * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(impl_->d_K, impl_->h_K, 9 * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(impl_->d_Til, impl_->h_Til, 16 * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(impl_->d_Tli, impl_->h_Tli, 16 * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
}

void PerceptionEngine::set_intrinsics(const float* K_cam_3x3) {
    std::memcpy(impl_->h_K, K_cam_3x3, 9 * sizeof(float));
    cudaMemcpyAsync(impl_->d_K, impl_->h_K, 9 * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
}

void PerceptionEngine::get_current_T_cam_from_lidar(float* out_4x4) const {
    std::memcpy(out_4x4, impl_->h_Tcl, 16 * sizeof(float));
}

void PerceptionEngine::get_last_bev_outputs(uint8_t* out_trav_cls_256x256, float* out_cam_trust_256x256) const {
    constexpr size_t kCells = 256ULL * 256ULL;
    if (out_trav_cls_256x256 != nullptr) {
        std::vector<float> trav_logits(3 * kCells, 0.0f);
        cudaMemcpy(trav_logits.data(), impl_->d_out_trav, 3 * kCells * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < kCells; ++i) {
            const float c0 = trav_logits[0 * kCells + i];
            const float c1 = trav_logits[1 * kCells + i];
            const float c2 = trav_logits[2 * kCells + i];
            uint8_t best = 0;
            float best_v = c0;
            if (c1 > best_v) { best = 1; best_v = c1; }
            if (c2 > best_v) { best = 2; }
            out_trav_cls_256x256[i] = best;
        }
    }
    if (out_cam_trust_256x256 != nullptr) {
        cudaMemcpy(out_cam_trust_256x256, impl_->d_out_trust, kCells * sizeof(float), cudaMemcpyDeviceToHost);
    }
}

void PerceptionEngine::get_last_raw_logits(float* out_occ_logits_256x256, float* out_trav_logits_3x256x256) const {
    constexpr size_t kCells = 256ULL * 256ULL;
    if (out_occ_logits_256x256 != nullptr) {
        cudaMemcpy(out_occ_logits_256x256, impl_->d_out_occ, kCells * sizeof(float), cudaMemcpyDeviceToHost);
    }
    if (out_trav_logits_3x256x256 != nullptr) {
        cudaMemcpy(out_trav_logits_3x256x256, impl_->d_out_trav, 3 * kCells * sizeof(float), cudaMemcpyDeviceToHost);
    }
}

bool PerceptionEngine::infer_frame(
    const ImuSample* imu_samples,
    int32_t num_imu,
    const LidarPointRaw* raw_points,
    int32_t num_points,
    const float* rgb_chw_fp32,
    EngineRunResult& out_result,
    bool update_online_extrinsics,
    float se3_alpha,
    bool use_lie_ekf
) {
    if (!impl_->context || num_imu < 1 || !imu_samples || !rgb_chw_fp32) return false;
    const int32_t clamped_imu = std::min<int32_t>(num_imu, 64);
    const int32_t valid_pts = std::max<int32_t>(0, std::min<int32_t>(num_points, impl_->max_points));
    const int32_t tensor_pts = std::max<int32_t>(valid_pts, 1);

    std::memcpy(impl_->h_imu, imu_samples, clamped_imu * sizeof(ImuSample));
    if (valid_pts > 0 && raw_points != nullptr) {
        std::memcpy(impl_->h_pts, raw_points, valid_pts * sizeof(LidarPointRaw));
    }
    std::memcpy(impl_->h_rgb, rgb_chw_fp32, 3ULL * impl_->image_h * impl_->image_w * sizeof(float));

    cudaEventRecord(impl_->ev_start, impl_->stream);
    cudaMemcpyAsync(impl_->d_imu, impl_->h_imu, clamped_imu * sizeof(ImuSample), cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(impl_->d_rgb, impl_->h_rgb, 3ULL * impl_->image_h * impl_->image_w * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);

    if (valid_pts > 0 && raw_points != nullptr) {
        cudaMemcpyAsync(impl_->d_pts_raw, impl_->h_pts, valid_pts * sizeof(LidarPointRaw), cudaMemcpyHostToDevice, impl_->stream);
        cudaMemsetAsync(impl_->d_valid_mask, 1, valid_pts * sizeof(uint8_t), impl_->stream);

        launch_imu_preintegrate_and_deskew(
            impl_->d_imu, clamped_imu, impl_->d_pts_raw, impl_->d_pts_deskew, valid_pts,
            impl_->d_Til, impl_->d_Tli, nullptr, nullptr, impl_->d_knots, impl_->stream
        );
        // Stride-compatible copy of first 4 floats (x,y,z,intensity) via 2D memcpy
        cudaMemcpy2DAsync(
            impl_->d_pts_xyzi, 4 * sizeof(float),
            impl_->d_pts_deskew, sizeof(LidarPointRaw),
            4 * sizeof(float), valid_pts,
            cudaMemcpyDeviceToDevice, impl_->stream
        );
    } else {
        cudaMemsetAsync(impl_->d_pts_xyzi, 0, 4 * sizeof(float), impl_->stream);
        cudaMemsetAsync(impl_->d_valid_mask, 0, sizeof(uint8_t), impl_->stream);
    }
    cudaEventRecord(impl_->ev_mid, impl_->stream);

    impl_->context->setInputShape("rgb", nvinfer1::Dims4{1, 3, impl_->image_h, impl_->image_w});
    impl_->context->setInputShape("points_xyzi", nvinfer1::Dims3{1, tensor_pts, 4});
    impl_->context->setInputShape("point_valid_mask", nvinfer1::Dims2{1, tensor_pts});
    impl_->context->setInputShape("T_cam_from_lidar", nvinfer1::Dims3{1, 4, 4});
    impl_->context->setInputShape("K_cam", nvinfer1::Dims3{1, 3, 3});

    impl_->context->setTensorAddress("rgb", impl_->d_rgb);
    impl_->context->setTensorAddress("points_xyzi", impl_->d_pts_xyzi);
    impl_->context->setTensorAddress("point_valid_mask", impl_->d_valid_mask);
    impl_->context->setTensorAddress("T_cam_from_lidar", impl_->d_Tcl);
    impl_->context->setTensorAddress("K_cam", impl_->d_K);
    impl_->context->setTensorAddress("occupancy_logits", impl_->d_out_occ);
    impl_->context->setTensorAddress("traversability_logits", impl_->d_out_trav);
    impl_->context->setTensorAddress("elevation_pred", impl_->d_out_elev);
    impl_->context->setTensorAddress("pred_xi", impl_->d_out_xi);
    if (impl_->has_log_var_out) {
        impl_->context->setTensorAddress("pred_xi_log_var", impl_->d_out_xi_lv);
    }
    impl_->context->setTensorAddress("cam_trust_weight", impl_->d_out_trust);

    if (!impl_->context->enqueueV3(impl_->stream)) {
        return false;
    }

    cudaMemcpyAsync(impl_->h_pred_xi, impl_->d_out_xi, 6 * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream);
    if (impl_->has_log_var_out) {
        cudaMemcpyAsync(impl_->h_pred_xi_lv, impl_->d_out_xi_lv, 6 * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream);
    }
    cudaEventRecord(impl_->ev_end, impl_->stream);
    cudaStreamSynchronize(impl_->stream);

    float deskew_ms = 0.0f, infer_ms = 0.0f, total_ms = 0.0f;
    cudaEventElapsedTime(&deskew_ms, impl_->ev_start, impl_->ev_mid);
    cudaEventElapsedTime(&infer_ms, impl_->ev_mid, impl_->ev_end);
    cudaEventElapsedTime(&total_ms, impl_->ev_start, impl_->ev_end);

    out_result.deskew_ms = deskew_ms;
    out_result.trt_infer_ms = infer_ms;
    out_result.ekf_ms = 0.0;
    out_result.total_ms = total_ms;
    std::memcpy(out_result.pred_xi, impl_->h_pred_xi, 6 * sizeof(float));
    out_result.has_log_var = impl_->has_log_var_out;
    out_result.ekf_shock = false;
    out_result.ekf_mahalanobis_sq = 0.0;
    if (impl_->has_log_var_out) {
        std::memcpy(out_result.pred_xi_log_var, impl_->h_pred_xi_lv, 6 * sizeof(float));
    } else {
        std::fill(std::begin(out_result.pred_xi_log_var), std::end(out_result.pred_xi_log_var), 0.0f);
    }

    if (update_online_extrinsics && use_lie_ekf && impl_->has_log_var_out) {
        const auto te0 = std::chrono::steady_clock::now();
        double xi64[6], lv64[6];
        for (int i = 0; i < 6; ++i) {
            xi64[i] = static_cast<double>(impl_->h_pred_xi[i]);
            lv64[i] = static_cast<double>(impl_->h_pred_xi_lv[i]);
        }
        const double vis_g = compute_visual_grad_energy_f32(rgb_chw_fp32, impl_->image_h, impl_->image_w);
        const EkfStepResult step_res = impl_->ekf.step(xi64, lv64, vis_g);
        out_result.ekf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
        out_result.total_ms += out_result.ekf_ms;
        out_result.ekf_shock = step_res.shock;
        out_result.ekf_mahalanobis_sq = step_res.mahalanobis_sq;
        impl_->ekf.get_T_f32(impl_->h_Tcl);
        cudaMemcpyAsync(impl_->d_Tcl, impl_->h_Tcl, 16 * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
    } else if (update_online_extrinsics) {
        float damped_xi[6]{};
        for (int i = 0; i < 6; ++i) damped_xi[i] = se3_alpha * impl_->h_pred_xi[i];
        float dT[16]{}, T_next[16]{};
        se3_exp_4x4(damped_xi, dT);
        matmul_4x4(dT, impl_->h_Tcl, T_next);
        reorthonormalize_so3_in_place(T_next);
        std::memcpy(impl_->h_Tcl, T_next, 16 * sizeof(float));
        cudaMemcpyAsync(impl_->d_Tcl, impl_->h_Tcl, 16 * sizeof(float), cudaMemcpyHostToDevice, impl_->stream);
    }

    return true;
}

}  // namespace aegis_bev
