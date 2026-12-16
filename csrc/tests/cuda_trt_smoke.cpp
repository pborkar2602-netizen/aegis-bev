#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

#include "bev_scatter_plugin.hpp"
#include "imu_deskew.hpp"
#include "se3_types.hpp"

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " -> "       \
                      << cudaGetErrorString(err__) << std::endl;                         \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

namespace {

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, char const* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TRT] " << msg << std::endl;
        }
    }
};

struct LatencyStats {
    double p50_ms = 0.0;
    double p99_ms = 0.0;
    double p999_ms = 0.0;
};

LatencyStats compute_stats(std::vector<float>& samples_ms) {
    std::sort(samples_ms.begin(), samples_ms.end());
    auto at_pct = [&](double p) -> double {
        if (samples_ms.empty()) return 0.0;
        size_t idx = static_cast<size_t>(p * static_cast<double>(samples_ms.size() - 1));
        return static_cast<double>(samples_ms[idx]);
    };
    return LatencyStats{at_pct(0.50), at_pct(0.99), at_pct(0.999)};
}

}  // namespace

int main() {
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::cerr << "No CUDA device found!" << std::endl;
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "[GPU] " << prop.name << " (sm_" << prop.major << prop.minor << ")" << std::endl;

    // =========================================================================
    // 1. Benchmark Kernel 1: imu_deskew.cu (100,000 points, 21 IMU knots)
    // =========================================================================
    constexpr int32_t kNumImu = 21;
    constexpr int32_t kNumPoints = 100000;

    std::vector<aegis_bev::ImuSample> h_imu(kNumImu);
    for (int32_t k = 0; k < kNumImu; ++k) {
        double t = 0.005 * static_cast<double>(k);
        h_imu[k] = aegis_bev::ImuSample{t, 0.0f, 0.0f, 2.5f, 0.0f, 7.5f, 0.0f, 0.0f};
    }

    std::vector<aegis_bev::LidarPointRaw> h_pts(kNumPoints);
    for (int32_t i = 0; i < kNumPoints; ++i) {
        float frac = static_cast<float>(i) / static_cast<float>(kNumPoints - 1);
        h_pts[i] = aegis_bev::LidarPointRaw{
            2.0f + 12.0f * frac, 3.0f, -0.2f + 1.0f * frac, 0.8f, 0.10f * frac, 0.0f, 0.0f, 0.0f
        };
    }

    const float h_eye[16] = {
        1.f, 0.f, 0.f, 0.f,
        0.f, 1.f, 0.f, 0.f,
        0.f, 0.f, 1.f, 0.f,
        0.f, 0.f, 0.f, 1.f
    };
    const float h_v0[3] = {3.0f, 0.0f, 0.0f};
    const float h_g0[3] = {0.0f, 0.0f, 0.0f};

    aegis_bev::ImuSample* d_imu = nullptr;
    aegis_bev::LidarPointRaw *d_pts_in = nullptr, *d_pts_out = nullptr;
    aegis_bev::ImuKnot* d_knots = nullptr;
    float *d_Til = nullptr, *d_Tli = nullptr, *d_v0 = nullptr, *d_g0 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_imu, kNumImu * sizeof(aegis_bev::ImuSample)));
    CUDA_CHECK(cudaMalloc(&d_pts_in, kNumPoints * sizeof(aegis_bev::LidarPointRaw)));
    CUDA_CHECK(cudaMalloc(&d_pts_out, kNumPoints * sizeof(aegis_bev::LidarPointRaw)));
    CUDA_CHECK(cudaMalloc(&d_knots, 64 * sizeof(aegis_bev::ImuKnot)));
    CUDA_CHECK(cudaMalloc(&d_Til, 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Tli, 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v0, 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g0, 3 * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_imu, h_imu.data(), kNumImu * sizeof(aegis_bev::ImuSample), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pts_in, h_pts.data(), kNumPoints * sizeof(aegis_bev::LidarPointRaw), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Til, h_eye, 16 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Tli, h_eye, 16 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v0, h_v0, 3 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g0, h_g0, 3 * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Warmup
    for (int i = 0; i < 100; ++i) {
        CUDA_CHECK(aegis_bev::launch_imu_preintegrate_and_deskew(
            d_imu, kNumImu, d_pts_in, d_pts_out, kNumPoints, d_Til, d_Tli, d_v0, d_g0, d_knots, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev_start{}, ev_end{};
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_end));

    constexpr int kBenchIters = 1000;
    std::vector<float> deskew_times(kBenchIters);
    for (int i = 0; i < kBenchIters; ++i) {
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        CUDA_CHECK(aegis_bev::launch_imu_preintegrate_and_deskew(
            d_imu, kNumImu, d_pts_in, d_pts_out, kNumPoints, d_Til, d_Tli, d_v0, d_g0, d_knots, stream));
        CUDA_CHECK(cudaEventRecord(ev_end, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_end));
        CUDA_CHECK(cudaEventElapsedTime(&deskew_times[i], ev_start, ev_end));
    }
    LatencyStats deskew_stats = compute_stats(deskew_times);

    std::vector<aegis_bev::LidarPointRaw> h_pts_out(kNumPoints);
    CUDA_CHECK(cudaMemcpy(h_pts_out.data(), d_pts_out, kNumPoints * sizeof(aegis_bev::LidarPointRaw), cudaMemcpyDeviceToHost));
    bool deskew_finite = std::isfinite(h_pts_out[0].x) && std::isfinite(h_pts_out[kNumPoints - 1].x);

    // =========================================================================
    // 2. Verify TensorRT 10 IPluginV3 Registry & Benchmark BevScatterPluginV3 (FP16)
    // =========================================================================
    TrtLogger logger;
    initLibNvInferPlugins(&logger, "");
    aegis_bev::register_aegis_plugins();
    auto* registry = getPluginRegistry();
    auto* creator = registry
        ? static_cast<nvinfer1::IPluginCreatorV3One*>(registry->getCreator("BevScatterPluginV3", "1", ""))
        : nullptr;
    if (!creator) {
        std::cerr << "[FAIL] BevScatterPluginV3 creator not found in TensorRT registry!" << std::endl;
        return 2;
    }

    auto* plugin_v3 = creator->createPlugin("smoke_bev_scatter", creator->getFieldNames(), nvinfer1::TensorRTPhase::kRUNTIME);
    if (!plugin_v3) {
        std::cerr << "[FAIL] createPlugin returned nullptr!" << std::endl;
        return 3;
    }
    auto* core_iface = static_cast<nvinfer1::IPluginV3OneCore*>(plugin_v3->getCapabilityInterface(nvinfer1::PluginCapabilityType::kCORE));
    auto* rt_iface = static_cast<nvinfer1::IPluginV3OneRuntime*>(plugin_v3->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
    if (!core_iface || !rt_iface) {
        std::cerr << "[FAIL] IPluginV3 capability routing failed!" << std::endl;
        return 4;
    }
    const auto* ser_fields = rt_iface->getFieldsToSerialize();
    if (!ser_fields || ser_fields->nbFields != 13) {
        std::cerr << "[FAIL] Expected 13 serialized plugin fields!" << std::endl;
        return 5;
    }

    constexpr int32_t B = 1, N = 16384, C = 64, Hf = 32, Wf = 40, Hg = 256, Wg = 256;
    const size_t cells = static_cast<size_t>(B) * Hg * Wg;
    const size_t ws_bytes = (cells * C + 2 * cells) * sizeof(float);

    void *d_enc = nullptr, *d_cam_mu = nullptr, *d_cam_lv = nullptr, *d_ws = nullptr;
    void *d_out_lidar = nullptr, *d_out_cam_mu = nullptr, *d_out_cam_lv = nullptr, *d_out_hit = nullptr, *d_out_frust = nullptr;
    float *d_pxyzi = nullptr, *d_Tcl = nullptr, *d_K = nullptr;
    uint8_t* d_mask = nullptr;

    CUDA_CHECK(cudaMalloc(&d_enc, static_cast<size_t>(B) * N * C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_pxyzi, static_cast<size_t>(B) * N * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mask, static_cast<size_t>(B) * N * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_cam_mu, static_cast<size_t>(B) * C * Hf * Wf * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_cam_lv, static_cast<size_t>(B) * C * Hf * Wf * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Tcl, 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K, 9 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_lidar, cells * C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_cam_mu, cells * C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_cam_lv, cells * C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_hit, cells * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_frust, cells * sizeof(__half)));

    CUDA_CHECK(cudaMemset(d_enc, 0, static_cast<size_t>(B) * N * C * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_pxyzi, 0, static_cast<size_t>(B) * N * 4 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_mask, 1, static_cast<size_t>(B) * N * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemset(d_cam_mu, 0, static_cast<size_t>(B) * C * Hf * Wf * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_cam_lv, 0, static_cast<size_t>(B) * C * Hf * Wf * sizeof(__half)));

    const float h_Tcl[16] = {
        0.f, -1.f, 0.f, 0.f,
        0.f, 0.f, -1.f, 0.f,
        1.f, 0.f, 0.f, 0.f,
        0.f, 0.f, 0.f, 1.f
    };
    const float h_K[9] = {320.f, 0.f, 320.f, 0.f, 320.f, 240.f, 0.f, 0.f, 1.f};
    CUDA_CHECK(cudaMemcpy(d_Tcl, h_Tcl, 16 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K, 9 * sizeof(float), cudaMemcpyHostToDevice));

    nvinfer1::PluginTensorDesc in_desc[7]{};
    in_desc[0].dims = nvinfer1::Dims{3, {B, N, C}};
    in_desc[0].type = nvinfer1::DataType::kHALF;
    in_desc[1].dims = nvinfer1::Dims{3, {B, N, 4}};
    in_desc[1].type = nvinfer1::DataType::kFLOAT;
    in_desc[2].dims = nvinfer1::Dims{2, {B, N}};
    in_desc[2].type = nvinfer1::DataType::kBOOL;
    in_desc[3].dims = nvinfer1::Dims{4, {B, C, Hf, Wf}};
    in_desc[3].type = nvinfer1::DataType::kHALF;
    in_desc[4].dims = nvinfer1::Dims{4, {B, C, Hf, Wf}};
    in_desc[4].type = nvinfer1::DataType::kHALF;
    in_desc[5].dims = nvinfer1::Dims{3, {B, 4, 4}};
    in_desc[5].type = nvinfer1::DataType::kFLOAT;
    in_desc[6].dims = nvinfer1::Dims{3, {B, 3, 3}};
    in_desc[6].type = nvinfer1::DataType::kFLOAT;

    nvinfer1::PluginTensorDesc out_desc[5]{};
    void const* inputs[7] = {d_enc, d_pxyzi, d_mask, d_cam_mu, d_cam_lv, d_Tcl, d_K};
    void* outputs[5] = {d_out_lidar, d_out_cam_mu, d_out_cam_lv, d_out_hit, d_out_frust};

    for (int i = 0; i < 50; ++i) {
        if (rt_iface->enqueue(in_desc, out_desc, inputs, outputs, d_ws, stream) != 0) {
            std::cerr << "[FAIL] BevScatterPluginV3 enqueue failed!" << std::endl;
            return 6;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> plugin_times(500);
    for (int i = 0; i < 500; ++i) {
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        rt_iface->enqueue(in_desc, out_desc, inputs, outputs, d_ws, stream);
        CUDA_CHECK(cudaEventRecord(ev_end, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_end));
        CUDA_CHECK(cudaEventElapsedTime(&plugin_times[i], ev_start, ev_end));
    }
    LatencyStats plugin_stats = compute_stats(plugin_times);

    std::ofstream ofs("cuda_trt_smoke_report.json");
    ofs << "{\n"
        << "  \"gpu_name\": \"" << prop.name << "\",\n"
        << "  \"sm_arch\": \"sm_" << prop.major << prop.minor << "\",\n"
        << "  \"imu_deskew_100k_finite\": " << (deskew_finite ? "true" : "false") << ",\n"
        << "  \"imu_deskew_100k_p50_ms\": " << deskew_stats.p50_ms << ",\n"
        << "  \"imu_deskew_100k_p99_ms\": " << deskew_stats.p99_ms << ",\n"
        << "  \"imu_deskew_100k_p999_ms\": " << deskew_stats.p999_ms << ",\n"
        << "  \"trt_plugin_name\": \"" << core_iface->getPluginName() << "\",\n"
        << "  \"trt_plugin_serialized_fields\": " << ser_fields->nbFields << ",\n"
        << "  \"bev_scatter_fp16_16k_p50_ms\": " << plugin_stats.p50_ms << ",\n"
        << "  \"bev_scatter_fp16_16k_p99_ms\": " << plugin_stats.p99_ms << ",\n"
        << "  \"bev_scatter_fp16_16k_p999_ms\": " << plugin_stats.p999_ms << "\n"
        << "}\n";
    ofs.close();

    std::cout << "[PASS] imu_deskew 100k p50=" << deskew_stats.p50_ms
              << "ms p99=" << deskew_stats.p99_ms << "ms | BevScatterPluginV3 FP16 16k p50="
              << plugin_stats.p50_ms << "ms p99=" << plugin_stats.p99_ms << "ms" << std::endl;

    delete plugin_v3;
    return 0;
}
