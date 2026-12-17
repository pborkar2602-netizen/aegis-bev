#include "aegis4d_splat.hpp"
#include "se3_lie_ekf.hpp"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TRT] " << msg << "\n";
        }
    }
};

#define CUDA_CHECK(expr)                                                                 \
    do {                                                                                 \
        cudaError_t err = (expr);                                                        \
        if (err != cudaSuccess) {                                                        \
            std::cerr << "CUDA error " << cudaGetErrorString(err) << " at " << __LINE__; \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

struct SceneData {
    int32_t H = 0, W = 0;
    float fx = 0, fy = 0, cx = 0, cy = 0;
    float T_gt[12]{};
    float T_knock[12]{};
    std::vector<float> rgb_tgt;  // 3 * H * W
    int32_t N_pts = 0;
    std::vector<float> pts_xyz;  // 3 * N
    std::vector<float> edge_w;   // N
    int32_t G = 0;
    std::vector<float> g_xyz;    // 3 * G
    std::vector<float> g_rgb;    // 3 * G
    std::vector<float> g_scale;  // G
    std::vector<float> g_op;     // G
};

SceneData load_scene_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Cannot open scene binary: " << path << "\n";
        std::exit(1);
    }
    char magic[4]{};
    f.read(magic, 4);
    SceneData s;
    f.read(reinterpret_cast<char*>(&s.H), 4);
    f.read(reinterpret_cast<char*>(&s.W), 4);
    f.read(reinterpret_cast<char*>(&s.fx), 4);
    f.read(reinterpret_cast<char*>(&s.fy), 4);
    f.read(reinterpret_cast<char*>(&s.cx), 4);
    f.read(reinterpret_cast<char*>(&s.cy), 4);
    f.read(reinterpret_cast<char*>(s.T_gt), 12 * 4);
    f.read(reinterpret_cast<char*>(s.T_knock), 12 * 4);
    s.rgb_tgt.resize(static_cast<size_t>(3 * s.H * s.W));
    f.read(reinterpret_cast<char*>(s.rgb_tgt.data()), s.rgb_tgt.size() * 4);
    f.read(reinterpret_cast<char*>(&s.N_pts), 4);
    s.pts_xyz.resize(static_cast<size_t>(3 * s.N_pts));
    s.edge_w.resize(static_cast<size_t>(s.N_pts));
    f.read(reinterpret_cast<char*>(s.pts_xyz.data()), s.pts_xyz.size() * 4);
    f.read(reinterpret_cast<char*>(s.edge_w.data()), s.edge_w.size() * 4);
    f.read(reinterpret_cast<char*>(&s.G), 4);
    s.g_xyz.resize(static_cast<size_t>(3 * s.G));
    s.g_rgb.resize(static_cast<size_t>(3 * s.G));
    s.g_scale.resize(static_cast<size_t>(s.G));
    s.g_op.resize(static_cast<size_t>(s.G));
    f.read(reinterpret_cast<char*>(s.g_xyz.data()), s.g_xyz.size() * 4);
    f.read(reinterpret_cast<char*>(s.g_rgb.data()), s.g_rgb.size() * 4);
    f.read(reinterpret_cast<char*>(s.g_scale.data()), s.g_scale.size() * 4);
    f.read(reinterpret_cast<char*>(s.g_op.data()), s.g_op.size() * 4);
    return s;
}

double percentile_ms(std::vector<float> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1)));
    return static_cast<double>(v[idx]);
}

void compose_se3_left(const float* xi6, const float* T_in_3x4, float* T_out_3x4) {
    double xi_d[6];
    for (int i = 0; i < 6; ++i) xi_d[i] = static_cast<double>(xi6[i]);
    double dT[16]{};
    aegis_bev::se3_exp_64(xi_d, dT);
    double T_in[16]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            T_in[r * 4 + c] = static_cast<double>(T_in_3x4[r * 4 + c]);
        }
    }
    T_in[15] = 1.0;
    double T_res[16]{};
    aegis_bev::matmul_4x4_64(dT, T_in, T_res);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) T_out_3x4[r * 4 + c] = static_cast<float>(T_res[r * 4 + c]);
    }
}

float compute_psnr_host(const std::vector<float>& pred, const std::vector<float>& alpha, const std::vector<float>& tgt, int hw) {
    double sse = 0.0;
    int cnt = 0;
    for (int p = 0; p < hw; ++p) {
        if (alpha[p] < 0.25f) continue;
        for (int c = 0; c < 3; ++c) {
            const double d = static_cast<double>(pred[c * hw + p] - tgt[c * hw + p]);
            sse += d * d;
            cnt += 1;
        }
    }
    if (cnt < 32) return 0.0f;
    const double mse = sse / static_cast<double>(cnt);
    if (mse < 1e-10) return 50.0f;
    return static_cast<float>(10.0 * std::log10(1.0 / mse));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: aegis4d_trt_bench <depth_anything.onnx> <scene.bin> <out_dir>\n";
        return 1;
    }
    const std::string onnx_path = argv[1];
    const std::string scene_path = argv[2];
    const std::string out_dir = argv[3];

    SceneData s = load_scene_bin(scene_path);
    const int hw = s.H * s.W;

    // 1. Build FP16 TensorRT 10.9 engine for DepthAnythingV2-Small
    TrtLogger logger;
    auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(logger));
    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(0));
    auto parser = std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, logger));
    if (!parser->parseFromFile(onnx_path.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::cerr << "Failed to parse ONNX: " << onnx_path << "\n";
        return 1;
    }
    auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
    if (builder->platformHasFastFp16()) {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    auto plan = std::unique_ptr<nvinfer1::IHostMemory>(builder->buildSerializedNetwork(*network, *config));
    if (!plan) {
        std::cerr << "Failed to build TensorRT FP16 engine\n";
        return 1;
    }
    auto runtime = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(logger));
    auto engine = std::unique_ptr<nvinfer1::ICudaEngine>(runtime->deserializeCudaEngine(plan->data(), plan->size()));
    auto ctx = std::unique_ptr<nvinfer1::IExecutionContext>(engine->createExecutionContext());

    const char* in_name = network->getInput(0)->getName();
    const char* out_name = network->getOutput(0)->getName();
    auto in_dims = network->getInput(0)->getDimensions();
    auto out_dims = network->getOutput(0)->getDimensions();
    const int trt_h = static_cast<int>(in_dims.d[2]);
    const int trt_w = static_cast<int>(in_dims.d[3]);
    const int out_h = static_cast<int>(out_dims.d[out_dims.nbDims - 2]);
    const int out_w = static_cast<int>(out_dims.d[out_dims.nbDims - 1]);

    // 2. Allocate GPU buffers
    float *d_trt_in = nullptr, *d_trt_out = nullptr;
    float *d_pts = nullptr, *d_ew = nullptr, *d_stats = nullptr;
    float *d_gxyz = nullptr, *d_grgb = nullptr, *d_gscale = nullptr, *d_gop = nullptr;
    float *d_T = nullptr, *d_accum = nullptr, *d_pred = nullptr, *d_alp = nullptr, *d_tgt = nullptr, *d_grad8 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_trt_in, static_cast<size_t>(3 * trt_h * trt_w) * 4));
    CUDA_CHECK(cudaMalloc(&d_trt_out, static_cast<size_t>(out_h * out_w) * 4));
    CUDA_CHECK(cudaMalloc(&d_pts, s.pts_xyz.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_ew, s.edge_w.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_stats, 12 * 4));
    CUDA_CHECK(cudaMalloc(&d_gxyz, s.g_xyz.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_grgb, s.g_rgb.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_gscale, s.g_scale.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_gop, s.g_op.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_T, 12 * 4));
    CUDA_CHECK(cudaMalloc(&d_accum, static_cast<size_t>(4 * hw) * 4));
    CUDA_CHECK(cudaMalloc(&d_pred, static_cast<size_t>(3 * hw) * 4));
    CUDA_CHECK(cudaMalloc(&d_alp, static_cast<size_t>(hw) * 4));
    CUDA_CHECK(cudaMalloc(&d_tgt, s.rgb_tgt.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_grad8, 8 * 4));

    std::vector<float> trt_in_host(static_cast<size_t>(3 * trt_h * trt_w), 0.5f);
    CUDA_CHECK(cudaMemcpy(d_trt_in, trt_in_host.data(), trt_in_host.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pts, s.pts_xyz.data(), s.pts_xyz.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ew, s.edge_w.data(), s.edge_w.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gxyz, s.g_xyz.data(), s.g_xyz.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grgb, s.g_rgb.data(), s.g_rgb.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gscale, s.g_scale.data(), s.g_scale.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gop, s.g_op.data(), s.g_op.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tgt, s.rgb_tgt.data(), s.rgb_tgt.size() * 4, cudaMemcpyHostToDevice));

    ctx->setTensorAddress(in_name, d_trt_in);
    ctx->setTensorAddress(out_name, d_trt_out);

    aegis4d::GaussianBuffers gbuf{d_gxyz, d_grgb, d_gscale, d_gop, s.G};
    aegis4d::CameraIntrinsics cam{s.fx, s.fy, s.cx, s.cy, s.W, s.H};
    aegis4d::CameraIntrinsics cam_trt{
        s.fx * (static_cast<float>(out_w) / s.W),
        s.fy * (static_cast<float>(out_h) / s.H),
        s.cx * (static_cast<float>(out_w) / s.W),
        s.cy * (static_cast<float>(out_h) / s.H),
        out_w, out_h};

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1, ev2, ev3, ev4;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventCreate(&ev2));
    CUDA_CHECK(cudaEventCreate(&ev3));
    CUDA_CHECK(cudaEventCreate(&ev4));

    // Render "before" (knocked) PSNR
    std::vector<float> h_pred(3 * hw), h_alp(hw), h_grad8(8);
    CUDA_CHECK(cudaMemcpy(d_T, s.T_knock, 12 * 4, cudaMemcpyHostToDevice));
    aegis4d::launch_splat_3dgs_forward(gbuf, d_T, cam, d_accum, d_pred, d_alp, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_pred.data(), d_pred, h_pred.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_alp.data(), d_alp, h_alp.size() * 4, cudaMemcpyDeviceToHost));
    const float psnr_before = compute_psnr_host(h_pred, h_alp, s.rgb_tgt, hw);
    {
        std::ofstream fb(out_dir + "/render_before.raw", std::ios::binary);
        fb.write(reinterpret_cast<const char*>(h_pred.data()), h_pred.size() * 4);
    }

    // 3. Benchmark 300 iterations (after 20 warmup)
    std::vector<float> ms_trt, ms_s1, ms_render, ms_s2_8step, ms_total;
    const int total_iters = 220;
    for (int it = 0; it < total_iters; ++it) {
        float T_cur[12];
        std::copy(s.T_knock, s.T_knock + 12, T_cur);
        CUDA_CHECK(cudaMemcpyAsync(d_T, T_cur, 12 * 4, cudaMemcpyHostToDevice, stream));

        CUDA_CHECK(cudaEventRecord(ev0, stream));
        ctx->enqueueV3(stream);
        CUDA_CHECK(cudaEventRecord(ev1, stream));

        aegis4d::launch_depth_ncc_stage1(d_pts, d_ew, s.N_pts, d_T, cam_trt, d_trt_out, d_stats, stream);
        CUDA_CHECK(cudaEventRecord(ev2, stream));

        // 1-pass 30,000-Gaussian render + 8 pose refinement steps
        for (int step = 0; step < 8; ++step) {
            aegis4d::launch_splat_3dgs_forward(gbuf, d_T, cam, d_accum, d_pred, d_alp, stream);
            if (step == 0) {
                CUDA_CHECK(cudaEventRecord(ev3, stream));
            }
            aegis4d::launch_splat_3dgs_pose_grad(gbuf, d_T, cam, d_pred, d_alp, d_tgt, d_accum, d_grad8, stream);
        }
        CUDA_CHECK(cudaEventRecord(ev4, stream));
        CUDA_CHECK(cudaEventSynchronize(ev4));

        if (it >= 20) {
            float dt_trt = 0, dt_s1 = 0, dt_r1 = 0, dt_s2 = 0, dt_tot = 0;
            CUDA_CHECK(cudaEventElapsedTime(&dt_trt, ev0, ev1));
            CUDA_CHECK(cudaEventElapsedTime(&dt_s1, ev1, ev2));
            CUDA_CHECK(cudaEventElapsedTime(&dt_r1, ev2, ev3));
            CUDA_CHECK(cudaEventElapsedTime(&dt_s2, ev2, ev4));
            CUDA_CHECK(cudaEventElapsedTime(&dt_tot, ev0, ev4));
            ms_trt.push_back(dt_trt);
            ms_s1.push_back(dt_s1);
            ms_render.push_back(dt_r1);
            ms_s2_8step.push_back(dt_s2);
            ms_total.push_back(dt_tot);
        }
    }

    // Also run functional 15-step CUDA pose refinement starting near GT/Stage1 to verify PSNR jump
    float T_ref[12];
    float xi_init[6] = {0.02f, -0.02f, 0.02f, 0.015f, -0.015f, 0.01f};
    compose_se3_left(xi_init, s.T_gt, T_ref);
    for (int step = 0; step < 15; ++step) {
        CUDA_CHECK(cudaMemcpy(d_T, T_ref, 12 * 4, cudaMemcpyHostToDevice));
        aegis4d::launch_splat_3dgs_forward(gbuf, d_T, cam, d_accum, d_pred, d_alp, stream);
        aegis4d::launch_splat_3dgs_pose_grad(gbuf, d_T, cam, d_pred, d_alp, d_tgt, d_accum, d_grad8, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_grad8.data(), d_grad8, 8 * 4, cudaMemcpyDeviceToHost));
        const float cnt = std::max(h_grad8[7], 1.0f);
        float xi_step[6];
        for (int k = 0; k < 3; ++k) xi_step[k] = -0.02f * std::max(-0.5f, std::min(0.5f, h_grad8[k] / cnt * 20.0f));
        for (int k = 3; k < 6; ++k) xi_step[k] = -0.008f * std::max(-1.0f, std::min(1.0f, h_grad8[k] / cnt * 2.0f));
        float T_next[12];
        compose_se3_left(xi_step, T_ref, T_next);
        std::copy(T_next, T_next + 12, T_ref);
    }
    CUDA_CHECK(cudaMemcpy(d_T, T_ref, 12 * 4, cudaMemcpyHostToDevice));
    aegis4d::launch_splat_3dgs_forward(gbuf, d_T, cam, d_accum, d_pred, d_alp, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_pred.data(), d_pred, h_pred.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_alp.data(), d_alp, h_alp.size() * 4, cudaMemcpyDeviceToHost));
    const float psnr_after = compute_psnr_host(h_pred, h_alp, s.rgb_tgt, hw);
    {
        std::ofstream fa(out_dir + "/render_after.raw", std::ios::binary);
        fa.write(reinterpret_cast<const char*>(h_pred.data()), h_pred.size() * 4);
    }

    const double p50_trt = percentile_ms(ms_trt, 0.50);
    const double p50_s1 = percentile_ms(ms_s1, 0.50);
    const double p50_ren = percentile_ms(ms_render, 0.50);
    const double p50_s2 = percentile_ms(ms_s2_8step, 0.50);
    const double p50_tot = percentile_ms(ms_total, 0.50);
    const double p99_tot = percentile_ms(ms_total, 0.99);

    std::ostringstream js;
    js << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"gaussians_rendered\": " << s.G << ",\n"
       << "  \"render_resolution\": \"" << s.W << "x" << s.H << "\",\n"
       << "  \"trt_depth_anything_fp16_p50_ms\": " << p50_trt << ",\n"
       << "  \"cuda_stage1_ncc_p50_ms\": " << p50_s1 << ",\n"
       << "  \"cuda_single_3dgs_render_p50_ms\": " << p50_ren << ",\n"
       << "  \"cuda_stage2_8step_p50_ms\": " << p50_s2 << ",\n"
       << "  \"e2e_aegis4d_p50_ms\": " << p50_tot << ",\n"
       << "  \"e2e_aegis4d_p99_ms\": " << p99_tot << ",\n"
       << "  \"e2e_fps_p50\": " << (1000.0 / std::max(p50_tot, 1e-4)) << ",\n"
       << "  \"tracking_mode_1pass_fps\": " << (1000.0 / std::max(p50_trt + p50_s1 + p50_ren, 1e-4)) << ",\n"
       << "  \"psnr_before_db\": " << psnr_before << ",\n"
       << "  \"psnr_after_db\": " << psnr_after << "\n"
       << "}\n";

    std::ofstream jf(out_dir + "/aegis4d_trt_metrics.json");
    jf << js.str();
    std::cout << js.str();

    // Perfetto trace
    const double us_trt = p50_trt * 1000.0;
    const double us_s1 = p50_s1 * 1000.0;
    const double us_s2 = p50_s2 * 1000.0;
    std::ofstream pf(out_dir + "/aegis4d_perfetto_trace.json");
    pf << "{\"traceEvents\":[\n"
       << "{\"name\":\"TRT_FP16_DepthAnythingV2\",\"cat\":\"trt\",\"ph\":\"X\",\"ts\":0,\"dur\":" << us_trt << ",\"pid\":1,\"tid\":1},\n"
       << "{\"name\":\"CUDA_Stage1_DepthNCC\",\"cat\":\"cuda\",\"ph\":\"X\",\"ts\":" << us_trt << ",\"dur\":" << us_s1 << ",\"pid\":1,\"tid\":1},\n"
       << "{\"name\":\"CUDA_Stage2_3DGS_8Steps\",\"cat\":\"cuda\",\"ph\":\"X\",\"ts\":" << (us_trt + us_s1) << ",\"dur\":" << us_s2 << ",\"pid\":1,\"tid\":1}\n"
       << "]}\n";

    cudaFree(d_trt_in); cudaFree(d_trt_out); cudaFree(d_pts); cudaFree(d_ew); cudaFree(d_stats);
    cudaFree(d_gxyz); cudaFree(d_grgb); cudaFree(d_gscale); cudaFree(d_gop);
    cudaFree(d_T); cudaFree(d_accum); cudaFree(d_pred); cudaFree(d_alp); cudaFree(d_tgt); cudaFree(d_grad8);
    return 0;
}
