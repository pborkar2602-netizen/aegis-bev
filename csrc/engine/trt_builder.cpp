#include "trt_builder.hpp"
#include "aegis_frame_io.hpp"
#include "bev_scatter_plugin.hpp"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace aegis_bev {
namespace {

class BuilderLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, char const* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[AegisTrtBuilder] " << msg << std::endl;
        }
    }
};

// Implicit-quantization INT8 PTQ is deprecated (not removed) in TensorRT 10.1+ in favour of
// explicit Q/DQ graphs; it remains fully functional in 10.9 and needs no extra tooling, so we
// silence the deprecation warnings locally.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

// Streams real SubT-MRS training-split frames (both robots) into the builder for entropy
// calibration. Every batch is padded to exactly `num_points` so it matches the calibration
// profile (TensorRT overwrites MIN/MAX of the calibration profile with OPT).
class SubtInt8EntropyCalibrator final : public nvinfer1::IInt8EntropyCalibrator2 {
public:
    SubtInt8EntropyCalibrator(const std::string& dir, std::string cache_path, int32_t max_frames, int32_t num_points)
        : cache_path_(std::move(cache_path)), num_points_(num_points) {
        namespace fs = std::filesystem;
        if (!dir.empty() && fs::is_directory(dir)) {
            for (const auto& e : fs::directory_iterator(dir)) {
                if (e.path().extension() == ".bin") files_.push_back(e.path().string());
            }
            std::sort(files_.begin(), files_.end());
            if (static_cast<int32_t>(files_.size()) > max_frames) files_.resize(max_frames);
        }
        cudaMalloc(&d_rgb_, sizeof(float) * 3ULL * kFrameH * kFrameW);
        cudaMalloc(&d_pts_, sizeof(float) * 4ULL * num_points_);
        cudaMalloc(&d_mask_, sizeof(uint8_t) * static_cast<size_t>(num_points_));
        cudaMalloc(&d_T_, sizeof(float) * 16);
        cudaMalloc(&d_K_, sizeof(float) * 9);
        h_pts_.assign(4ULL * num_points_, 0.0f);
        h_mask_.assign(static_cast<size_t>(num_points_), 0);
        std::cout << "[AegisTrtBuilder] INT8 calibrator: " << files_.size() << " frames from " << dir << std::endl;
    }

    ~SubtInt8EntropyCalibrator() override {
        cudaFree(d_rgb_); cudaFree(d_pts_); cudaFree(d_mask_); cudaFree(d_T_); cudaFree(d_K_);
    }

    size_t num_frames() const { return files_.size(); }

    int32_t getBatchSize() const noexcept override { return 1; }

    bool getBatch(void* bindings[], char const* names[], int32_t nbBindings) noexcept override {
        AegisFrame f;
        while (next_ < files_.size()) {
            const std::string& path = files_[next_++];
            if (!load_aegis_frame(path, f)) {
                std::cerr << "[AegisTrtBuilder] Skipping unreadable calibration frame " << path << std::endl;
                continue;
            }
            const int32_t n = std::min(f.num_pts, num_points_);
            std::fill(h_pts_.begin(), h_pts_.end(), 0.0f);
            std::fill(h_mask_.begin(), h_mask_.end(), static_cast<uint8_t>(0));
            std::memcpy(h_pts_.data(), f.xyzi.data(), sizeof(float) * 4ULL * n);
            std::fill(h_mask_.begin(), h_mask_.begin() + n, static_cast<uint8_t>(1));
            cudaMemcpy(d_rgb_, f.rgb_chw.data(), sizeof(float) * f.rgb_chw.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_pts_, h_pts_.data(), sizeof(float) * h_pts_.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_mask_, h_mask_.data(), h_mask_.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_T_, f.T_cl, sizeof(float) * 16, cudaMemcpyHostToDevice);
            cudaMemcpy(d_K_, f.K, sizeof(float) * 9, cudaMemcpyHostToDevice);
            for (int32_t i = 0; i < nbBindings; ++i) {
                const std::string nm = names[i] ? names[i] : "";
                if (nm == "rgb") bindings[i] = d_rgb_;
                else if (nm == "points_xyzi") bindings[i] = d_pts_;
                else if (nm == "point_valid_mask") bindings[i] = d_mask_;
                else if (nm == "T_cam_from_lidar") bindings[i] = d_T_;
                else if (nm == "K_cam") bindings[i] = d_K_;
                else {
                    std::cerr << "[AegisTrtBuilder] Unknown calibration binding: " << nm << std::endl;
                    return false;
                }
            }
            return cudaDeviceSynchronize() == cudaSuccess;
        }
        return false;
    }

    void const* readCalibrationCache(std::size_t& length) noexcept override {
        cache_.clear();
        length = 0;
        if (cache_path_.empty()) return nullptr;
        std::ifstream ifs(cache_path_, std::ios::binary);
        if (!ifs.is_open()) return nullptr;
        cache_.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        length = cache_.size();
        return length ? cache_.data() : nullptr;
    }

    void writeCalibrationCache(void const* ptr, std::size_t length) noexcept override {
        if (cache_path_.empty() || !ptr) return;
        std::ofstream ofs(cache_path_, std::ios::binary);
        ofs.write(static_cast<const char*>(ptr), static_cast<std::streamsize>(length));
    }

private:
    std::vector<std::string> files_;
    size_t next_ = 0;
    std::string cache_path_;
    std::vector<char> cache_;
    int32_t num_points_;
    std::vector<float> h_pts_;
    std::vector<uint8_t> h_mask_;
    void* d_rgb_ = nullptr;
    void* d_pts_ = nullptr;
    void* d_mask_ = nullptr;
    void* d_T_ = nullptr;
    void* d_K_ = nullptr;
};

void set_profile_dims(nvinfer1::IOptimizationProfile* p, const TrtBuildOptions& o, int32_t mn, int32_t op, int32_t mx) {
    using S = nvinfer1::OptProfileSelector;
    const nvinfer1::Dims4 rgb{1, 3, o.image_h, o.image_w};
    p->setDimensions("rgb", S::kMIN, rgb);
    p->setDimensions("rgb", S::kOPT, rgb);
    p->setDimensions("rgb", S::kMAX, rgb);
    p->setDimensions("points_xyzi", S::kMIN, nvinfer1::Dims3{1, mn, 4});
    p->setDimensions("points_xyzi", S::kOPT, nvinfer1::Dims3{1, op, 4});
    p->setDimensions("points_xyzi", S::kMAX, nvinfer1::Dims3{1, mx, 4});
    p->setDimensions("point_valid_mask", S::kMIN, nvinfer1::Dims2{1, mn});
    p->setDimensions("point_valid_mask", S::kOPT, nvinfer1::Dims2{1, op});
    p->setDimensions("point_valid_mask", S::kMAX, nvinfer1::Dims2{1, mx});
    for (auto sel : {S::kMIN, S::kOPT, S::kMAX}) {
        p->setDimensions("T_cam_from_lidar", sel, nvinfer1::Dims3{1, 4, 4});
        p->setDimensions("K_cam", sel, nvinfer1::Dims3{1, 3, 3});
    }
}

}  // namespace

bool build_trt_engine_from_onnx(
    const std::string& onnx_path,
    const std::string& engine_out_path,
    const TrtBuildOptions& opts
) {
    BuilderLogger logger;
    initLibNvInferPlugins(&logger, "");
    register_aegis_plugins();

    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (!builder) return false;

    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0));
    if (!network) return false;

    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser) return false;

    if (!parser->parseFromFile(onnx_path.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::cerr << "[AegisTrtBuilder] Failed to parse ONNX: " << onnx_path << std::endl;
        return false;
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    if (!config) return false;

    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, opts.workspace_mb * (1ULL << 20));
    if (opts.enable_fp16) {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    // Dynamic Optimization Profile for variable LiDAR sweep density
    auto* profile = builder->createOptimizationProfile();
    set_profile_dims(profile, opts, opts.min_points, opts.opt_points, opts.max_points);
    config->addOptimizationProfile(profile);

    std::unique_ptr<SubtInt8EntropyCalibrator> calibrator;
    if (opts.enable_int8) {
        calibrator = std::make_unique<SubtInt8EntropyCalibrator>(
            opts.calib_dir, opts.calib_cache_path, opts.calib_max_frames, opts.opt_points);
        if (calibrator->num_frames() == 0) {
            std::cerr << "[AegisTrtBuilder] INT8 requested but no calibration frames found in '" << opts.calib_dir << "'" << std::endl;
            return false;
        }
        config->setFlag(nvinfer1::BuilderFlag::kINT8);
        auto* cal_profile = builder->createOptimizationProfile();
        set_profile_dims(cal_profile, opts, opts.opt_points, opts.opt_points, opts.opt_points);
        if (!config->setCalibrationProfile(cal_profile)) {
            std::cerr << "[AegisTrtBuilder] setCalibrationProfile failed" << std::endl;
            return false;
        }
        config->setInt8Calibrator(calibrator.get());
    }

    if (opts.enable_int8) {
        // Pin FP32 precision only on float-producing se(3) regression layers under INT8 PTQ.
        config->setFlag(nvinfer1::BuilderFlag::kPREFER_PRECISION_CONSTRAINTS);
        int32_t pinned = 0;
        for (int32_t i = 0; i < network->getNbLayers(); ++i) {
            auto* layer = network->getLayer(i);
            const char* lname = layer->getName();
            const bool is_sensitive = lname && (
                std::strstr(lname, "decalib_head") != nullptr ||
                std::strstr(lname, "se3_head") != nullptr ||
                std::strstr(lname, "Tanh") != nullptr
            );
            if (!is_sensitive) {
                continue;
            }
            const auto ltype = layer->getType();
            const bool is_float_op =
                (ltype == nvinfer1::LayerType::kCONVOLUTION) ||
                (ltype == nvinfer1::LayerType::kMATRIX_MULTIPLY) ||
                (ltype == nvinfer1::LayerType::kACTIVATION) ||
                (ltype == nvinfer1::LayerType::kELEMENTWISE) ||
                (ltype == nvinfer1::LayerType::kREDUCE) ||
                (ltype == nvinfer1::LayerType::kSCALE) ||
                (ltype == nvinfer1::LayerType::kUNARY);
            if (!is_float_op || layer->getNbOutputs() <= 0) {
                continue;
            }
            bool all_float_outputs = true;
            for (int32_t o = 0; o < layer->getNbOutputs(); ++o) {
                auto* out_tensor = layer->getOutput(o);
                if (!out_tensor || out_tensor->getType() != nvinfer1::DataType::kFLOAT) {
                    all_float_outputs = false;
                    break;
                }
            }
            if (all_float_outputs) {
                layer->setPrecision(nvinfer1::DataType::kFLOAT);
                ++pinned;
            }
        }
        std::cout << "[AegisTrtBuilder] Pinned " << pinned << " se(3) head layers to FP32; int8=on" << std::endl;
    }

    std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    if (!plan) {
        std::cerr << "[AegisTrtBuilder] buildSerializedNetwork failed!" << std::endl;
        return false;
    }

    std::ofstream ofs(engine_out_path, std::ios::binary);
    if (!ofs.is_open()) {
        return false;
    }
    ofs.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    return ofs.good();
}

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

}  // namespace aegis_bev
