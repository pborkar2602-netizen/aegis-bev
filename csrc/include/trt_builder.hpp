#pragma once

#include <cstdint>
#include <string>

namespace aegis_bev {

struct TrtBuildOptions {
    int32_t image_h = 480;
    int32_t image_w = 640;
    int32_t min_points = 1;
    int32_t opt_points = 32768;
    int32_t max_points = 131072;
    bool enable_fp16 = true;
    bool enable_int8 = false;
    size_t workspace_mb = 1024;
    // INT8 post-training quantization (IInt8EntropyCalibrator2). Calibration frames are "AEG2"
    // .bin files (see aegis_frame_io.hpp) drawn from the *training* split only, padded to
    // exactly `opt_points` points so they match the calibration profile (MIN = OPT = MAX).
    std::string calib_dir;
    std::string calib_cache_path;
    int32_t calib_max_frames = 64;
};

// Parse an ONNX graph containing `aegis::BevScatterPluginV3`, configure dynamic
// MIN/OPT/MAX point-count optimization profiles, pin FP32 on se(3) & precision
// sensitivity layers where needed, and serialize an optimized TensorRT .engine plan.
bool build_trt_engine_from_onnx(
    const std::string& onnx_path,
    const std::string& engine_out_path,
    const TrtBuildOptions& opts = TrtBuildOptions{}
);

}  // namespace aegis_bev
