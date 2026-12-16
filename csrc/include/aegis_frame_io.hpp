#pragma once

// Binary frame container shared by the Python staging step (`build_and_bench_trt.py`), the
// TensorRT INT8 entropy calibrator, and the C++ accuracy-parity / HUD evaluator.
//
// Layout (little endian), "AEG2":
//   char    magic[4]            = {'A','E','G','2'}
//   int32   robot_id            (0 = Corridor01 wheeled UGV, 1 = Floor01 Spot legged)
//   int32   num_pts             (<= 16384, already IMU-deskewed, linspace-subsampled like training)
//   float   T_cam_from_lidar[16]  (row-major, ground-truth nominal extrinsics)
//   float   K_cam[9]              (row-major, rescaled to 640x480)
//   float   rgb_chw[3*480*640]    (in [0,1])
//   float   points_xyzi[num_pts*4]
//   uint8   occupancy[256*256], observed_mask[256*256], traversability[256*256] (255 = unobserved)

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace aegis_bev {

constexpr int32_t kFrameH = 480;
constexpr int32_t kFrameW = 640;
constexpr int32_t kBevCells = 256 * 256;

struct AegisFrame {
    int32_t robot_id = 0;
    int32_t num_pts = 0;
    float T_cl[16]{};
    float K[9]{};
    std::vector<float> rgb_chw;      // 3*H*W
    std::vector<float> xyzi;         // num_pts*4
    std::vector<uint8_t> occupancy;  // kBevCells
    std::vector<uint8_t> observed;   // kBevCells
    std::vector<uint8_t> trav;       // kBevCells
};

inline std::string aegis_frame_name(int32_t idx) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "frame_%06d.bin", idx);
    return std::string(buf);
}

inline bool load_aegis_frame(const std::string& path, AegisFrame& f) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    char magic[4]{};
    ifs.read(magic, 4);
    if (std::memcmp(magic, "AEG2", 4) != 0) return false;
    ifs.read(reinterpret_cast<char*>(&f.robot_id), sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(&f.num_pts), sizeof(int32_t));
    if (f.num_pts < 0 || f.num_pts > (1 << 20)) return false;
    ifs.read(reinterpret_cast<char*>(f.T_cl), 16 * sizeof(float));
    ifs.read(reinterpret_cast<char*>(f.K), 9 * sizeof(float));
    f.rgb_chw.resize(static_cast<size_t>(3) * kFrameH * kFrameW);
    ifs.read(reinterpret_cast<char*>(f.rgb_chw.data()), static_cast<std::streamsize>(f.rgb_chw.size() * sizeof(float)));
    f.xyzi.resize(static_cast<size_t>(f.num_pts) * 4);
    ifs.read(reinterpret_cast<char*>(f.xyzi.data()), static_cast<std::streamsize>(f.xyzi.size() * sizeof(float)));
    f.occupancy.resize(kBevCells);
    f.observed.resize(kBevCells);
    f.trav.resize(kBevCells);
    ifs.read(reinterpret_cast<char*>(f.occupancy.data()), kBevCells);
    ifs.read(reinterpret_cast<char*>(f.observed.data()), kBevCells);
    ifs.read(reinterpret_cast<char*>(f.trav.data()), kBevCells);
    return static_cast<bool>(ifs);
}

}  // namespace aegis_bev
