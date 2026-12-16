// Aegis-BEV end-to-end TensorRT 10.9 evaluator (pure C++17 / CUDA, zero Python in the loop).
//
//   aegis_trt_e2e_bench <onnx> <out_dir> <test_dir> <calib_dir> [hud_frames_per_robot=200]
//
// 1. Builds an FP16 engine and an INT8 (entropy-calibrated, FP16 fallback) engine from the ONNX
//    graph containing the custom BevScatterPluginV3.
// 2. For each engine, streams the *held-out test split* of real SubT-MRS frames (both robots)
//    through PerceptionEngine and measures:
//      - per-frame latency (IMU deskew, TensorRT, end-to-end) p50/p95/p99/p99.9 over >= 1800 runs
//      - occupancy IoU and traversability macro-F1 against the raycast ground truth, per robot
//      - INT8-vs-FP16 per-cell decision agreement
//      - closed-loop online SE(3) self-calibration convergence after a 3 deg / 5 cm mount knock,
//        plus two controls: no knock (drift check) and knock under full camera blackout (hold check)
// 3. Renders a 40 s Chaos-Injection HUD video over both robots with the FP16 engine.
// Outputs: trt_eval_metrics.json, benchmark_p50_p99_p999.csv, se3_convergence_curve.csv,
//          perfetto_trace.json, hud_frames/*.ppm

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "aegis_frame_io.hpp"
#include "latency_profiler.hpp"
#include "perception_engine.hpp"
#include "se3_types.hpp"
#include "trt_builder.hpp"

// Dependency-free ChaosHudRenderer class
#include "../demo/chaos_hud_renderer.cpp"

namespace fs = std::filesystem;
using aegis_bev::AegisFrame;
using aegis_bev::kBevCells;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int32_t kNumRobots = 2;
const char* kRobotKey[kNumRobots] = {"Corridor01_ugv_wheeled", "Floor01_spot_legged"};
const char* kRobotLabel[kNumRobots] = {"CORRIDOR01 - WHEELED UGV", "FLOOR01 - BOSTON DYNAMICS SPOT"};

// ---------------------------------------------------------------- small SE(3) helpers (row-major)
void identity4(float* m) {
    std::fill(m, m + 16, 0.0f);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

void mul4(const float* A, const float* B, float* C) {
    float tmp[16];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += A[r * 4 + k] * B[k * 4 + c];
            tmp[r * 4 + c] = s;
        }
    std::memcpy(C, tmp, sizeof(tmp));
}

void inv4_se3(const float* T, float* Ti) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) Ti[r * 4 + c] = T[c * 4 + r];
        Ti[r * 4 + 3] = -(Ti[r * 4 + 0] * T[3] + Ti[r * 4 + 1] * T[7] + Ti[r * 4 + 2] * T[11]);
    }
    Ti[12] = Ti[13] = Ti[14] = 0.0f;
    Ti[15] = 1.0f;
}

// Knock = [R(axis, angle) | t]
void make_knock(const float axis_in[3], float angle_rad, const float t[3], float* K) {
    float n = std::sqrt(axis_in[0] * axis_in[0] + axis_in[1] * axis_in[1] + axis_in[2] * axis_in[2]);
    const float x = axis_in[0] / n, y = axis_in[1] / n, z = axis_in[2] / n;
    const float c = std::cos(angle_rad), s = std::sin(angle_rad), C = 1.0f - c;
    identity4(K);
    K[0] = c + x * x * C;     K[1] = x * y * C - z * s; K[2] = x * z * C + y * s;
    K[4] = y * x * C + z * s; K[5] = c + y * y * C;     K[6] = y * z * C - x * s;
    K[8] = z * x * C - y * s; K[9] = z * y * C + x * s; K[10] = c + z * z * C;
    K[3] = t[0]; K[7] = t[1]; K[11] = t[2];
}

// Residual between estimate and ground truth: T_res = T_est * T_gt^-1
void residual_err(const float* T_est, const float* T_gt, double& rot_deg, double& trans_cm) {
    float Ti[16], R[16];
    inv4_se3(T_gt, Ti);
    mul4(T_est, Ti, R);
    const double tr = static_cast<double>(R[0]) + R[5] + R[10];
    const double cosv = std::max(-1.0, std::min(1.0, (tr - 1.0) * 0.5));
    rot_deg = std::acos(cosv) * 180.0 / kPi;
    trans_cm = 100.0 * std::sqrt(static_cast<double>(R[3]) * R[3] + static_cast<double>(R[7]) * R[7] +
                                 static_cast<double>(R[11]) * R[11]);
}

// ---------------------------------------------------------------- frame -> engine plumbing
void frame_to_points(const AegisFrame& f, std::vector<aegis_bev::LidarPointRaw>& pts) {
    pts.resize(f.num_pts);
    for (int32_t i = 0; i < f.num_pts; ++i) {
        pts[i].x = f.xyzi[4 * i + 0];
        pts[i].y = f.xyzi[4 * i + 1];
        pts[i].z = f.xyzi[4 * i + 2];
        pts[i].intensity = f.xyzi[4 * i + 3];
        pts[i].rel_time_sec = 0.0f;  // shards are already IMU-deskewed
        pts[i].pad0 = pts[i].pad1 = pts[i].pad2 = 0.0f;
    }
}

std::vector<aegis_bev::ImuSample> static_imu() {
    // Shards are already deskewed: feed a static 200 Hz window so the deskew kernel still runs
    // (and is timed) but applies an identity correction.
    std::vector<aegis_bev::ImuSample> imu(20);
    for (int i = 0; i < 20; ++i) {
        imu[i].timestamp_sec = 0.005 * i;
        imu[i].wx = imu[i].wy = imu[i].wz = 0.0f;
        imu[i].ax = imu[i].ay = 0.0f;
        imu[i].az = 9.81f;
        imu[i].pad0 = 0.0f;
    }
    return imu;
}

struct SegAcc {
    double inter = 0, uni = 0, tp_o = 0, fp_o = 0, fn_o = 0;
    double tp[3]{}, fp[3]{}, fn[3]{};
    int32_t frames = 0;

    void add(const float* occ_logit, const float* trav_logit, const AegisFrame& f) {
        for (int32_t i = 0; i < kBevCells; ++i) {
            if (f.observed[i]) {
                const bool p = occ_logit[i] > 0.0f;
                const bool g = f.occupancy[i] > 0;
                inter += (p && g);
                uni += (p || g);
                tp_o += (p && g);
                fp_o += (p && !g);
                fn_o += (!p && g);
            }
            const uint8_t gt = f.trav[i];
            if (gt != 255) {
                const float a = trav_logit[i], b = trav_logit[kBevCells + i], c = trav_logit[2 * kBevCells + i];
                int pc = 0;
                float best = a;
                if (b > best) { pc = 1; best = b; }
                if (c > best) { pc = 2; }
                for (int k = 0; k < 3; ++k) {
                    const bool pk = (pc == k), gk = (gt == k);
                    tp[k] += (pk && gk);
                    fp[k] += (pk && !gk);
                    fn[k] += (!pk && gk);
                }
            }
        }
        ++frames;
    }
    void merge(const SegAcc& o) {
        inter += o.inter; uni += o.uni; tp_o += o.tp_o; fp_o += o.fp_o; fn_o += o.fn_o;
        for (int k = 0; k < 3; ++k) { tp[k] += o.tp[k]; fp[k] += o.fp[k]; fn[k] += o.fn[k]; }
        frames += o.frames;
    }
    std::string json() const {
        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        double f1sum = 0;
        int nf1 = 0;
        double f1c[3]{-1, -1, -1};
        for (int k = 0; k < 3; ++k) {
            const double d = 2 * tp[k] + fp[k] + fn[k];
            if (d > 0) { f1c[k] = 2 * tp[k] / d; f1sum += f1c[k]; ++nf1; }
        }
        os << "{\"num_frames\": " << frames
           << ", \"occ_iou\": " << inter / std::max(uni, 1.0)
           << ", \"occ_precision\": " << tp_o / std::max(tp_o + fp_o, 1.0)
           << ", \"occ_recall\": " << tp_o / std::max(tp_o + fn_o, 1.0)
           << ", \"trav_macro_f1\": " << (nf1 ? f1sum / nf1 : 0.0)
           << ", \"trav_f1_free\": " << f1c[0] << ", \"trav_f1_rough\": " << f1c[1] << ", \"trav_f1_hazard\": " << f1c[2]
           << "}";
        return os.str();
    }
};

std::string lat_json(const aegis_bev::LatencyPercentiles& s, size_t n) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4) << "{\"samples\": " << n << ", \"p50_ms\": " << s.p50_ms
       << ", \"p95_ms\": " << s.p95_ms << ", \"p99_ms\": " << s.p99_ms << ", \"p999_ms\": " << s.p999_ms
       << ", \"mean_ms\": " << s.mean_ms << "}";
    return os.str();
}

struct ConvRow {
    std::string engine, condition;
    int step;
    double rot_mean, rot_median, trans_mean, trans_median;
};

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct EngineReport {
    std::string name;
    bool built = false;
    double build_sec = 0.0;
    size_t engine_bytes = 0;
    std::string json_body;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: aegis_trt_e2e_bench <onnx> <out_dir> <test_dir> <calib_dir> [hud_frames_per_robot=200]\n";
        return 2;
    }
    const std::string onnx_path = argv[1];
    const fs::path out_dir = argv[2];
    const fs::path test_dir = argv[3];
    const fs::path calib_dir = argv[4];
    const int32_t hud_per_robot = (argc >= 6) ? std::stoi(argv[5]) : 200;
    fs::create_directories(out_dir);
    const fs::path hud_dir = out_dir / "hud_frames";
    fs::create_directories(hud_dir);

    // ------------------------------------------------------------ load held-out test frames
    std::vector<AegisFrame> frames;
    for (int32_t i = 0;; ++i) {
        AegisFrame f;
        if (!aegis_bev::load_aegis_frame((test_dir / aegis_bev::aegis_frame_name(i)).string(), f)) break;
        if (f.robot_id < 0 || f.robot_id >= kNumRobots) f.robot_id = 0;
        frames.push_back(std::move(f));
    }
    if (frames.empty()) {
        std::cerr << "[TRT-E2E] No AEG2 test frames found in " << test_dir << std::endl;
        return 1;
    }
    std::vector<std::vector<int32_t>> by_robot(kNumRobots);
    for (int32_t i = 0; i < static_cast<int32_t>(frames.size()); ++i) by_robot[frames[i].robot_id].push_back(i);
    std::cout << "[TRT-E2E] Loaded " << frames.size() << " held-out frames (robot0=" << by_robot[0].size()
              << ", robot1=" << by_robot[1].size() << ")" << std::endl;

    float T_imu_from_lidar[16];
    identity4(T_imu_from_lidar);
    const auto imu = static_imu();
    std::vector<aegis_bev::LidarPointRaw> pts;
    std::vector<float> occ_logits(kBevCells), trav_logits(3 * kBevCells);
    std::vector<uint8_t> fp16_trav_cls(static_cast<size_t>(frames.size()) * kBevCells, 0);
    std::vector<uint8_t> fp16_occ_cls(static_cast<size_t>(frames.size()) * kBevCells, 0);
    std::vector<ConvRow> conv_rows;
    std::vector<EngineReport> reports;
    aegis_bev::LatencyPercentiles fp16_total{};
    bool have_fp16_lat = false;
    std::vector<aegis_bev::TraceEvent> trace_events;
    std::ofstream bench_csv(out_dir / "benchmark_p50_p99_p999.csv");
    bench_csv << "engine,stage,samples,p50_ms,p95_ms,p99_ms,p999_ms,mean_ms\n" << std::fixed << std::setprecision(4);

    for (const std::string variant : {"fp16", "int8"}) {
        EngineReport rep;
        rep.name = variant;
        const fs::path engine_path = out_dir / ("aegis_bev_" + variant + ".engine");
        aegis_bev::TrtBuildOptions opts;
        opts.image_h = 480;
        opts.image_w = 640;
        opts.min_points = 1;
        opts.opt_points = 16384;
        opts.max_points = 131072;
        opts.enable_fp16 = true;
        opts.enable_int8 = (variant == "int8");
        opts.workspace_mb = 1024;
        opts.calib_dir = calib_dir.string();
        opts.calib_cache_path = (out_dir / "int8_calibration.cache").string();
        opts.calib_max_frames = 64;

        std::cout << "[TRT-E2E] Building " << variant << " engine -> " << engine_path << std::endl;
        const auto tb0 = std::chrono::steady_clock::now();
        rep.built = aegis_bev::build_trt_engine_from_onnx(onnx_path, engine_path.string(), opts);
        rep.build_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
        aegis_bev::PerceptionEngine engine(480, 640, 131072);
        if (rep.built && !engine.load_engine(engine_path.string())) rep.built = false;
        if (!rep.built) {
            std::cerr << "[TRT-E2E] " << variant << " engine unavailable; continuing." << std::endl;
            reports.push_back(rep);
            if (variant == "fp16") return 1;  // FP16 is the deployment baseline: hard failure
            continue;
        }
        rep.engine_bytes = static_cast<size_t>(fs::file_size(engine_path));

        // -------------------------------------------------- accuracy + latency on real test frames
        aegis_bev::EngineRunResult res{};
        for (int w = 0; w < 20; ++w) {
            const AegisFrame& f = frames[w % frames.size()];
            frame_to_points(f, pts);
            engine.set_calibration(f.T_cl, f.K, T_imu_from_lidar);
            engine.infer_frame(imu.data(), 20, pts.data(), f.num_pts, f.rgb_chw.data(), res, false);
        }
        SegAcc acc[kNumRobots];
        double agree_trav = 0, agree_occ = 0, agree_n = 0;
        std::vector<float> s_deskew, s_trt, s_total;
        const int passes = 3;
        uint64_t cursor_us = 0;
        for (int pass = 0; pass < passes; ++pass) {
            for (size_t i = 0; i < frames.size(); ++i) {
                const AegisFrame& f = frames[i];
                frame_to_points(f, pts);
                engine.set_calibration(f.T_cl, f.K, T_imu_from_lidar);
                if (!engine.infer_frame(imu.data(), 20, pts.data(), f.num_pts, f.rgb_chw.data(), res, false)) {
                    std::cerr << "[TRT-E2E] infer_frame failed (" << variant << ", frame " << i << ")" << std::endl;
                    return 1;
                }
                s_deskew.push_back(static_cast<float>(res.deskew_ms));
                s_trt.push_back(static_cast<float>(res.trt_infer_ms));
                s_total.push_back(static_cast<float>(res.total_ms));
                if (variant == "fp16" && pass == 0 && i < 200) {
                    const uint64_t d_us = static_cast<uint64_t>(std::max(1.0, res.deskew_ms * 1000.0));
                    const uint64_t t_us = static_cast<uint64_t>(std::max(1.0, res.trt_infer_ms * 1000.0));
                    const uint64_t tot_us = static_cast<uint64_t>(std::max(1.0, res.total_ms * 1000.0));
                    trace_events.push_back({"imu_deskew", "cuda", cursor_us, d_us, 1, 1});
                    trace_events.push_back({"trt_fp16_infer", "tensorrt", cursor_us + d_us, t_us, 1, 1});
                    trace_events.push_back({"frame_e2e", "pipeline", cursor_us, tot_us, 1, 0});
                    cursor_us += tot_us + 200;
                }
                if (pass != 0) continue;
                engine.get_last_raw_logits(occ_logits.data(), trav_logits.data());
                acc[f.robot_id].add(occ_logits.data(), trav_logits.data(), f);
                uint8_t* tcls = fp16_trav_cls.data() + i * kBevCells;
                uint8_t* ocls = fp16_occ_cls.data() + i * kBevCells;
                for (int32_t c = 0; c < kBevCells; ++c) {
                    const float a = trav_logits[c], b = trav_logits[kBevCells + c], d = trav_logits[2 * kBevCells + c];
                    uint8_t pc = 0;
                    float best = a;
                    if (b > best) { pc = 1; best = b; }
                    if (d > best) { pc = 2; }
                    const uint8_t po = occ_logits[c] > 0.0f ? 1 : 0;
                    if (variant == "fp16") {
                        tcls[c] = pc;
                        ocls[c] = po;
                    } else if (f.observed[c]) {
                        agree_trav += (tcls[c] == pc);
                        agree_occ += (ocls[c] == po);
                        agree_n += 1;
                    }
                }
            }
        }
        const auto L_d = aegis_bev::LatencyProfiler::summarize(s_deskew);
        const auto L_t = aegis_bev::LatencyProfiler::summarize(s_trt);
        const auto L_e = aegis_bev::LatencyProfiler::summarize(s_total);
        if (variant == "fp16") { fp16_total = L_e; have_fp16_lat = true; }
        for (auto [stage, L] : {std::pair<const char*, aegis_bev::LatencyPercentiles>{"imu_deskew", L_d},
                                {"trt_infer", L_t}, {"e2e_total", L_e}}) {
            bench_csv << variant << "," << stage << "," << s_total.size() << "," << L.p50_ms << "," << L.p95_ms << ","
                      << L.p99_ms << "," << L.p999_ms << "," << L.mean_ms << "\n";
        }
        std::cout << "[TRT-E2E] " << variant << " e2e p50=" << L_e.p50_ms << " p99=" << L_e.p99_ms
                  << " p99.9=" << L_e.p999_ms << " ms over " << s_total.size() << " real frames" << std::endl;

        // -------------------------------------------------- closed-loop SE(3) convergence
        const float axes[6][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, 1}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1}};
        const float tdirs[6][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
        constexpr int kSteps = 30;
        constexpr float kAlpha = 0.25f;
        for (const std::string cond : {"knock_3deg_5cm", "no_knock_drift", "knock_under_camera_blackout"}) {
            std::vector<std::vector<double>> rot(kSteps + 1), trans(kSteps + 1);
            std::vector<float> black(static_cast<size_t>(3) * 480 * 640, 0.0f);
            for (int r = 0; r < kNumRobots; ++r) {
                const auto& idx = by_robot[r];
                if (static_cast<int>(idx.size()) < kSteps + 1) continue;
                const int trials = 6;
                for (int k = 0; k < trials; ++k) {
                    const int start = static_cast<int>((idx.size() - kSteps - 1) * k / std::max(1, trials - 1));
                    const AegisFrame& f0 = frames[idx[start]];
                    float T_est[16], Kn[16];
                    const float tvec[3] = {0.05f * tdirs[k][0], 0.05f * tdirs[k][1], 0.05f * tdirs[k][2]};
                    if (cond == "no_knock_drift") identity4(Kn);
                    else make_knock(axes[k], 3.0f * static_cast<float>(kPi) / 180.0f, tvec, Kn);
                    mul4(Kn, f0.T_cl, T_est);
                    for (int s = 0; s <= kSteps; ++s) {
                        const AegisFrame& fs_ = frames[idx[start + s]];
                        double re, te;
                        residual_err(T_est, fs_.T_cl, re, te);
                        rot[s].push_back(re);
                        trans[s].push_back(te);
                        if (s == kSteps) break;
                        frame_to_points(fs_, pts);
                        engine.set_calibration(T_est, fs_.K, T_imu_from_lidar);
                        const float* rgb = (cond == "knock_under_camera_blackout") ? black.data() : fs_.rgb_chw.data();
                        engine.infer_frame(imu.data(), 20, pts.data(), fs_.num_pts, rgb, res, true, kAlpha);
                        engine.get_current_T_cam_from_lidar(T_est);
                    }
                }
            }
            for (int s = 0; s <= kSteps; ++s) {
                if (rot[s].empty()) continue;
                double rm = 0, tm = 0;
                for (double v : rot[s]) rm += v;
                for (double v : trans[s]) tm += v;
                conv_rows.push_back({variant, cond, s, rm / rot[s].size(), median(rot[s]), tm / trans[s].size(), median(trans[s])});
            }
        }

        // -------------------------------------------------- report body
        SegAcc all;
        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "\"accuracy\": {";
        for (int r = 0; r < kNumRobots; ++r) {
            os << "\"" << kRobotKey[r] << "\": " << acc[r].json() << ", ";
            all.merge(acc[r]);
        }
        os << "\"all\": " << all.json() << "}, ";
        os << "\"latency\": {\"imu_deskew\": " << lat_json(L_d, s_deskew.size()) << ", \"trt_infer\": "
           << lat_json(L_t, s_trt.size()) << ", \"e2e_total\": " << lat_json(L_e, s_total.size()) << "}";
        if (variant == "int8" && agree_n > 0) {
            os << ", \"agreement_vs_fp16_observed_cells\": {\"traversability\": " << agree_trav / agree_n
               << ", \"occupancy\": " << agree_occ / agree_n << "}";
        }
        rep.json_body = os.str();
        reports.push_back(rep);
    }
    bench_csv.close();
    aegis_bev::LatencyProfiler::write_perfetto_json((out_dir / "perfetto_trace.json").string(), trace_events);

    {
        std::ofstream c(out_dir / "se3_convergence_curve.csv");
        c << "engine,condition,step,rot_err_deg_mean,rot_err_deg_median,trans_err_cm_mean,trans_err_cm_median\n";
        c << std::fixed << std::setprecision(5);
        for (const auto& r : conv_rows)
            c << r.engine << "," << r.condition << "," << r.step << "," << r.rot_mean << "," << r.rot_median << ","
              << r.trans_mean << "," << r.trans_median << "\n";
    }
    {
        std::ofstream j(out_dir / "trt_eval_metrics.json");
        j << std::fixed << std::setprecision(4) << "{\n  \"num_test_frames\": " << frames.size() << ",\n  \"engines\": {";
        for (size_t i = 0; i < reports.size(); ++i) {
            const auto& r = reports[i];
            j << (i ? ",\n" : "\n") << "    \"" << r.name << "\": {\"built\": " << (r.built ? "true" : "false")
              << ", \"build_sec\": " << r.build_sec << ", \"engine_bytes\": " << r.engine_bytes;
            if (r.built) j << ", " << r.json_body;
            j << "}";
        }
        j << "\n  }\n}\n";
    }

    // ------------------------------------------------------------ 40 s Chaos HUD (FP16 engine)
    aegis_bev::PerceptionEngine engine(480, 640, 131072);
    if (!engine.load_engine((out_dir / "aegis_bev_fp16.engine").string())) {
        std::cerr << "[TRT-E2E] HUD: failed to reload FP16 engine" << std::endl;
        return 1;
    }
    const double p99 = have_fp16_lat ? fp16_total.p99_ms : 0.0;
    std::vector<uint8_t> canvas(static_cast<size_t>(aegis_bev::ChaosHudRenderer::kWidth) * aegis_bev::ChaosHudRenderer::kHeight * 3, 18);
    std::vector<uint8_t> static_cls(kBevCells), aegis_cls(kBevCells);
    std::vector<float> cam_trust(kBevCells, 0.5f);
    std::vector<float> rgb_buf;
    aegis_bev::EngineRunResult res{};
    int32_t hud_written = 0;
    const float hud_axis[3] = {0.0f, 1.0f, 0.0f};  // camera-frame yaw
    const float hud_t[3] = {0.05f, 0.0f, 0.0f};
    for (int r = 0; r < kNumRobots; ++r) {
        const auto& idx = by_robot[r];
        const int n = std::min<int>(hud_per_robot, static_cast<int>(idx.size()));
        float T_static[16], T_aegis[16], Kn[16];
        make_knock(hud_axis, 3.0f * static_cast<float>(kPi) / 180.0f, hud_t, Kn);
        for (int i = 0; i < n; ++i) {
            const AegisFrame& f = frames[idx[i]];
            const float t_sec = static_cast<float>(i) / 10.0f;
            const float seg_len = static_cast<float>(n) / 10.0f;
            const float t_knock = 0.25f * seg_len, t_black0 = 0.6f * seg_len, t_black1 = 0.85f * seg_len;
            if (i == 0) {
                std::memcpy(T_static, f.T_cl, sizeof(T_static));
                std::memcpy(T_aegis, f.T_cl, sizeof(T_aegis));
            }
            if (i == static_cast<int>(t_knock * 10.0f)) {
                mul4(Kn, T_static, T_static);
                mul4(Kn, T_aegis, T_aegis);
            }
            const bool knocked = t_sec >= t_knock;
            const bool blackout = (t_sec >= t_black0 && t_sec < t_black1);
            rgb_buf = f.rgb_chw;
            if (blackout) std::fill(rgb_buf.begin(), rgb_buf.end(), 0.0f);
            frame_to_points(f, pts);

            engine.set_calibration(T_static, f.K, T_imu_from_lidar);
            engine.infer_frame(imu.data(), 20, pts.data(), f.num_pts, rgb_buf.data(), res, false);
            engine.get_last_bev_outputs(static_cls.data(), nullptr);
            engine.set_calibration(T_aegis, f.K, T_imu_from_lidar);
            engine.infer_frame(imu.data(), 20, pts.data(), f.num_pts, rgb_buf.data(), res, true, 0.25f);
            engine.get_current_T_cam_from_lidar(T_aegis);
            engine.get_last_bev_outputs(aegis_cls.data(), cam_trust.data());

            double es_r, es_t, ea_r, ea_t;
            residual_err(T_static, f.T_cl, es_r, es_t);
            residual_err(T_aegis, f.T_cl, ea_r, ea_t);

            using H = aegis_bev::ChaosHudRenderer;
            std::fill(canvas.begin(), canvas.end(), static_cast<uint8_t>(14));
            // Camera panel (top-left)
            for (int32_t y = 0; y < 360; ++y) {
                const int32_t sy = std::min(479, (y * 480) / 360);
                for (int32_t x = 0; x < 640; ++x) {
                    const int32_t sx = std::min(639, (x * 640) / 640);
                    const size_t s = static_cast<size_t>(sy) * 640 + sx;
                    const size_t d = (static_cast<size_t>(y) * H::kWidth + x) * 3;
                    for (int ch = 0; ch < 3; ++ch)
                        canvas[d + ch] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, rgb_buf[ch * 480 * 640 + s] * 255.0f)));
                }
            }
            H::render_bev_panel(canvas, 640, 0, 640, 360, static_cls.data(), f.observed.data());
            H::render_bev_panel(canvas, 0, 360, 640, 360, aegis_cls.data(), f.observed.data());
            H::render_trust_panel(canvas, 640, 360, 640, 360, cam_trust.data());
            H::fill_rect(canvas, 638, 0, 4, 720, 60, 64, 72);
            H::fill_rect(canvas, 0, 358, 1280, 4, 60, 64, 72);

            char buf[160];
            const char* phase = blackout ? "CAMERA BLACKOUT" : (knocked ? "MOUNT KNOCK 3.0 DEG + 5 CM" : "NOMINAL");
            const uint8_t pr = blackout ? 235 : (knocked ? 240 : 80), pg = blackout ? 70 : (knocked ? 170 : 220), pb = blackout ? 70 : (knocked ? 40 : 120);
            H::draw_text(canvas, 10, 10, kRobotLabel[r], 2, 235, 235, 235);
            H::draw_text(canvas, 10, 32, phase, 2, pr, pg, pb);
            std::snprintf(buf, sizeof(buf), "T = %4.1f S   REAL SUBT-MRS TEST FRAME %d", t_sec, idx[i]);
            H::draw_text(canvas, 10, 336, buf, 2, 200, 200, 200);

            H::draw_text(canvas, 650, 10, "STATIC CALIBRATION", 2, 235, 235, 235);
            std::snprintf(buf, sizeof(buf), "EXTRINSIC ERR %.2f DEG %.1f CM", es_r, es_t);
            H::draw_text(canvas, 650, 32, buf, 2, es_r > 0.5 ? 240 : 120, es_r > 0.5 ? 90 : 220, es_r > 0.5 ? 80 : 120);

            H::draw_text(canvas, 10, 370, "AEGIS-BEV ONLINE SE(3) SELF-CALIBRATION", 2, 235, 235, 235);
            std::snprintf(buf, sizeof(buf), "EXTRINSIC ERR %.2f DEG %.1f CM", ea_r, ea_t);
            H::draw_text(canvas, 10, 392, buf, 2, ea_r > 0.5 ? 240 : 120, ea_r > 0.5 ? 90 : 220, ea_r > 0.5 ? 80 : 120);
            H::draw_text(canvas, 10, 696, "GREEN FREE  AMBER ROUGH  RED HAZARD", 2, 200, 200, 200);

            H::draw_text(canvas, 650, 370, "CAMERA TRUST (PRECISION GATE)", 2, 235, 235, 235);
            std::snprintf(buf, sizeof(buf), "TRT FP16 T4  FRAME %.2f MS  P99 %.2f MS", res.total_ms, p99);
            H::draw_text(canvas, 650, 696, buf, 2, 200, 200, 200);

            H::write_ppm((hud_dir / ("frame_" + std::to_string(1000000 + hud_written).substr(1) + ".ppm")).string(), canvas);
            ++hud_written;
        }
    }
    std::cout << "[TRT-E2E] Wrote " << hud_written << " HUD frames to " << hud_dir << std::endl;
    return 0;
}
