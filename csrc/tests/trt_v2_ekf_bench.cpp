// Aegis-BEV v2.0 TensorRT 10.9 + Float64 Lie-Group SE(3) EKF End-to-End Evaluator.
//
//   aegis_trt_v2_ekf_bench <v2_onnx> <out_dir> <test_dir> <calib_dir>
//
// Builds FP16 and INT8 TensorRT 10.9 engines from `aegis_bev_v2_ekf.onnx` (including custom
// BevScatterPluginV3 + pred_xi_log_var output), benchmarks 1,800 held-out real frames with
// GPU IMU deskew + TensorRT inference + C++ Float64 Se3LieGroupEkf step, verifies C++ BEV
// accuracy parity and INT8-vs-FP16 agreement, and runs 30-step closed-loop SE(3) rollouts
// comparing Se3LieGroupEkf (`use_lie_ekf=true`) vs. FixedDamping (`alpha=0.25f`).
//
// Outputs:
//   - trt_v2_eval_metrics.json
//   - benchmark_v2_p50_p99_p999.csv
//   - cpp_ekf_vs_damped_curves.csv
//   - perfetto_trace_v2.json

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "aegis_frame_io.hpp"
#include "latency_profiler.hpp"
#include "perception_engine.hpp"
#include "se3_lie_ekf.hpp"
#include "se3_types.hpp"
#include "trt_builder.hpp"

namespace fs = std::filesystem;
using aegis_bev::AegisFrame;
using aegis_bev::kBevCells;

namespace {

constexpr int32_t kNumRobots = 2;
const char* kRobotKey[kNumRobots] = {"Corridor01_ugv_wheeled", "Floor01_spot_legged"};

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

void make_knock(const float axis_in[3], float angle_rad, const float t[3], float* K) {
    const float n = std::sqrt(axis_in[0] * axis_in[0] + axis_in[1] * axis_in[1] + axis_in[2] * axis_in[2]);
    const float x = axis_in[0] / n, y = axis_in[1] / n, z = axis_in[2] / n;
    const float c = std::cos(angle_rad), s = std::sin(angle_rad), C = 1.0f - c;
    identity4(K);
    K[0] = c + x * x * C;     K[1] = x * y * C - z * s; K[2] = x * z * C + y * s;
    K[4] = y * x * C + z * s; K[5] = c + y * y * C;     K[6] = y * z * C - x * s;
    K[8] = z * x * C - y * s; K[9] = z * y * C + x * s; K[10] = c + z * z * C;
    K[3] = t[0]; K[7] = t[1]; K[11] = t[2];
}

void residual_err_64(const float* T_est_f32, const float* T_gt_f32, double& rot_deg, double& trans_cm) {
    double Te[16], Tg[16];
    for (int i = 0; i < 16; ++i) {
        Te[i] = static_cast<double>(T_est_f32[i]);
        Tg[i] = static_cast<double>(T_gt_f32[i]);
    }
    aegis_bev::se3_residual_deg_cm_64(Te, Tg, rot_deg, trans_cm);
}

void frame_to_points(const AegisFrame& f, std::vector<aegis_bev::LidarPointRaw>& pts) {
    pts.resize(f.num_pts);
    for (int32_t i = 0; i < f.num_pts; ++i) {
        pts[i].x = f.xyzi[4 * i + 0];
        pts[i].y = f.xyzi[4 * i + 1];
        pts[i].z = f.xyzi[4 * i + 2];
        pts[i].intensity = f.xyzi[4 * i + 3];
        pts[i].rel_time_sec = 0.0f;
        pts[i].pad0 = pts[i].pad1 = pts[i].pad2 = 0.0f;
    }
}

std::vector<aegis_bev::ImuSample> static_imu() {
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

double mean_vec(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}

double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct EngineReport {
    std::string name;
    bool built = false;
    bool has_log_var = false;
    double build_sec = 0.0;
    size_t engine_bytes = 0;
    std::string json_body;
};

struct ClosedLoopRow {
    std::string scenario;
    int step;
    double ekf_rot_mean, ekf_rot_med, ekf_trans_mean, ekf_trans_med;
    double damped_rot_mean, damped_rot_med, damped_trans_mean, damped_trans_med;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: aegis_trt_v2_ekf_bench <v2_onnx> <out_dir> <test_dir> <calib_dir>\n";
        return 2;
    }
    const std::string onnx_path = argv[1];
    const fs::path out_dir = argv[2];
    const fs::path test_dir = argv[3];
    const fs::path calib_dir = argv[4];
    fs::create_directories(out_dir);

    std::vector<AegisFrame> frames;
    for (int32_t i = 0;; ++i) {
        AegisFrame f;
        if (!aegis_bev::load_aegis_frame((test_dir / aegis_bev::aegis_frame_name(i)).string(), f)) break;
        if (f.robot_id < 0 || f.robot_id >= kNumRobots) f.robot_id = 0;
        frames.push_back(std::move(f));
    }
    if (frames.empty()) {
        std::cerr << "[TRT-V2-EKF] No AEG2 test frames found in " << test_dir << std::endl;
        return 1;
    }
    std::vector<std::vector<int32_t>> by_robot(kNumRobots);
    for (int32_t i = 0; i < static_cast<int32_t>(frames.size()); ++i) by_robot[frames[i].robot_id].push_back(i);
    std::cout << "[TRT-V2-EKF] Loaded " << frames.size() << " held-out frames (robot0=" << by_robot[0].size()
              << ", robot1=" << by_robot[1].size() << ")" << std::endl;

    float T_imu_from_lidar[16];
    identity4(T_imu_from_lidar);
    const auto imu = static_imu();
    std::vector<aegis_bev::LidarPointRaw> pts;
    std::vector<float> occ_logits(kBevCells), trav_logits(3 * kBevCells);
    std::vector<uint8_t> fp16_trav_cls(static_cast<size_t>(frames.size()) * kBevCells, 0);
    std::vector<uint8_t> fp16_occ_cls(static_cast<size_t>(frames.size()) * kBevCells, 0);
    std::vector<EngineReport> reports;
    std::vector<aegis_bev::TraceEvent> trace_events;
    std::vector<ClosedLoopRow> cl_rows;
    std::ostringstream cl_summary_os;
    bool cl_ran = false;

    std::ofstream bench_csv(out_dir / "benchmark_v2_p50_p99_p999.csv");
    bench_csv << "engine,stage,samples,p50_ms,p95_ms,p99_ms,p999_ms,mean_ms\n" << std::fixed << std::setprecision(4);

    for (const std::string variant : {"fp16", "int8"}) {
        EngineReport rep;
        rep.name = variant;
        const fs::path engine_path = out_dir / ("aegis_bev_v2_" + variant + ".engine");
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
        opts.calib_cache_path = (out_dir / "int8_v2_calibration.cache").string();
        opts.calib_max_frames = 64;

        std::cout << "[TRT-V2-EKF] Building " << variant << " engine -> " << engine_path << std::endl;
        const auto tb0 = std::chrono::steady_clock::now();
        rep.built = aegis_bev::build_trt_engine_from_onnx(onnx_path, engine_path.string(), opts);
        rep.build_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();

        aegis_bev::PerceptionEngine engine(480, 640, 131072);
        if (rep.built && !engine.load_engine(engine_path.string())) rep.built = false;
        if (!rep.built) {
            std::cerr << "[TRT-V2-EKF] " << variant << " engine unavailable; continuing." << std::endl;
            reports.push_back(rep);
            if (variant == "fp16") return 1;
            continue;
        }
        rep.has_log_var = engine.has_log_var_output();
        if (!rep.has_log_var) {
            std::cerr << "[TRT-V2-EKF] Engine missing required 'pred_xi_log_var' output!" << std::endl;
            return 1;
        }
        rep.engine_bytes = static_cast<size_t>(fs::file_size(engine_path));

        // -------------------------------------------------- 1,800-frame latency + accuracy with Lie EKF
        aegis_bev::EngineRunResult res{};
        for (int w = 0; w < 20; ++w) {
            const AegisFrame& f = frames[w % frames.size()];
            frame_to_points(f, pts);
            engine.set_calibration(f.T_cl, f.K, T_imu_from_lidar);
            engine.infer_frame(imu.data(), 20, pts.data(), f.num_pts, f.rgb_chw.data(), res, true, 0.25f, true);
        }

        SegAcc acc[kNumRobots];
        double agree_trav = 0, agree_occ = 0, agree_n = 0;
        std::vector<float> s_deskew, s_trt, s_ekf, s_total;
        constexpr int kPasses = 3;
        uint64_t cursor_us = 0;

        for (int pass = 0; pass < kPasses; ++pass) {
            for (size_t i = 0; i < frames.size(); ++i) {
                const AegisFrame& f = frames[i];
                frame_to_points(f, pts);
                engine.set_calibration(f.T_cl, f.K, T_imu_from_lidar);
                if (!engine.infer_frame(imu.data(), 20, pts.data(), f.num_pts, f.rgb_chw.data(), res, true, 0.25f, true)) {
                    std::cerr << "[TRT-V2-EKF] infer_frame failed (" << variant << ", frame " << i << ")" << std::endl;
                    return 1;
                }
                s_deskew.push_back(static_cast<float>(res.deskew_ms));
                s_trt.push_back(static_cast<float>(res.trt_infer_ms));
                s_ekf.push_back(static_cast<float>(res.ekf_ms));
                s_total.push_back(static_cast<float>(res.total_ms));

                if (variant == "fp16" && pass == 0 && i < 200) {
                    const uint64_t d_us = static_cast<uint64_t>(std::max(1.0, res.deskew_ms * 1000.0));
                    const uint64_t t_us = static_cast<uint64_t>(std::max(1.0, res.trt_infer_ms * 1000.0));
                    const uint64_t e_us = static_cast<uint64_t>(std::max(1.0, res.ekf_ms * 1000.0));
                    const uint64_t tot_us = d_us + t_us + e_us;
                    trace_events.push_back({"imu_deskew", "cuda", cursor_us, d_us, 1, 1});
                    trace_events.push_back({"trt_v2_fp16_infer", "tensorrt", cursor_us + d_us, t_us, 1, 1});
                    trace_events.push_back({"lie_ekf_step_f64", "ekf", cursor_us + d_us + t_us, e_us, 1, 1});
                    trace_events.push_back({"frame_e2e_v2", "pipeline", cursor_us, tot_us, 1, 0});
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
        const auto L_k = aegis_bev::LatencyProfiler::summarize(s_ekf);
        const auto L_e = aegis_bev::LatencyProfiler::summarize(s_total);
        for (auto [stage, L] : {
                 std::pair<const char*, aegis_bev::LatencyPercentiles>{"imu_deskew", L_d},
                 {"trt_infer", L_t},
                 {"lie_ekf", L_k},
                 {"e2e_total", L_e}}) {
            bench_csv << variant << "," << stage << "," << s_total.size() << "," << L.p50_ms << "," << L.p95_ms << ","
                      << L.p99_ms << "," << L.p999_ms << "," << L.mean_ms << "\n";
        }
        std::cout << "[TRT-V2-EKF] " << variant << " e2e p50=" << L_e.p50_ms << " p99=" << L_e.p99_ms
                  << " ekf_mean=" << L_k.mean_ms << " ms over " << s_total.size() << " real frames" << std::endl;

        SegAcc all;
        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "\"accuracy\": {";
        for (int r = 0; r < kNumRobots; ++r) {
            os << "\"" << kRobotKey[r] << "\": " << acc[r].json() << ", ";
            all.merge(acc[r]);
        }
        os << "\"all\": " << all.json() << "}, ";
        os << "\"latency\": {\"imu_deskew\": " << lat_json(L_d, s_deskew.size())
           << ", \"trt_infer\": " << lat_json(L_t, s_trt.size())
           << ", \"lie_ekf\": " << lat_json(L_k, s_ekf.size())
           << ", \"e2e_total\": " << lat_json(L_e, s_total.size()) << "}";
        if (variant == "int8" && agree_n > 0) {
            os << ", \"agreement_vs_fp16_observed_cells\": {\"traversability\": " << agree_trav / agree_n
               << ", \"occupancy\": " << agree_occ / agree_n << "}";
        }
        rep.json_body = os.str();
        reports.push_back(rep);

        // -------------------------------------------------- C++ closed-loop rollouts on FP16 engine
        if (variant == "fp16") {
            const float axes[6][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, 1}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1}};
            const float tdirs[6][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
            constexpr int kSteps = 30;
            constexpr float kAlpha = 0.25f;
            const std::vector<std::string> scenarios = {
                "knock_3deg_5cm",
                "knock_5deg_10cm",
                "sustained_blackout_drift",
                "knock_then_blackout_then_clear",
                "mid_mission_knock_t10",
            };
            std::vector<float> black(static_cast<size_t>(3) * 480 * 640, 0.0f);
            cl_summary_os << std::fixed << std::setprecision(4);

            for (size_t s_i = 0; s_i < scenarios.size(); ++s_i) {
                const std::string& scen = scenarios[s_i];
                std::vector<std::vector<double>> erot(kSteps + 1), etrans(kSteps + 1);
                std::vector<std::vector<double>> drot(kSteps + 1), dtrans(kSteps + 1);

                for (int r = 0; r < kNumRobots; ++r) {
                    const auto& idx = by_robot[r];
                    if (static_cast<int>(idx.size()) < kSteps + 1) continue;
                    const int trials = 6;
                    for (int k = 0; k < trials; ++k) {
                        const int start = static_cast<int>((idx.size() - kSteps - 1) * k / std::max(1, trials - 1));
                        const AegisFrame& f0 = frames[idx[start]];
                        float T_init[16], Kn[16];
                        if (scen == "knock_5deg_10cm") {
                            const float tvec[3] = {0.10f * tdirs[k][0], 0.10f * tdirs[k][1], 0.10f * tdirs[k][2]};
                            make_knock(axes[k], 5.0f * static_cast<float>(aegis_bev::kPi64) / 180.0f, tvec, Kn);
                        } else if (scen == "knock_3deg_5cm" || scen == "knock_then_blackout_then_clear") {
                            const float tvec[3] = {0.05f * tdirs[k][0], 0.05f * tdirs[k][1], 0.05f * tdirs[k][2]};
                            make_knock(axes[k], 3.0f * static_cast<float>(aegis_bev::kPi64) / 180.0f, tvec, Kn);
                        } else {
                            identity4(Kn);
                        }
                        mul4(Kn, f0.T_cl, T_init);

                        // 1) Rollout A: C++ Float64 Se3LieGroupEkf (zero-oracle blind prior)
                        float T_ekf[16];
                        std::memcpy(T_ekf, T_init, sizeof(T_ekf));
                        engine.set_calibration(T_ekf, f0.K, T_imu_from_lidar);
                        for (int s = 0; s <= kSteps; ++s) {
                            if (scen == "mid_mission_knock_t10" && s == 10) {
                                float K_mid[16], T_shocked[16];
                                const float tvec[3] = {0.08f * tdirs[k][0], 0.08f * tdirs[k][1], 0.08f * tdirs[k][2]};
                                make_knock(axes[k], 4.0f * static_cast<float>(aegis_bev::kPi64) / 180.0f, tvec, K_mid);
                                mul4(K_mid, T_ekf, T_shocked);
                                std::memcpy(T_ekf, T_shocked, sizeof(T_ekf));
                                engine.set_calibration(T_ekf, frames[idx[start + s]].K, T_imu_from_lidar);
                            }
                            const AegisFrame& fs_ = frames[idx[start + s]];
                            double re, te;
                            residual_err_64(T_ekf, fs_.T_cl, re, te);
                            erot[s].push_back(re);
                            etrans[s].push_back(te);
                            if (s == kSteps) break;
                            frame_to_points(fs_, pts);
                            engine.set_intrinsics(fs_.K);
                            const bool is_black = (scen == "sustained_blackout_drift") ||
                                                  (scen == "knock_then_blackout_then_clear" && s < 15);
                            const float* rgb = is_black ? black.data() : fs_.rgb_chw.data();
                            engine.infer_frame(imu.data(), 20, pts.data(), fs_.num_pts, rgb, res, true, kAlpha, true);
                            engine.get_current_T_cam_from_lidar(T_ekf);
                        }

                        // 2) Rollout B: Fixed-damping SE(3) update on the exact same TRT v2 engine
                        float T_damp[16];
                        std::memcpy(T_damp, T_init, sizeof(T_damp));
                        engine.set_calibration(T_damp, f0.K, T_imu_from_lidar);
                        for (int s = 0; s <= kSteps; ++s) {
                            if (scen == "mid_mission_knock_t10" && s == 10) {
                                float K_mid[16], T_shocked[16];
                                const float tvec[3] = {0.08f * tdirs[k][0], 0.08f * tdirs[k][1], 0.08f * tdirs[k][2]};
                                make_knock(axes[k], 4.0f * static_cast<float>(aegis_bev::kPi64) / 180.0f, tvec, K_mid);
                                mul4(K_mid, T_damp, T_shocked);
                                std::memcpy(T_damp, T_shocked, sizeof(T_damp));
                                engine.set_calibration(T_damp, frames[idx[start + s]].K, T_imu_from_lidar);
                            }
                            const AegisFrame& fs_ = frames[idx[start + s]];
                            double re, te;
                            residual_err_64(T_damp, fs_.T_cl, re, te);
                            drot[s].push_back(re);
                            dtrans[s].push_back(te);
                            if (s == kSteps) break;
                            frame_to_points(fs_, pts);
                            engine.set_intrinsics(fs_.K);
                            const bool is_black = (scen == "sustained_blackout_drift") ||
                                                  (scen == "knock_then_blackout_then_clear" && s < 15);
                            const float* rgb = is_black ? black.data() : fs_.rgb_chw.data();
                            engine.infer_frame(imu.data(), 20, pts.data(), fs_.num_pts, rgb, res, true, kAlpha, false);
                            engine.get_current_T_cam_from_lidar(T_damp);
                        }
                    }
                }

                for (int s = 0; s <= kSteps; ++s) {
                    cl_rows.push_back({
                        scen, s,
                        mean_vec(erot[s]), median_vec(erot[s]), mean_vec(etrans[s]), median_vec(etrans[s]),
                        mean_vec(drot[s]), median_vec(drot[s]), mean_vec(dtrans[s]), median_vec(dtrans[s]),
                    });
                }
                cl_summary_os << (s_i ? ",\n    \"" : "    \"") << scen << "\": {"
                              << "\"lie_ekf\": {\"init_rot_deg\": " << mean_vec(erot[0])
                              << ", \"step1_rot_deg\": " << mean_vec(erot[1])
                              << ", \"final_rot_deg\": " << mean_vec(erot[kSteps])
                              << ", \"final_trans_cm\": " << mean_vec(etrans[kSteps]) << "}, "
                              << "\"fixed_damping\": {\"init_rot_deg\": " << mean_vec(drot[0])
                              << ", \"step1_rot_deg\": " << mean_vec(drot[1])
                              << ", \"final_rot_deg\": " << mean_vec(drot[kSteps])
                              << ", \"final_trans_cm\": " << mean_vec(dtrans[kSteps]) << "}}";
            }
            cl_ran = true;
        }
    }
    bench_csv.close();
    aegis_bev::LatencyProfiler::write_perfetto_json((out_dir / "perfetto_trace_v2.json").string(), trace_events);

    {
        std::ofstream c(out_dir / "cpp_ekf_vs_damped_curves.csv");
        c << "scenario,step,ekf_rot_mean_deg,ekf_rot_median_deg,ekf_trans_mean_cm,ekf_trans_median_cm,"
          << "damped_rot_mean_deg,damped_rot_median_deg,damped_trans_mean_cm,damped_trans_median_cm\n";
        c << std::fixed << std::setprecision(5);
        for (const auto& r : cl_rows) {
            c << r.scenario << "," << r.step << ","
              << r.ekf_rot_mean << "," << r.ekf_rot_med << "," << r.ekf_trans_mean << "," << r.ekf_trans_med << ","
              << r.damped_rot_mean << "," << r.damped_rot_med << "," << r.damped_trans_mean << "," << r.damped_trans_med << "\n";
        }
    }
    {
        std::ofstream j(out_dir / "trt_v2_eval_metrics.json");
        j << std::fixed << std::setprecision(4) << "{\n  \"num_test_frames\": " << frames.size() << ",\n  \"engines\": {";
        for (size_t i = 0; i < reports.size(); ++i) {
            const auto& r = reports[i];
            j << (i ? ",\n" : "\n") << "    \"" << r.name << "\": {\"built\": " << (r.built ? "true" : "false")
              << ", \"has_log_var\": " << (r.has_log_var ? "true" : "false")
              << ", \"build_sec\": " << r.build_sec << ", \"engine_bytes\": " << r.engine_bytes;
            if (r.built) j << ", " << r.json_body;
            j << "}";
        }
        j << "\n  }";
        if (cl_ran) {
            j << ",\n  \"closed_loop_fp16_cpp\": {\n" << cl_summary_os.str() << "\n  }";
        }
        j << "\n}\n";
    }
    return 0;
}
