# Aegis-BEV

**Observability-Gated 6-DoF $SE(3)$ Self-Calibrating 3D Camera–LiDAR–IMU BEV Perception & Bare-Metal TensorRT 10.9 Runtime**

[![Interactive Web Sandbox](https://img.shields.io/badge/Interactive_Demo-GitHub_Pages-0ea5e9)](https://pborkar2602-netizen.github.io/aegis-bev/)
[![Live Inference App](https://img.shields.io/badge/HuggingFace_Spaces-Covenant1%2Faegis--bev-fbbf24)](https://huggingface.co/spaces/Covenant1/aegis-bev)
[![TensorRT 10.9](https://img.shields.io/badge/TensorRT-10.9_IPluginV3-76b900)](csrc/trt_plugins/bev_scatter_plugin.cpp)
[![CUDA sm_75](https://img.shields.io/badge/CUDA-sm__75-34d399)](csrc/kernels/imu_deskew.cu)

---

## Core Architecture

Aegis-BEV fuses multi-robot 3D perception (**SubT-MRS** wheeled UGV + legged Spot) with online **6-DoF Lie-Group $SE(3)$ extrinsic self-calibration** in a single TensorRT 10.9 execution graph:

1. **Precision-Weighted Multimodal BEV Fusion** ([aegis_net.py](python/aegis_bev/models/aegis_net.py)): Truncated ResNet-18 FPN + PointPillars-Tiny predict per-cell feature means and bounded log-variances $s_m \in [-6, +6]$ ($\tau_m = \exp(-s_m)$), preventing corrupted camera projections from degrading LiDAR geometry.
2. **Custom TensorRT 10.9 `IPluginV3` Frustum Operator** ([bev_scatter_plugin.cpp](csrc/trt_plugins/bev_scatter_plugin.cpp), [bev_scatter.cu](csrc/kernels/bev_scatter.cu)): Accepts live `T_cam_from_lidar (B, 4, 4)` every frame without rebuilding the TensorRT engine.
3. **2-Scale Coarse-to-Fine $SE(3)$ Cost Volume** ([models_v2.py](python/aegis_bev/ekf_se3/models_v2.py)): Coarse `0.40 m/cell` ($R=4$) + fine near-field `0.20 m/cell` ($R=2$) correlation with differentiable soft-argmax displacement flow.
4. **Zero-Oracle `float64` Lie-Group EKF + Visual Fisher-Information Gate** ([lie_ekf.py](python/aegis_bev/ekf_se3/lie_ekf.py), [se3_lie_ekf.hpp](csrc/include/se3_lie_ekf.hpp)):
   - Verified to **`3.553e-15`** max absolute difference between C++17 and Python.
   - Autonomous Mahalanobis $\chi^2 > 16.81$ shock detection (zero oracle flags).
   - Strided visual gradient energy $g_{\text{vis}}$ (`compute_visual_grad_energy_f32`) locks $K = 0$ under total camera blackout (**`0.0000°` C++ drift**).

---

## Verified Quantitative Results

### 1. Real Hardware C++ TensorRT 10.9 Deployment (Tesla T4 `sm_75`, 1,800 held-out frames)

| Build (`trt_v2_v3`) | `imu_deskew` p50 | `trt_infer` p50 | `lie_ekf` p50 | **E2E Total p50** | E2E p99 | Occ IoU (`all`) | Trav Macro-F1 | Blackout Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP16 + Float64 Lie-EKF** | `0.4664 ms` | `6.4283 ms` | `0.6184 ms` | **`7.5228 ms` (`132.9 FPS`)** | `7.8535 ms` | **`0.5340`** (`Corridor01 0.6192`) | **`0.5009`** | **`0.0000° / 0.0000 cm`** |
| **INT8 PTQ + Float64 Lie-EKF** | `0.4710 ms` | `5.2939 ms` | `0.6248 ms` | **`6.3990 ms` (`156.3 FPS`)** | `6.6069 ms` | `0.4044` | `0.4992` | — |

*(Single-scale `v1` baseline hit `6.0821 ms` / `164.4 FPS` FP16 and `4.7178 ms` / `212.0 FPS` INT8. Real Perfetto trace included at [docs/assets/perfetto_trace_v2.json](docs/assets/perfetto_trace_v2.json).)*

### 2. 3-Seed Mean ± Std (600 Held-Out SubT-MRS Frames, Zero-Oracle)

| Regime | Occ IoU | Trav Macro-F1 (`Free F1`) | ECE | SE(3) Rot (°) | SE(3) Trans (cm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean` | `0.5306 ± 0.0035` | `0.4983 ± 0.0093` (`0.3312 ± 0.0249`) | `0.0330 ± 0.0027` | `0.0460 ± 0.0117` | `0.1143 ± 0.0352` |
| `smoke_lowlight` | `0.5304 ± 0.0036` | `0.5016 ± 0.0115` (`0.3418 ± 0.0318`) | `0.0324 ± 0.0029` | `0.0526 ± 0.0118` | `0.1202 ± 0.0312` |
| `sensor_dropout` | `0.4868 ± 0.0044` | `0.4742 ± 0.0089` (`0.3145 ± 0.0328`) | `0.0280 ± 0.0017` | `0.0811 ± 0.0172` | `0.1577 ± 0.0395` |
| `mount_knock` | `0.5308 ± 0.0034` | `0.4974 ± 0.0097` (`0.3293 ± 0.0263`) | `0.0334 ± 0.0026` | `1.8003 ± 0.1321` | `5.0322 ± 0.0910` |
| `full_chaos` | `0.5104 ± 0.0036` | `0.4868 ± 0.0084` (`0.3214 ± 0.0268`) | `0.0253 ± 0.0025` | `1.4108 ± 0.0524` | `3.8276 ± 0.0324` |

### 3. KITTI Odometry Benchmark (Held-Out Sequence `00`, `1,200` frames)

| Method | Protocol | Trans Mean (cm) | Rot Mean (°) |
| :--- | :--- | :---: | :---: |
| **RegNet** *(IV 2017)* | Published `±20° / ±1.5 m` | `6.67` | `0.257` |
| **CalibNet** *(IROS 2018)* | Published `±10° / ±0.20 m` | `4.34` | `0.487` |
| **LCCNet (5-iter)** *(CVPRW 2021)* | Published `±20° / ±1.5 m` (5-model cascade) | `0.297` | `0.017` |
| **Aegis-BEV v2 (ours, 5-iter EKF)** | `±5° / ±0.10 m` (single model) | **`3.6768`** | `0.6030` |
| **Aegis-BEV v2 (ours, 5-iter EKF)** | `±20° / ±1.50 m` (single model) | `45.6974` | `0.7201` |

### 4. Unimodal & Fusion Ablation (`clean`, 600 frames)

| Model | Clean Occ IoU | Chaos Occ IoU | Clean Trav F1 | Clean ECE | Clean SE(3) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cam_only` (Phase 3) | `0.1822` | `0.1741` | `0.3483` | `0.1108` | — |
| `lidar_only` (Phase 3) | `0.5294` | `0.5100` | `0.4610` | `0.0300` | — |
| `naive_concat` (Phase 1) | `0.5251` | `0.5053` | `0.4589` | `0.0327` | — |
| `precision_gated` (Phase 1) | `0.5293` | `0.5085` | `0.4649` | `0.0330` | — |
| `ekf_gated` (Phase 2 v6) | **`0.5346`** | **`0.5145`** | `0.4882` | `0.0360` | **`0.0571° / 0.1526 cm`** |

---

## Interactive Showcase & 10-Second Local Verification

- **Interactive Browser Sandbox**: Open [docs/index.html](docs/index.html) directly in any browser (or serve `docs/` via GitHub Pages) to inject extrinsic knocks, toggle total camera blackout, explore all 5 real closed-loop trajectories, watch [chaos_hud_demo.mp4](docs/assets/chaos_hud_demo.mp4), and inspect [perfetto_trace_v2.json](docs/assets/perfetto_trace_v2.json) in `ui.perfetto.dev`.
- **Live Model Inference App**: Run `python app.py` (or deploy to Hugging Face Spaces with [requirements_hf.txt](requirements_hf.txt)).

```powershell
# Verify Python + C++ Lie-Group EKF + Phase 4 tests locally (no GPU required)
pytest -q tests/test_phase2_ekf_se3.py -k "not end_to_end_smoke"
pytest -q tests/test_phase4_planner_and_kitti.py
```
