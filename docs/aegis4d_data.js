window.AEGIS4D_DATA = {
  "benchmark": {
    "device": "cuda",
    "training_samples_used": 0,
    "domains": {
      "subt_corridor01": {
        "gaussians": 20000,
        "knock_5deg_10cm": {
          "standard_3dgs": {
            "rot_mean_deg": 5.082672357559204,
            "psnr_mean_db": 16.57929825782776
          },
          "pose_opt_3dgs": {
            "rot_mean_deg": 4.604660558700561,
            "psnr_mean_db": 16.406121611595154
          },
          "aegis_4d": {
            "rot_mean_deg": 5.108741617202758,
            "rot_median_deg": 4.476163387298584,
            "psnr_mean_db": 16.38200879096985,
            "ssim_mean": 0.5563163340091706,
            "stage1_gate_accept_rate": 0.2
          }
        },
        "knock_12deg_35cm": {
          "standard_3dgs": {
            "rot_mean_deg": 12.198467254638672,
            "psnr_mean_db": 15.902028560638428
          },
          "pose_opt_3dgs": {
            "rot_mean_deg": 11.628077936172485,
            "psnr_mean_db": 16.606884837150574
          },
          "aegis_4d": {
            "rot_mean_deg": 12.921028470993042,
            "rot_median_deg": 11.545271873474121,
            "psnr_mean_db": 16.71514630317688,
            "ssim_mean": 0.5955270230770111,
            "stage1_gate_accept_rate": 0.2
          }
        },
        "sequential_knock_and_blackout_episode": {
          "aegis4d_blackout_drift_mean_deg": 0.0,
          "post_blackout_map_psnr_standard_3dgs_db": 14.142054319381714,
          "post_blackout_map_psnr_aegis4d_db": 14.965815544128418
        }
      },
      "subt_floor01": {
        "gaussians": 20000,
        "knock_5deg_10cm": {
          "standard_3dgs": {
            "rot_mean_deg": 5.082707858085632,
            "psnr_mean_db": 14.466870069503784
          },
          "pose_opt_3dgs": {
            "rot_mean_deg": 3.7530149102210997,
            "psnr_mean_db": 14.829385995864868
          },
          "aegis_4d": {
            "rot_mean_deg": 3.727734625339508,
            "rot_median_deg": 4.044395446777344,
            "psnr_mean_db": 14.812048554420471,
            "ssim_mean": 0.5768866658210754,
            "stage1_gate_accept_rate": 0.1
          }
        },
        "knock_12deg_35cm": {
          "standard_3dgs": {
            "rot_mean_deg": 12.198471546173096,
            "psnr_mean_db": 12.078601121902466
          },
          "pose_opt_3dgs": {
            "rot_mean_deg": 11.236464643478394,
            "psnr_mean_db": 12.912073016166687
          },
          "aegis_4d": {
            "rot_mean_deg": 12.784423685073852,
            "rot_median_deg": 11.9202561378479,
            "psnr_mean_db": 12.886181592941284,
            "ssim_mean": 0.5647574871778488,
            "stage1_gate_accept_rate": 0.2
          }
        },
        "sequential_knock_and_blackout_episode": {
          "aegis4d_blackout_drift_mean_deg": 0.0,
          "post_blackout_map_psnr_standard_3dgs_db": 14.381150007247925,
          "post_blackout_map_psnr_aegis4d_db": 16.024850606918335
        }
      },
      "kitti_seq00": {
        "gaussians": 20000,
        "knock_5deg_10cm": {
          "standard_3dgs": {
            "rot_mean_deg": 5.082685089111328,
            "psnr_mean_db": 12.503053545951843
          },
          "pose_opt_3dgs": {
            "rot_mean_deg": 3.3766345620155334,
            "psnr_mean_db": 13.890977382659912
          },
          "aegis_4d": {
            "rot_mean_deg": 1.191031637787819,
            "rot_median_deg": 0.899868905544281,
            "psnr_mean_db": 14.889764904975891,
            "ssim_mean": 0.5888925731182099,
            "stage1_gate_accept_rate": 0.8
          }
        },
        "knock_12deg_35cm": {
          "standard_3dgs": {
            "rot_mean_deg": 12.198459339141845,
            "psnr_mean_db": 10.825165271759033
          },
          "pose_opt_3dgs": {
            "rot_mean_deg": 11.286346197128296,
            "psnr_mean_db": 11.441562473773956
          },
          "aegis_4d": {
            "rot_mean_deg": 2.333947461843491,
            "rot_median_deg": 1.4114370942115784,
            "psnr_mean_db": 14.266757011413574,
            "ssim_mean": 0.5697307199239731,
            "stage1_gate_accept_rate": 1.0
          }
        },
        "sequential_knock_and_blackout_episode": {
          "aegis4d_blackout_drift_mean_deg": 0.0,
          "post_blackout_map_psnr_standard_3dgs_db": 10.863690376281738,
          "post_blackout_map_psnr_aegis4d_db": 12.8633451461792
        }
      }
    }
  },
  "trt_cuda": {
    "gaussians_rendered": 35000,
    "render_resolution": "512x256",
    "trt_depth_anything_fp16_p50_ms": 3.5308,
    "cuda_stage1_ncc_p50_ms": 0.0306,
    "cuda_single_3dgs_render_p50_ms": 0.8893,
    "cuda_stage2_8step_p50_ms": 16.6626,
    "e2e_aegis4d_p50_ms": 20.1643,
    "e2e_aegis4d_p99_ms": 20.6866,
    "e2e_fps_p50": 49.5925,
    "tracking_mode_1pass_fps": 224.686,
    "psnr_before_db": 10.6703,
    "psnr_after_db": 14.834
  }
};
