#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>

namespace aegis_bev {

constexpr double kPi64 = 3.14159265358979323846;

inline void reorthonormalize_so3_64(double T[16]) {
    double c0[3] = {T[0], T[4], T[8]};
    double c1[3] = {T[1], T[5], T[9]};

    auto dot3 = [](const double* a, const double* b) -> double {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    auto norm3 = [&](double* v) {
        const double inv = 1.0 / std::sqrt(std::max(dot3(v, v), 1e-24));
        v[0] *= inv;
        v[1] *= inv;
        v[2] *= inv;
    };

    norm3(c0);
    const double proj = dot3(c0, c1);
    c1[0] -= proj * c0[0];
    c1[1] -= proj * c0[1];
    c1[2] -= proj * c0[2];
    norm3(c1);

    const double c2[3] = {
        c0[1] * c1[2] - c0[2] * c1[1],
        c0[2] * c1[0] - c0[0] * c1[2],
        c0[0] * c1[1] - c0[1] * c1[0],
    };

    T[0] = c0[0]; T[4] = c0[1]; T[8] = c0[2];
    T[1] = c1[0]; T[5] = c1[1]; T[9] = c1[2];
    T[2] = c2[0]; T[6] = c2[1]; T[10] = c2[2];
    T[12] = 0.0;  T[13] = 0.0;  T[14] = 0.0;  T[15] = 1.0;
}

inline void matmul_4x4_64(const double A[16], const double B[16], double C[16]) {
    double tmp[16];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double acc = 0.0;
            for (int k = 0; k < 4; ++k) {
                acc += A[i * 4 + k] * B[k * 4 + j];
            }
            tmp[i * 4 + j] = acc;
        }
    }
    std::memcpy(C, tmp, sizeof(tmp));
}

inline void se3_exp_64(const double xi[6], double T_out[16]) {
    const double rx = xi[0], ry = xi[1], rz = xi[2];
    const double px = xi[3], py = xi[4], pz = xi[5];
    const double theta_sq = px * px + py * py + pz * pz;

    double A, B, C;
    if (theta_sq < 1e-8) {
        A = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0;
        B = 0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0;
        C = 1.0 / 6.0 - theta_sq / 120.0 + (theta_sq * theta_sq) / 5040.0;
    } else {
        const double theta = std::sqrt(theta_sq);
        A = std::sin(theta) / theta;
        B = (1.0 - std::cos(theta)) / theta_sq;
        C = (1.0 - A) / theta_sq;
    }

    const double K[9] = {0.0, -pz, py, pz, 0.0, -px, -py, px, 0.0};
    double K2[9]{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                K2[i * 3 + j] += K[i * 3 + k] * K[k * 3 + j];
            }
        }
    }

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double eye = (i == j) ? 1.0 : 0.0;
            T_out[i * 4 + j] = eye + A * K[i * 3 + j] + B * K2[i * 3 + j];
        }
    }
    for (int i = 0; i < 3; ++i) {
        double t_val = 0.0;
        for (int j = 0; j < 3; ++j) {
            const double eye = (i == j) ? 1.0 : 0.0;
            const double V_ij = eye + B * K[i * 3 + j] + C * K2[i * 3 + j];
            const double rho_j = (j == 0) ? rx : ((j == 1) ? ry : rz);
            t_val += V_ij * rho_j;
        }
        T_out[i * 4 + 3] = t_val;
    }
    reorthonormalize_so3_64(T_out);
}

inline void se3_residual_deg_cm_64(const double T_est[16], const double T_gt[16], double& rot_deg, double& trans_cm) {
    double Te[16], Tg[16];
    std::memcpy(Te, T_est, sizeof(Te));
    std::memcpy(Tg, T_gt, sizeof(Tg));
    reorthonormalize_so3_64(Te);
    reorthonormalize_so3_64(Tg);

    // tr(R_est * R_gt^T)
    double tr = 0.0;
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k) {
            tr += Te[r * 4 + k] * Tg[r * 4 + k];
        }
    }
    const double cos_t = std::max(-1.0, std::min(1.0, 0.5 * (tr - 1.0)));
    rot_deg = std::acos(cos_t) * 180.0 / kPi64;
    const double dx = Te[3] - Tg[3];
    const double dy = Te[7] - Tg[7];
    const double dz = Te[11] - Tg[11];
    trans_cm = 100.0 * std::sqrt(dx * dx + dy * dy + dz * dz);
}

inline bool solve_6x6(const double A_in[36], const double b_in[6], double x_out[6]) {
    double M[6][7]{};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) M[i][j] = A_in[i * 6 + j];
        M[i][6] = b_in[i];
    }

    for (int col = 0; col < 6; ++col) {
        int piv = col;
        double best = std::abs(M[col][col]);
        for (int row = col + 1; row < 6; ++row) {
            const double val = std::abs(M[row][col]);
            if (val > best) {
                best = val;
                piv = row;
            }
        }
        if (best < 1e-18) return false;
        if (piv != col) {
            for (int k = col; k < 7; ++k) std::swap(M[col][k], M[piv][k]);
        }
        const double inv_diag = 1.0 / M[col][col];
        for (int row = col + 1; row < 6; ++row) {
            const double factor = M[row][col] * inv_diag;
            for (int k = col; k < 7; ++k) M[row][k] -= factor * M[col][k];
        }
    }

    for (int row = 5; row >= 0; --row) {
        double sum = M[row][6];
        for (int k = row + 1; k < 6; ++k) sum -= M[row][k] * x_out[k];
        x_out[row] = sum / M[row][row];
    }
    return true;
}

struct EkfStepResult {
    double K_diag[6]{};
    double P_diag[6]{};
    double R_diag[6]{};
    double mahalanobis_sq = 0.0;
    bool shock = false;
    bool blackout_gated = false;
};

inline double compute_visual_grad_energy_f32(const float* rgb_chw, int32_t H, int32_t W) {
    if (!rgb_chw || H < 4 || W < 4) return 0.0;
    const size_t plane = static_cast<size_t>(H) * static_cast<size_t>(W);
    double acc = 0.0;
    size_t cnt = 0;
    for (int32_t c = 0; c < 3; ++c) {
        const float* img = rgb_chw + static_cast<size_t>(c) * plane;
        for (int32_t y = 0; y < H - 2; y += 2) {
            const float* row = img + static_cast<size_t>(y) * W;
            const float* row_d = img + static_cast<size_t>(y + 1) * W;
            for (int32_t x = 0; x < W - 2; x += 2) {
                const float v0 = row[x];
                acc += static_cast<double>(std::abs(row[x + 1] - v0) + std::abs(row_d[x] - v0));
                ++cnt;
            }
        }
    }
    return cnt ? (acc / static_cast<double>(cnt)) : 0.0;
}

// Pure float64 6-DoF Lie-group Extended Kalman Filter on SE(3).
// Exact 1:1 counterpart of `aegis_bev.ekf_se3.lie_ekf.SE3LieGroupEKF`.
class Se3LieGroupEkf {
public:
    explicit Se3LieGroupEkf(
        const double* T_init_4x4 = nullptr,
        double log_var_min = -10.0,
        double log_var_max = 2.0,
        double chi2_shock_threshold = 16.81
    )
        : log_var_min_(log_var_min),
          log_var_max_(log_var_max),
          chi2_shock_threshold_(chi2_shock_threshold) {
        const double rot_var0 = std::pow(3.0 * kPi64 / 180.0, 2);
        const double trans_var0 = 0.05 * 0.05;
        const double q_t = 0.002 * 0.002;
        const double q_r = std::pow(0.15 * kPi64 / 180.0, 2);

        std::fill(std::begin(P_shock_), std::end(P_shock_), 0.0);
        std::fill(std::begin(Q_), std::end(Q_), 0.0);
        for (int i = 0; i < 3; ++i) {
            P_shock_[i * 6 + i] = trans_var0;
            P_shock_[(i + 3) * 6 + (i + 3)] = rot_var0;
            Q_[i * 6 + i] = q_t;
            Q_[(i + 3) * 6 + (i + 3)] = q_r;
        }
        reset_from_T(T_init_4x4, false);
    }

    void reset_from_T(const double* T_init_4x4, bool shock_prior = false) {
        if (T_init_4x4 != nullptr) {
            std::memcpy(T_, T_init_4x4, sizeof(T_));
        } else {
            std::fill(std::begin(T_), std::end(T_), 0.0);
            T_[0] = T_[5] = T_[10] = T_[15] = 1.0;
        }
        reorthonormalize_so3_64(T_);

        std::fill(std::begin(P_), std::end(P_), 0.0);
        const double r0 = std::pow(0.5 * kPi64 / 180.0, 2);
        const double t0 = 0.01 * 0.01;
        for (int i = 0; i < 3; ++i) {
            P_[i * 6 + i] = t0;
            P_[(i + 3) * 6 + (i + 3)] = r0;
        }
        if (shock_prior) reset_covariance_on_shock();
    }

    void reset_from_T_f32(const float* T_init_4x4, bool shock_prior = false) {
        double T64[16]{};
        for (int i = 0; i < 16; ++i) T64[i] = static_cast<double>(T_init_4x4[i]);
        reset_from_T(T64, shock_prior);
    }

    void reset_covariance_on_shock() {
        for (int i = 0; i < 36; ++i) P_[i] = std::max(P_[i], P_shock_[i]);
    }

    EkfStepResult step(const double xi_meas[6], const double log_var_meas[6], double visual_grad_energy = -1.0) {
        EkfStepResult out{};
        for (int i = 0; i < 6; ++i) out.P_diag[i] = P_[i * 6 + i];

        double z[6], s[6];
        for (int i = 0; i < 6; ++i) {
            if (!std::isfinite(xi_meas[i]) || !std::isfinite(log_var_meas[i])) return out;
            z[i] = xi_meas[i];
            s[i] = std::max(log_var_min_, std::min(log_var_max_, log_var_meas[i]));
        }

        // Physical visual Fisher-information gate: freeze T (K=0) on dead camera; inflate R under smoke
        if (visual_grad_energy >= 0.0) {
            if (visual_grad_energy < 1e-4) {
                for (int r = 0; r < 6; ++r) {
                    P_[r * 6 + r] = std::max(1e-10, std::min(10.0, P_[r * 6 + r] + Q_[r * 6 + r]));
                    out.P_diag[r] = P_[r * 6 + r];
                    out.R_diag[r] = 1e6;
                }
                out.blackout_gated = true;
                return out;
            }
            if (visual_grad_energy < 0.015) {
                const double pen = 2.0 * std::log(0.015 / std::max(visual_grad_energy, 1e-4));
                for (int i = 0; i < 6; ++i) s[i] = std::min(6.0, s[i] + pen);
            }
        }

        double R[36]{};
        for (int i = 0; i < 6; ++i) {
            const double rv = std::exp(s[i]);
            R[i * 6 + i] = rv;
            out.R_diag[i] = rv;
        }

        double S_base[36]{};
        for (int i = 0; i < 36; ++i) S_base[i] = P_[i] + Q_[i] + R[i];
        double sol_raw[6]{};
        if (!solve_6x6(S_base, z, sol_raw)) return out;
        double d_sq_raw = 0.0;
        for (int i = 0; i < 6; ++i) d_sq_raw += z[i] * sol_raw[i];

        const bool confident = ((s[3] + s[4] + s[5]) / 3.0) < -5.5;
        double inflate = 1.0;
        if (confident && d_sq_raw > 6.0) {
            inflate = std::min(25.0, d_sq_raw / 3.0);
        }

        double P_pred[36]{}, S[36]{};
        for (int i = 0; i < 36; ++i) {
            P_pred[i] = P_[i] + inflate * Q_[i];
            S[i] = P_pred[i] + R[i];
        }

        double sol[6]{};
        if (!solve_6x6(S, z, sol)) return out;
        double d_sq = 0.0;
        for (int i = 0; i < 6; ++i) d_sq += z[i] * sol[i];

        const bool shock = (d_sq > chi2_shock_threshold_) && confident;
        if (shock) {
            for (int i = 0; i < 36; ++i) {
                P_pred[i] = std::max(P_pred[i], P_shock_[i]);
                S[i] = P_pred[i] + R[i];
            }
        }

        // Exact Kalman gain K = P_pred @ S^{-1} => solve S^T * col_i(K^T) = col_i(P_pred^T)
        double ST[36]{}, K[36]{};
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c) ST[r * 6 + c] = S[c * 6 + r];

        for (int r = 0; r < 6; ++r) {
            double rhs[6], krow[6]{};
            for (int c = 0; c < 6; ++c) rhs[c] = P_pred[r * 6 + c];
            if (!solve_6x6(ST, rhs, krow)) return out;
            for (int c = 0; c < 6; ++c) K[r * 6 + c] = krow[c];
        }

        double dx[6]{};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) dx[r] += K[r * 6 + c] * z[c];
        }

        double dT[16]{}, T_next[16]{};
        se3_exp_64(dx, dT);
        matmul_4x4_64(dT, T_, T_next);
        reorthonormalize_so3_64(T_next);
        std::memcpy(T_, T_next, sizeof(T_));

        // Joseph stabilized covariance update: P_new = (I-K)*P_pred*(I-K)^T + K*R*K^T
        double IK[36]{};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                IK[r * 6 + c] = ((r == c) ? 1.0 : 0.0) - K[r * 6 + c];
            }
        }

        double A_tmp[36]{}, B_tmp[36]{}, term1[36]{}, term2[36]{};
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                for (int k = 0; k < 6; ++k) {
                    A_tmp[i * 6 + j] += IK[i * 6 + k] * P_pred[k * 6 + j];
                    B_tmp[i * 6 + j] += K[i * 6 + k] * R[k * 6 + j];
                }
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                for (int k = 0; k < 6; ++k) {
                    term1[i * 6 + j] += A_tmp[i * 6 + k] * IK[j * 6 + k];
                    term2[i * 6 + j] += B_tmp[i * 6 + k] * K[j * 6 + k];
                }

        double P_new[36]{};
        for (int i = 0; i < 36; ++i) P_new[i] = term1[i] + term2[i];
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                P_[r * 6 + c] = 0.5 * (P_new[r * 6 + c] + P_new[c * 6 + r]);
            }
            P_[r * 6 + r] = std::max(1e-10, std::min(10.0, P_[r * 6 + r]));
            out.K_diag[r] = K[r * 6 + r];
            out.P_diag[r] = P_[r * 6 + r];
        }

        out.mahalanobis_sq = d_sq;
        out.shock = shock;
        return out;
    }

    void get_T_f64(double out[16]) const { std::memcpy(out, T_, sizeof(T_)); }
    void get_T_f32(float out[16]) const {
        for (int i = 0; i < 16; ++i) out[i] = static_cast<float>(T_[i]);
    }

private:
    double log_var_min_;
    double log_var_max_;
    double chi2_shock_threshold_;
    double T_[16]{};
    double P_[36]{};
    double P_shock_[36]{};
    double Q_[36]{};
};

}  // namespace aegis_bev
