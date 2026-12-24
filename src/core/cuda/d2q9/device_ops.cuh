#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/d2q9/buffers.hpp"
#include "core/cuda/d2q9/kernels.cuh"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda {

inline constexpr unsigned int kBlockSize = 256;

static __device__ constexpr int kCx[kQ] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
static __device__ constexpr int kCy[kQ] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
static __device__ constexpr int kOpp[kQ] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
static __device__ constexpr int kFlipY[kQ] = {0, 1, 4, 3, 2, 8, 7, 6, 5};
static __device__ constexpr Scalar kW[kQ] = {
    4.0f / 9.0f,
    1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 9.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
};

__device__ inline void write_equilibrium(
    Scalar* __restrict__ f,
    Scalar* __restrict__ rho_arr,
    Scalar* __restrict__ ux_arr,
    Scalar* __restrict__ uy_arr,
    std::size_t n,
    std::size_t idx,
    Scalar rho_val,
    Scalar ux_val,
    Scalar uy_val) {
    const Scalar u_sq = ux_val * ux_val + uy_val * uy_val;
    const Scalar base = 1.0f - 1.5f * u_sq;
    #pragma unroll
    for (int i = 0; i < kQ; ++i) {
        const Scalar cu = static_cast<Scalar>(kCx[i]) * ux_val +
                          static_cast<Scalar>(kCy[i]) * uy_val;
        f[static_cast<std::size_t>(i) * n + idx] =
            kW[i] * rho_val * (base + 3.0f * cu + 4.5f * cu * cu);
    }
    rho_arr[idx] = rho_val;
    ux_arr[idx] = ux_val;
    uy_arr[idx] = uy_val;
}

// Race-free Pass 1 refill for a newly exposed fluid cell (old_mask != 0 && new_mask == 0):
// averages persistent fluid 8-neighbors (old_mask == 0 && new_mask == 0) which are read-only
// during Pass 1, extrapolates f_i = f_i^eq(rho_avg, u_avg) + avg(f_i^neq) in registers
// (0 local spill), and falls back to pure f^eq if any population is non-finite or < -0.5.
__device__ inline void refill_exposed_fluid_cell_2d(
    Scalar* __restrict__ f_curr,
    Scalar* __restrict__ rho_arr,
    Scalar* __restrict__ ux_arr,
    Scalar* __restrict__ uy_arr,
    const std::uint8_t* __restrict__ old_mask,
    const std::uint8_t* __restrict__ new_mask,
    int nx,
    int ny,
    std::size_t n,
    std::size_t idx,
    bool periodic,
    Scalar rho0) {
    constexpr Scalar kMinRho = 0.1f;
    constexpr Scalar kMaxSpeedSq = 0.35f * 0.35f;
    constexpr Scalar kSpeedCap = 0.3499f;
    constexpr Scalar kMinPop = -0.5f;

    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    Scalar sum_rho = 0.0f;
    Scalar sum_ux = 0.0f;
    Scalar sum_uy = 0.0f;
    Scalar fn0 = 0.0f, fn1 = 0.0f, fn2 = 0.0f, fn3 = 0.0f, fn4 = 0.0f;
    Scalar fn5 = 0.0f, fn6 = 0.0f, fn7 = 0.0f, fn8 = 0.0f;
    int count = 0;

    auto eq2 = [](int q, Scalar r, Scalar vx, Scalar vy, Scalar base) -> Scalar {
        const Scalar cu = static_cast<Scalar>(kCx[q]) * vx + static_cast<Scalar>(kCy[q]) * vy;
        return kW[q] * r * (base + 3.0f * cu + 4.5f * cu * cu);
    };

    #pragma unroll
    for (int i = 1; i < kQ; ++i) {
        int nbx = x + kCx[i];
        int nby = y + kCy[i];
        if (periodic) {
            if (nbx < 0) nbx = nx - 1;
            else if (nbx >= nx) nbx = 0;
            if (nby < 0) nby = ny - 1;
            else if (nby >= ny) nby = 0;
        } else if (nbx < 0 || nbx >= nx || nby < 0 || nby >= ny) {
            continue;
        }
        const std::size_t nb =
            static_cast<std::size_t>(nby) * static_cast<std::size_t>(nx) +
            static_cast<std::size_t>(nbx);
        if (old_mask[nb] != 0 || new_mask[nb] != 0) {
            continue;
        }
        const Scalar r = rho_arr[nb];
        const Scalar vx = ux_arr[nb];
        const Scalar vy = uy_arr[nb];
        if (!isfinite(r) || !isfinite(vx) || !isfinite(vy) || r <= kMinRho) {
            continue;
        }
        const Scalar p0 = f_curr[nb];
        const Scalar p1 = f_curr[1 * n + nb];
        const Scalar p2 = f_curr[2 * n + nb];
        const Scalar p3 = f_curr[3 * n + nb];
        const Scalar p4 = f_curr[4 * n + nb];
        const Scalar p5 = f_curr[5 * n + nb];
        const Scalar p6 = f_curr[6 * n + nb];
        const Scalar p7 = f_curr[7 * n + nb];
        const Scalar p8 = f_curr[8 * n + nb];
        if (!isfinite(p0) || !isfinite(p1) || !isfinite(p2) || !isfinite(p3) ||
            !isfinite(p4) || !isfinite(p5) || !isfinite(p6) || !isfinite(p7) || !isfinite(p8)) {
            continue;
        }
        const Scalar base_nb = 1.0f - 1.5f * (vx * vx + vy * vy);
        fn0 += p0 - eq2(0, r, vx, vy, base_nb);
        fn1 += p1 - eq2(1, r, vx, vy, base_nb);
        fn2 += p2 - eq2(2, r, vx, vy, base_nb);
        fn3 += p3 - eq2(3, r, vx, vy, base_nb);
        fn4 += p4 - eq2(4, r, vx, vy, base_nb);
        fn5 += p5 - eq2(5, r, vx, vy, base_nb);
        fn6 += p6 - eq2(6, r, vx, vy, base_nb);
        fn7 += p7 - eq2(7, r, vx, vy, base_nb);
        fn8 += p8 - eq2(8, r, vx, vy, base_nb);
        sum_rho += r;
        sum_ux += vx;
        sum_uy += vy;
        ++count;
    }
    if (count > 0) {
        const Scalar inv_cnt = 1.0f / static_cast<Scalar>(count);
        const Scalar rho_avg = sum_rho * inv_cnt;
        Scalar ux_avg = sum_ux * inv_cnt;
        Scalar uy_avg = sum_uy * inv_cnt;
        const Scalar u_sq = ux_avg * ux_avg + uy_avg * uy_avg;
        if (u_sq >= kMaxSpeedSq) {
            const Scalar scale = kSpeedCap / sqrtf(u_sq);
            ux_avg *= scale;
            uy_avg *= scale;
        }
        const Scalar base_avg = 1.0f - 1.5f * (ux_avg * ux_avg + uy_avg * uy_avg);
        fn0 = eq2(0, rho_avg, ux_avg, uy_avg, base_avg) + fn0 * inv_cnt;
        fn1 = eq2(1, rho_avg, ux_avg, uy_avg, base_avg) + fn1 * inv_cnt;
        fn2 = eq2(2, rho_avg, ux_avg, uy_avg, base_avg) + fn2 * inv_cnt;
        fn3 = eq2(3, rho_avg, ux_avg, uy_avg, base_avg) + fn3 * inv_cnt;
        fn4 = eq2(4, rho_avg, ux_avg, uy_avg, base_avg) + fn4 * inv_cnt;
        fn5 = eq2(5, rho_avg, ux_avg, uy_avg, base_avg) + fn5 * inv_cnt;
        fn6 = eq2(6, rho_avg, ux_avg, uy_avg, base_avg) + fn6 * inv_cnt;
        fn7 = eq2(7, rho_avg, ux_avg, uy_avg, base_avg) + fn7 * inv_cnt;
        fn8 = eq2(8, rho_avg, ux_avg, uy_avg, base_avg) + fn8 * inv_cnt;
        auto ok = [](Scalar v) -> bool { return isfinite(v) && v >= kMinPop; };
        if (ok(fn0) && ok(fn1) && ok(fn2) && ok(fn3) && ok(fn4) &&
            ok(fn5) && ok(fn6) && ok(fn7) && ok(fn8)) {
            f_curr[idx] = fn0;
            f_curr[1 * n + idx] = fn1;
            f_curr[2 * n + idx] = fn2;
            f_curr[3 * n + idx] = fn3;
            f_curr[4 * n + idx] = fn4;
            f_curr[5 * n + idx] = fn5;
            f_curr[6 * n + idx] = fn6;
            f_curr[7 * n + idx] = fn7;
            f_curr[8 * n + idx] = fn8;
            rho_arr[idx] = rho_avg;
            ux_arr[idx] = ux_avg;
            uy_arr[idx] = uy_avg;
        } else {
            write_equilibrium(f_curr, rho_arr, ux_arr, uy_arr, n, idx, rho_avg, ux_avg, uy_avg);
        }
    } else {
        write_equilibrium(f_curr, rho_arr, ux_arr, uy_arr, n, idx, rho0, 0.0f, 0.0f);
    }
}

__device__ inline void apply_pair_deltas(
    Scalar& fi, Scalar& fo, Scalar d_plus, Scalar d_minus) {
    fi = fi - d_plus - d_minus;
    fo = fo - d_plus + d_minus;
}

template <int kDir>
__device__ inline void relax_pair_2d(
    Scalar& fi,
    Scalar& fo,
    Scalar rho,
    Scalar ux,
    Scalar uy,
    Scalar u_sq_term,
    Scalar wp,
    Scalar wm) {
    constexpr int cx = kCx[kDir];
    constexpr int cy = kCy[kDir];
    Scalar cu = 0.0f;
    if constexpr (cx == 1) {
        cu += ux;
    } else if constexpr (cx == -1) {
        cu -= ux;
    }
    if constexpr (cy == 1) {
        cu += uy;
    } else if constexpr (cy == -1) {
        cu -= uy;
    }

    const Scalar w_rho = kW[kDir] * rho;
    const Scalar d_plus = wp * (0.5f * (fi + fo) - w_rho * (u_sq_term + 4.5f * cu * cu));
    const Scalar d_minus = wm * (0.5f * (fi - fo) - w_rho * (3.0f * cu));
    apply_pair_deltas(fi, fo, d_plus, d_minus);
}

// Shared register-level TRT/BGK collision (+ sponge / Smagorinsky LES) used identically by
// both the Prologue collide kernel and the fused Pull-BC-Macro-Collide hot-loop kernel.
template <CollisionMode kMode>
__device__ inline void collide_scalars_2d(
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4,
    Scalar& f5, Scalar& f6, Scalar& f7, Scalar& f8,
    Scalar rho, Scalar ux, Scalar uy, int x, const CollideParams& p) {
    const Scalar u_sq_term = 1.0f - 1.5f * (ux * ux + uy * uy);

    if constexpr (kMode == CollisionMode::RR) {
        // Local 3rd-order Recursive Regularized (RR) collision on D2Q9 (compatible with LES/sponge).
        const Scalar w1_rho = kW[1] * rho;
        const Scalar w5_rho = kW[5] * rho;
        const Scalar cu5 = ux + uy;
        const Scalar cu6 = -ux + uy;

        const Scalar fp0 = 0.5f * (f1 + f3) - w1_rho * (u_sq_term + 4.5f * ux * ux);
        const Scalar fp1 = 0.5f * (f2 + f4) - w1_rho * (u_sq_term + 4.5f * uy * uy);
        const Scalar fp2 = 0.5f * (f5 + f7) - w5_rho * (u_sq_term + 4.5f * cu5 * cu5);
        const Scalar fp3 = 0.5f * (f6 + f8) - w5_rho * (u_sq_term + 4.5f * cu6 * cu6);

        const Scalar pi_xx = 2.0f * (fp0 + fp2 + fp3);
        const Scalar pi_yy = 2.0f * (fp1 + fp2 + fp3);
        const Scalar pi_xy = 2.0f * (fp2 - fp3);

        Scalar delta_tau = 0.0f;
        if (p.smag_coeff > 0.0f) {
            const Scalar q_neq = sqrtf(pi_xx * pi_xx + pi_yy * pi_yy + 2.0f * pi_xy * pi_xy);
            const Scalar inv_rho = (rho > 0.0f) ? (1.0f / rho) : 0.0f;
            const Scalar smag_term = p.smag_coeff * q_neq * inv_rho;
            const Scalar root = sqrtf(p.tau0 * p.tau0 + smag_term);
            delta_tau = smag_term / (2.0f * (p.tau0 + root));
        }
        if (p.sponge_strength > 0.0f && x >= p.sponge_x0) {
            const Scalar s = static_cast<Scalar>(x - p.sponge_x0) * p.sponge_inv_w;
            delta_tau += p.sponge_strength * s * s;
        }
        const Scalar omega_eff = (delta_tau > 0.0f) ? (1.0f / (p.tau0 + delta_tau)) : p.wp;
        const Scalar one_m_w = 1.0f - omega_eff;

        const Scalar a_xx = rho * ux * ux + one_m_w * pi_xx;
        const Scalar a_yy = rho * uy * uy + one_m_w * pi_yy;
        const Scalar a_xy = rho * ux * uy + one_m_w * pi_xy;
        const Scalar b_xxy = rho * ux * ux * uy + one_m_w * (2.0f * ux * pi_xy + uy * pi_xx);
        const Scalar b_xyy = rho * ux * uy * uy + one_m_w * (2.0f * uy * pi_xy + ux * pi_yy);

        const Scalar a_sum = a_xx + a_yy;
        const Scalar base = rho - 1.5f * a_sum;
        f0 = kW[0] * base;

        const Scalar e1 = kW[1] * (base + 4.5f * a_xx);
        const Scalar o1 = (3.0f * kW[1]) * rho * ux - 0.5f * b_xyy;
        f1 = e1 + o1;
        f3 = e1 - o1;

        const Scalar e2 = kW[2] * (base + 4.5f * a_yy);
        const Scalar o2 = (3.0f * kW[2]) * rho * uy - 0.5f * b_xxy;
        f2 = e2 + o2;
        f4 = e2 - o2;

        const Scalar e5 = kW[5] * (base + 4.5f * a_sum + 9.0f * a_xy);
        const Scalar o5 = (3.0f * kW[5]) * rho * cu5 + 0.25f * (b_xyy + b_xxy);
        f5 = e5 + o5;
        f7 = e5 - o5;

        const Scalar e6 = kW[6] * (base + 4.5f * a_sum - 9.0f * a_xy);
        const Scalar o6 = (3.0f * kW[6]) * rho * cu6 + 0.25f * (-b_xyy + b_xxy);
        f6 = e6 + o6;
        f8 = e6 - o6;
    } else if constexpr (kMode == CollisionMode::Les) {
        const Scalar w1_rho = kW[1] * rho;
        const Scalar w5_rho = kW[5] * rho;

        const Scalar cu1 = ux;
        const Scalar cu2 = uy;
        const Scalar cu5 = ux + uy;
        const Scalar cu6 = -ux + uy;

        const Scalar fp0 = 0.5f * (f1 + f3) - w1_rho * (u_sq_term + 4.5f * cu1 * cu1);
        const Scalar fm0 = 0.5f * (f1 - f3) - w1_rho * (3.0f * cu1);
        const Scalar fp1 = 0.5f * (f2 + f4) - w1_rho * (u_sq_term + 4.5f * cu2 * cu2);
        const Scalar fm1 = 0.5f * (f2 - f4) - w1_rho * (3.0f * cu2);
        const Scalar fp2 = 0.5f * (f5 + f7) - w5_rho * (u_sq_term + 4.5f * cu5 * cu5);
        const Scalar fm2 = 0.5f * (f5 - f7) - w5_rho * (3.0f * cu5);
        const Scalar fp3 = 0.5f * (f6 + f8) - w5_rho * (u_sq_term + 4.5f * cu6 * cu6);
        const Scalar fm3 = 0.5f * (f6 - f8) - w5_rho * (3.0f * cu6);

        // Pi_ab^neq = 2 * sum_pairs c_ia * c_ib * (f_i+ - feq_i+); off-diagonal Pi_xy has factor 2.
        const Scalar pi_xx = 2.0f * (fp0 + fp2 + fp3);
        const Scalar pi_yy = 2.0f * (fp1 + fp2 + fp3);
        const Scalar pi_xy = 2.0f * (fp2 - fp3);
        const Scalar q_neq = sqrtf(pi_xx * pi_xx + pi_yy * pi_yy + 2.0f * pi_xy * pi_xy);

        const Scalar inv_rho = (rho > 0.0f) ? (1.0f / rho) : 0.0f;
        const Scalar smag_term = p.smag_coeff * q_neq * inv_rho;
        const Scalar root = sqrtf(p.tau0 * p.tau0 + smag_term);
        Scalar delta_tau = smag_term / (2.0f * (p.tau0 + root));
        if (p.sponge_strength > 0.0f && x >= p.sponge_x0) {
            const Scalar s = static_cast<Scalar>(x - p.sponge_x0) * p.sponge_inv_w;
            delta_tau += p.sponge_strength * s * s;
        }
        const Scalar wp_eff = 1.0f / (p.tau0 + delta_tau);
        const Scalar wm_eff = p.is_trt
            ? (1.0f / (p.trt_magic / (p.three_nu + delta_tau) + 0.5f))
            : wp_eff;

        f0 = f0 - wp_eff * (f0 - kW[0] * rho * u_sq_term);
        apply_pair_deltas(f1, f3, wp_eff * fp0, wm_eff * fm0);
        apply_pair_deltas(f2, f4, wp_eff * fp1, wm_eff * fm1);
        apply_pair_deltas(f5, f7, wp_eff * fp2, wm_eff * fm2);
        apply_pair_deltas(f6, f8, wp_eff * fp3, wm_eff * fm3);
    } else {
        Scalar wp = p.wp;
        Scalar wm = p.wm;
        if constexpr (kMode == CollisionMode::Sponge) {
            if (x >= p.sponge_x0) {
                const Scalar s = static_cast<Scalar>(x - p.sponge_x0) * p.sponge_inv_w;
                const Scalar delta_tau = p.sponge_strength * s * s;
                wp = 1.0f / (p.tau0 + delta_tau);
                wm = p.is_trt
                    ? (1.0f / (p.trt_magic / (p.three_nu + delta_tau) + 0.5f))
                    : wp;
            }
        }
        f0 = f0 - wp * (f0 - kW[0] * rho * u_sq_term);
        relax_pair_2d<1>(f1, f3, rho, ux, uy, u_sq_term, wp, wm);
        relax_pair_2d<2>(f2, f4, rho, ux, uy, u_sq_term, wp, wm);
        relax_pair_2d<5>(f5, f7, rho, ux, uy, u_sq_term, wp, wm);
        relax_pair_2d<6>(f6, f8, rho, ux, uy, u_sq_term, wp, wm);
    }
}

// Compile-time specialized 2D pull for direction kDir: folds lattice offsets/weights/reflections
// and eliminates integer modulo and irrelevant outer-boundary branches from the hot loop.
template <BoundaryCondition kBC, bool kMovingWall, int kDir>
__device__ inline Scalar pull_dir_2d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    Scalar rho0,
    Scalar u_inlet,
    int nx,
    int ny,
    std::size_t n,
    int x,
    int y,
    std::size_t dst) {
    constexpr int cx = kCx[kDir];
    constexpr int cy = kCy[kDir];
    constexpr int opp = kOpp[kDir];

    int sx = x - cx;
    int sy = y - cy;

    if constexpr (kBC == BoundaryCondition::Periodic) {
        if constexpr (cx == 1) {
            if (sx < 0) sx = nx - 1;
        } else if constexpr (cx == -1) {
            if (sx >= nx) sx = 0;
        }
        if constexpr (cy == 1) {
            if (sy < 0) sy = ny - 1;
        } else if constexpr (cy == -1) {
            if (sy >= ny) sy = 0;
        }
    } else if constexpr (kBC == BoundaryCondition::ClosedBox) {
        const bool oob_x = (cx == 1 && sx < 0) || (cx == -1 && sx >= nx);
        const bool oob_y = (cy == 1 && sy < 0) || (cy == -1 && sy >= ny);
        if (oob_x || oob_y) {
            return f_curr[static_cast<std::size_t>(opp) * n + dst];
        }
    } else {
        // Channel modes: caller skips out-of-bounds x pulls and reconstructs them via Zou-He.
        if constexpr (cy != 0) {
            const bool oob_y = (cy == 1) ? (sy < 0) : (sy >= ny);
            if (oob_y) {
                if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                    return f_curr[static_cast<std::size_t>(opp) * n + dst];
                } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround && cy == 1) {
                    // Moving road at y = 0 with u_ground = (u_inlet, 0): Ladd bounce-back.
                    Scalar f_val = f_curr[static_cast<std::size_t>(opp) * n + dst];
                    if constexpr (cx != 0) {
                        f_val += (6.0f * kW[kDir]) * rho0 * (static_cast<Scalar>(cx) * u_inlet);
                    }
                    return f_val;
                } else {
                    const std::size_t slip_src =
                        static_cast<std::size_t>(y) * static_cast<std::size_t>(nx) +
                        static_cast<std::size_t>(sx);
                    return (mask[slip_src] != 0)
                               ? f_curr[static_cast<std::size_t>(opp) * n + dst]
                               : f_curr[static_cast<std::size_t>(kFlipY[kDir]) * n + slip_src];
                }
            }
        }
    }

    const std::size_t src =
        static_cast<std::size_t>(sy) * static_cast<std::size_t>(nx) +
        static_cast<std::size_t>(sx);
    if (mask[src] != 0) {
        Scalar f_val = f_curr[static_cast<std::size_t>(opp) * n + dst];
        if constexpr (kMovingWall) {
            // Ladd (1994) moving-wall correction using fixed rho0 (exact ZNMF for symmetric jets).
            Scalar cu_w = 0.0f;
            if constexpr (cx != 0) {
                cu_w += static_cast<Scalar>(cx) * wall_ux[src];
            }
            if constexpr (cy != 0) {
                cu_w += static_cast<Scalar>(cy) * wall_uy[src];
            }
            f_val += (6.0f * kW[kDir]) * rho0 * cu_w;
        }
        return f_val;
    }
    return f_curr[static_cast<std::size_t>(kDir) * n + src];
}

// Inline Zou-He velocity inlet (x = 0: ux = u_inlet, uy = 0) in registers.
__device__ inline void apply_west_inlet_2d(
    Scalar f0, Scalar& f1, Scalar f2, Scalar f3, Scalar f4,
    Scalar& f5, Scalar f6, Scalar f7, Scalar& f8, Scalar u_inlet) {
    const Scalar rho_w = (f0 + f2 + f4 + 2.0f * (f3 + f6 + f7)) / (1.0f - u_inlet);
    const Scalar rho_u = rho_w * u_inlet;
    const Scalar half_diff = 0.5f * (f2 - f4);
    f1 = f3 + (2.0f / 3.0f) * rho_u;
    f5 = f7 - half_diff + (1.0f / 6.0f) * rho_u;
    f8 = f6 + half_diff + (1.0f / 6.0f) * rho_u;
}

// Inline Zou-He constant-pressure outlet (x = nx - 1: rho = rho0, uy = 0) in registers.
__device__ inline void apply_east_outlet_2d(
    Scalar f0, Scalar f1, Scalar f2, Scalar& f3, Scalar f4,
    Scalar f5, Scalar& f6, Scalar& f7, Scalar f8, Scalar rho0) {
    const Scalar ux_out = -1.0f + (f0 + f2 + f4 + 2.0f * (f1 + f5 + f8)) / rho0;
    const Scalar rho_u = rho0 * ux_out;
    const Scalar half_diff = 0.5f * (f2 - f4);
    f3 = f1 - (2.0f / 3.0f) * rho_u;
    f7 = f5 + half_diff - (1.0f / 6.0f) * rho_u;
    f6 = f8 - half_diff - (1.0f / 6.0f) * rho_u;
}

template <BoundaryCondition kBC, bool kMovingWall>
__device__ inline void pull_and_bc_2d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    Scalar rho0,
    Scalar u_inlet,
    int nx,
    int ny,
    std::size_t n,
    int x,
    int y,
    std::size_t idx,
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4,
    Scalar& f5, Scalar& f6, Scalar& f7, Scalar& f8) {
    f0 = f_curr[idx];
    f2 = pull_dir_2d<kBC, kMovingWall, 2>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
    f4 = pull_dir_2d<kBC, kMovingWall, 4>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);

    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip ||
         kBC == BoundaryCondition::ChannelNoSlip ||
         kBC == BoundaryCondition::ChannelMovingGround);
    if constexpr (kIsChannel) {
        if (x > 0) {
            f1 = pull_dir_2d<kBC, kMovingWall, 1>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
            f5 = pull_dir_2d<kBC, kMovingWall, 5>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
            f8 = pull_dir_2d<kBC, kMovingWall, 8>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
        }
        if (x < nx - 1) {
            f3 = pull_dir_2d<kBC, kMovingWall, 3>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
            f6 = pull_dir_2d<kBC, kMovingWall, 6>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
            f7 = pull_dir_2d<kBC, kMovingWall, 7>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
        }
        if (x == 0) {
            apply_west_inlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, u_inlet);
        } else if (x == nx - 1) {
            apply_east_outlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho0);
        }
    } else {
        f1 = pull_dir_2d<kBC, kMovingWall, 1>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
        f3 = pull_dir_2d<kBC, kMovingWall, 3>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
        f5 = pull_dir_2d<kBC, kMovingWall, 5>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
        f6 = pull_dir_2d<kBC, kMovingWall, 6>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
        f7 = pull_dir_2d<kBC, kMovingWall, 7>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
        f8 = pull_dir_2d<kBC, kMovingWall, 8>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
    }
}

// Half-way bounce-back momentum transfer from fluid to solid (+ optional Ladd moving-wall term):
//   From pre-collision  f(t+1): dF = c_k * (2 * f_opp(xf, t+1) + 6 * w_k * rho0 * (c_k . u_w(xs)))
//   From post-collision f*(t):  dF = c_k * (2 * f_k*(xf, t)    - 6 * w_k * rho0 * (c_k . u_w(xs)))
template <bool kMovingWall, bool kFromPostCollision>
__device__ inline void cell_obstacle_force(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    std::size_t nx,
    std::size_t ny,
    std::size_t idx,
    bool periodic,
    Scalar rho0,
    double& fx_out,
    double& fy_out) {
    const std::size_t n = nx * ny;
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(ny);
    const auto x = static_cast<std::ptrdiff_t>(idx % nx);
    const auto y = static_cast<std::ptrdiff_t>(idx / nx);
    const double rho0_d = static_cast<double>(rho0);

    for (int i = 1; i < kQ; ++i) {
        std::ptrdiff_t nb_x = x + kCx[i];
        std::ptrdiff_t nb_y = y + kCy[i];
        if (periodic) {
            nb_x = (nb_x + nx_s) % nx_s;
            nb_y = (nb_y + ny_s) % ny_s;
        } else if (nb_x < 0 || nb_x >= nx_s || nb_y < 0 || nb_y >= ny_s) {
            continue;
        }
        const auto nb_cell = static_cast<std::size_t>(nb_y * nx_s + nb_x);
        if (mask[nb_cell] != 0) {
            const int pop_dir = kFromPostCollision ? i : kOpp[i];
            const double f_val =
                static_cast<double>(f_curr[static_cast<std::size_t>(pop_dir) * n + idx]);
            double transfer = 2.0 * f_val;
            if constexpr (kMovingWall) {
                const double cu_w =
                    static_cast<double>(kCx[i]) * static_cast<double>(wall_ux[nb_cell]) +
                    static_cast<double>(kCy[i]) * static_cast<double>(wall_uy[nb_cell]);
                const double ladd_term = 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
                if constexpr (kFromPostCollision) {
                    transfer -= ladd_term;
                } else {
                    transfer += ladd_term;
                }
            }
            fx_out += static_cast<double>(kCx[i]) * transfer;
            fy_out += static_cast<double>(kCy[i]) * transfer;
        }
    }
}

} // namespace aero_rl::cuda
