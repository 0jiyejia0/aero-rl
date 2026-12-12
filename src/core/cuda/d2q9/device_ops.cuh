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

    if constexpr (kMode == CollisionMode::Les) {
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

} // namespace aero_rl::cuda
