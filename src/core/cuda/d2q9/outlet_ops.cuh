#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/d2q9/device_ops.cuh"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda {

inline constexpr Scalar kCs2 = 1.0f / 3.0f;
inline constexpr Scalar kCs = 0.5773502691896258f;     // 1 / sqrt(3)
inline constexpr Scalar kInv2Cs2 = 1.5f;               // 1 / (2 * c_s^2)
inline constexpr Scalar kInv2Cs = 0.8660254037844386f; // 1 / (2 * c_s)

__device__ inline Scalar compute_outlet_k_dev(
    Scalar outlet_sigma, Scalar u_inlet, int nx) {
    const Scalar ma = fabsf(u_inlet) / kCs;
    const Scalar one_m_ma2 = fmaxf(0.0f, 1.0f - ma * ma);
    const Scalar k_raw = outlet_sigma * one_m_ma2 * kCs / static_cast<Scalar>(nx);
    return fminf(k_raw, 1.0f);
}

__device__ inline Scalar feq_2d_dev(
    int dir, Scalar rho, Scalar ux, Scalar uy, Scalar base) {
    const Scalar cu = static_cast<Scalar>(kCx[dir]) * ux +
                      static_cast<Scalar>(kCy[dir]) * uy;
    return kW[dir] * rho * (base + 3.0f * cu + 4.5f * cu * cu);
}

// Shared single-instance / batched 2D east-outlet pre-collision reconstruction from post-collision
// f_curr = f*(t) at x = nx - 1. Reading only f_curr preserves bit-exact step(1)*N == step(N).
template <BoundaryCondition kBC, bool kMovingWall>
__device__ inline bool reconstruct_east_outlet_2d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    int nx,
    int ny,
    std::size_t n,
    int y,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4,
    Scalar& f5, Scalar& f6, Scalar& f7, Scalar& f8) {
    const int x = nx - 1;
    const std::size_t idx_b =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(x);
    const std::size_t idx_m = idx_b - 1;

    const Scalar b0 = f_curr[idx_b];
    const Scalar b1 = f_curr[1 * n + idx_b];
    const Scalar b2 = f_curr[2 * n + idx_b];
    const Scalar b3 = f_curr[3 * n + idx_b];
    const Scalar b4 = f_curr[4 * n + idx_b];
    const Scalar b5 = f_curr[5 * n + idx_b];
    const Scalar b6 = f_curr[6 * n + idx_b];
    const Scalar b7 = f_curr[7 * n + idx_b];
    const Scalar b8 = f_curr[8 * n + idx_b];

    const Scalar rho_b = b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8;
    if (!isfinite(rho_b) || rho_b <= 0.0f) {
        return false;
    }
    const Scalar inv_rb = 1.0f / rho_b;
    const Scalar ux_b = ((b1 + b5 + b8) - (b3 + b6 + b7)) * inv_rb;
    const Scalar uy_b = ((b2 + b5 + b6) - (b4 + b7 + b8)) * inv_rb;
    if (!isfinite(ux_b) || !isfinite(uy_b)) {
        return false;
    }

    const bool has_m = (mask[idx_m] == 0);
    const Scalar k_relax = compute_outlet_k_dev(outlet_sigma, u_inlet, nx);

    if (outlet == OutletModel::NSCBC) {
        Scalar rho_m = rho_b;
        Scalar ux_m = ux_b;
        Scalar uy_m = uy_b;
        Scalar m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;
        Scalar m5 = 0.0f, m6 = 0.0f, m7 = 0.0f, m8 = 0.0f;
        if (has_m) {
            m0 = f_curr[idx_m];
            m1 = f_curr[1 * n + idx_m];
            m2 = f_curr[2 * n + idx_m];
            m3 = f_curr[3 * n + idx_m];
            m4 = f_curr[4 * n + idx_m];
            m5 = f_curr[5 * n + idx_m];
            m6 = f_curr[6 * n + idx_m];
            m7 = f_curr[7 * n + idx_m];
            m8 = f_curr[8 * n + idx_m];
            rho_m = m0 + m1 + m2 + m3 + m4 + m5 + m6 + m7 + m8;
            if (!isfinite(rho_m) || rho_m <= 0.0f) {
                return false;
            }
            const Scalar inv_rm = 1.0f / rho_m;
            ux_m = ((m1 + m5 + m8) - (m3 + m6 + m7)) * inv_rm;
            uy_m = ((m2 + m5 + m6) - (m4 + m7 + m8)) * inv_rm;
            if (!isfinite(ux_m) || !isfinite(uy_m)) {
                return false;
            }
        }

        const Scalar drho_dx = rho_b - rho_m;
        const Scalar dux_dx = ux_b - ux_m;
        const Scalar duy_dx = uy_b - uy_m;
        const Scalar u_n = fmaxf(ux_b, 0.0f);

        const Scalar l5 = (u_n + kCs) * (kCs2 * drho_dx + rho_b * kCs * dux_dx);
        const Scalar l1 = k_relax * kCs2 * (rho_b - rho0);
        const Scalar l3 = u_n * duy_dx;

        const Scalar rho_tgt = rho_b - (l5 + l1) * kInv2Cs2;
        const Scalar ux_tgt = ux_b - (l5 - l1) * (kInv2Cs * inv_rb);
        const Scalar uy_tgt = uy_b - l3;
        if (!isfinite(rho_tgt) || rho_tgt <= 0.0f || !isfinite(ux_tgt) || !isfinite(uy_tgt)) {
            return false;
        }

        const Scalar base_t = 1.0f - 1.5f * (ux_tgt * ux_tgt + uy_tgt * uy_tgt);
        f0 = feq_2d_dev(0, rho_tgt, ux_tgt, uy_tgt, base_t);
        f1 = feq_2d_dev(1, rho_tgt, ux_tgt, uy_tgt, base_t);
        f2 = feq_2d_dev(2, rho_tgt, ux_tgt, uy_tgt, base_t);
        f3 = feq_2d_dev(3, rho_tgt, ux_tgt, uy_tgt, base_t);
        f4 = feq_2d_dev(4, rho_tgt, ux_tgt, uy_tgt, base_t);
        f5 = feq_2d_dev(5, rho_tgt, ux_tgt, uy_tgt, base_t);
        f6 = feq_2d_dev(6, rho_tgt, ux_tgt, uy_tgt, base_t);
        f7 = feq_2d_dev(7, rho_tgt, ux_tgt, uy_tgt, base_t);
        f8 = feq_2d_dev(8, rho_tgt, ux_tgt, uy_tgt, base_t);

        if (has_m) {
            const Scalar base_m = 1.0f - 1.5f * (ux_m * ux_m + uy_m * uy_m);
            f0 += m0 - feq_2d_dev(0, rho_m, ux_m, uy_m, base_m);
            f1 += m1 - feq_2d_dev(1, rho_m, ux_m, uy_m, base_m);
            f2 += m2 - feq_2d_dev(2, rho_m, ux_m, uy_m, base_m);
            f3 += m3 - feq_2d_dev(3, rho_m, ux_m, uy_m, base_m);
            f4 += m4 - feq_2d_dev(4, rho_m, ux_m, uy_m, base_m);
            f5 += m5 - feq_2d_dev(5, rho_m, ux_m, uy_m, base_m);
            f6 += m6 - feq_2d_dev(6, rho_m, ux_m, uy_m, base_m);
            f7 += m7 - feq_2d_dev(7, rho_m, ux_m, uy_m, base_m);
            f8 += m8 - feq_2d_dev(8, rho_m, ux_m, uy_m, base_m);
        }
        return true;
    }

    // Explicit convective outflow (Lou et al. 2013) on unknown incoming dirs 3, 6, 7.
    f0 = b0;
    f1 = pull_dir_2d<kBC, kMovingWall, 1>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx_b);
    f2 = pull_dir_2d<kBC, kMovingWall, 2>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx_b);
    f4 = pull_dir_2d<kBC, kMovingWall, 4>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx_b);
    f5 = pull_dir_2d<kBC, kMovingWall, 5>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx_b);
    f8 = pull_dir_2d<kBC, kMovingWall, 8>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx_b);

    Scalar u_c = fmaxf(u_inlet, ux_b);
    u_c = fminf(fmaxf(u_c, 1e-3f), 0.5f);
    const Scalar one_m_uc = 1.0f - u_c;
    const Scalar anchor = 3.0f * k_relax * (rho_b - rho0);

    const Scalar m3 = has_m ? f_curr[3 * n + idx_m] : b3;
    const Scalar m6 = has_m ? f_curr[6 * n + idx_m] : b6;
    const Scalar m7 = has_m ? f_curr[7 * n + idx_m] : b7;
    f3 = one_m_uc * b3 + u_c * m3 - anchor * kW[3];
    f6 = one_m_uc * b6 + u_c * m6 - anchor * kW[6];
    f7 = one_m_uc * b7 + u_c * m7 - anchor * kW[7];
    return true;
}

} // namespace aero_rl::cuda
