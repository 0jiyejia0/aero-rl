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

__device__ inline bool eval_lodi_ghost_dir_2d_dev(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    int nx,
    int ny,
    std::size_t n,
    int y_row,
    int dir,
    Scalar rho0,
    Scalar k_relax,
    Scalar& out_f) {
    const std::size_t ib =
        static_cast<std::size_t>(y_row) * static_cast<std::size_t>(nx) +
        static_cast<std::size_t>(nx - 1);
    const std::size_t im = ib - 1;
    const Scalar r0 = f_curr[ib], r1 = f_curr[1 * n + ib], r2 = f_curr[2 * n + ib];
    const Scalar r3 = f_curr[3 * n + ib], r4 = f_curr[4 * n + ib], r5 = f_curr[5 * n + ib];
    const Scalar r6 = f_curr[6 * n + ib], r7 = f_curr[7 * n + ib], r8 = f_curr[8 * n + ib];
    const Scalar rho_r = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7 + r8;
    if (!isfinite(rho_r) || rho_r <= 0.0f) {
        return false;
    }
    const Scalar inv_rr = 1.0f / rho_r;
    const Scalar ux_r = ((r1 + r5 + r8) - (r3 + r6 + r7)) * inv_rr;
    const Scalar uy_r = ((r2 + r5 + r6) - (r4 + r7 + r8)) * inv_rr;
    if (!isfinite(ux_r) || !isfinite(uy_r)) {
        return false;
    }

    const bool has_rm = (mask[im] == 0);
    Scalar rho_rm = rho_r, ux_rm = ux_r, uy_rm = uy_r, fd_rm = 0.0f;
    if (has_rm) {
        const Scalar q0 = f_curr[im], q1 = f_curr[1 * n + im], q2 = f_curr[2 * n + im];
        const Scalar q3 = f_curr[3 * n + im], q4 = f_curr[4 * n + im], q5 = f_curr[5 * n + im];
        const Scalar q6 = f_curr[6 * n + im], q7 = f_curr[7 * n + im], q8 = f_curr[8 * n + im];
        rho_rm = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7 + q8;
        if (!isfinite(rho_rm) || rho_rm <= 0.0f) {
            return false;
        }
        const Scalar inv_rm = 1.0f / rho_rm;
        ux_rm = ((q1 + q5 + q8) - (q3 + q6 + q7)) * inv_rm;
        uy_rm = ((q2 + q5 + q6) - (q4 + q7 + q8)) * inv_rm;
        if (!isfinite(ux_rm) || !isfinite(uy_rm)) {
            return false;
        }
        fd_rm = f_curr[static_cast<std::size_t>(dir) * n + im];
    }

    const Scalar u_n = fmaxf(ux_r, 0.0f);
    const Scalar d5 = kCs2 * (rho_r - rho_rm) + rho_r * kCs * (ux_r - ux_rm);
    const Scalar l1 = k_relax * kCs2 * (rho_r - rho0);
    const Scalar d1 = -l1 / fmaxf(kCs - u_n, 0.2f);
    const Scalar rho_g = rho_r + (d5 + d1) * kInv2Cs2;
    const Scalar ux_g = ux_r + (d5 - d1) * (kInv2Cs * inv_rr);
    const bool row_edge = (y_row == 0 || y_row == ny - 1);
    const Scalar uy_g = row_edge ? 0.0f : (uy_r - u_n * (uy_r - uy_rm));
    if (!isfinite(rho_g) || rho_g <= 0.0f || !isfinite(ux_g) || !isfinite(uy_g)) {
        return false;
    }
    const Scalar base_g = 1.0f - 1.5f * (ux_g * ux_g + uy_g * uy_g);
    Scalar val = feq_2d_dev(dir, rho_g, ux_g, uy_g, base_g);
    if (has_rm) {
        const Scalar base_m = 1.0f - 1.5f * (ux_rm * ux_rm + uy_rm * uy_rm);
        val += fd_rm - feq_2d_dev(dir, rho_rm, ux_rm, uy_rm, base_m);
    }
    out_f = val;
    return true;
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
    const std::size_t nx_u = static_cast<std::size_t>(nx);
    const bool is_lateral_edge = (y == 0 || y == ny - 1);
    const bool solid_south = (y > 0 && mask[idx_b - nx_u] != 0);
    const bool solid_north = (y + 1 < ny && mask[idx_b + nx_u] != 0);
    const bool touches_wall = is_lateral_edge || solid_south || solid_north;
    Scalar rho_ghost = rho_b;
    Scalar ux_ghost = ux_b;
    Scalar uy_ghost = 0.0f;
    Scalar rho_m = rho_b;
    Scalar ux_m = ux_b;
    Scalar uy_m = uy_b;
    Scalar m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;
    Scalar m5 = 0.0f, m6 = 0.0f, m7 = 0.0f, m8 = 0.0f;

    if (outlet == OutletModel::NSCBC) {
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

        const Scalar d5 = kCs2 * drho_dx + rho_b * kCs * dux_dx;
        const Scalar l5 = (u_n + kCs) * d5;
        const Scalar l1 = k_relax * kCs2 * (rho_b - rho0);
        const Scalar l3 = u_n * duy_dx;

        if (!touches_wall) {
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

        // East-ghost state at (x + 1, t) consistent with LODI (outgoing d5, incoming anchor l1).
        const Scalar d1 = -l1 / fmaxf(kCs - u_n, 0.2f);
        rho_ghost = rho_b + (d5 + d1) * kInv2Cs2;
        ux_ghost = ux_b + (d5 - d1) * (kInv2Cs * inv_rb);
        uy_ghost = is_lateral_edge ? 0.0f : (uy_b - l3);
        if (!isfinite(rho_ghost) || rho_ghost <= 0.0f ||
            !isfinite(ux_ghost) || !isfinite(uy_ghost)) {
            return false;
        }
    }

    // Pull known c_ix >= 0 via lateral-BC-aware pull_dir_2d (shared by Convective everywhere and
    // NSCBC on y = 0 / ny - 1 corner or obstacle-adjacent cells to preserve wall bounce-back).
    f0 = b0;
    f1 = pull_dir_2d<kBC, kMovingWall, 1>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx_b);
    f2 = pull_dir_2d<kBC, kMovingWall, 2>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx_b);
    f4 = pull_dir_2d<kBC, kMovingWall, 4>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx_b);
    f5 = pull_dir_2d<kBC, kMovingWall, 5>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx_b);
    f8 = pull_dir_2d<kBC, kMovingWall, 8>(f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx_b);

    if (outlet == OutletModel::NSCBC) {
        const Scalar base_g = 1.0f - 1.5f * (ux_ghost * ux_ghost + uy_ghost * uy_ghost);
        const Scalar base_m = 1.0f - 1.5f * (ux_m * ux_m + uy_m * uy_m);
        auto lodi_curr = [&](int d, Scalar md) -> Scalar {
            Scalar val = feq_2d_dev(d, rho_ghost, ux_ghost, uy_ghost, base_g);
            if (has_m) {
                val += md - feq_2d_dev(d, rho_m, ux_m, uy_m, base_m);
            }
            return val;
        };
        f3 = lodi_curr(3, m3);

        if (y == 0) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f6 = b8;
            } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround) {
                f6 = b8 - (6.0f * kW[6]) * rho0 * u_inlet;
            } else {
                f6 = lodi_curr(7, m7);
            }
        } else if (solid_south) {
            const std::size_t sb = idx_b - nx_u;
            f6 = b8;
            if constexpr (kMovingWall) {
                f6 -= (6.0f * kW[6]) * rho0 * (wall_ux[sb] - wall_uy[sb]);
            }
        } else {
            if (!eval_lodi_ghost_dir_2d_dev(f_curr, mask, nx, ny, n, y - 1, 6, rho0, k_relax, f6)) {
                return false;
            }
        }

        if (y == ny - 1) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f7 = b5;
            } else {
                f7 = lodi_curr(6, m6);
            }
        } else if (solid_north) {
            const std::size_t nb = idx_b + nx_u;
            f7 = b5;
            if constexpr (kMovingWall) {
                f7 -= (6.0f * kW[7]) * rho0 * (wall_ux[nb] + wall_uy[nb]);
            }
        } else {
            if (!eval_lodi_ghost_dir_2d_dev(f_curr, mask, nx, ny, n, y + 1, 7, rho0, k_relax, f7)) {
                return false;
            }
        }
        return true;
    }

    // Explicit convective outflow (Lou et al. 2013) on unknown incoming dirs 3, 6, 7.
    Scalar u_c = fmaxf(u_inlet, ux_b);
    u_c = fminf(fmaxf(u_c, 1e-3f), 0.5f);
    const Scalar one_m_uc = 1.0f - u_c;
    const Scalar anchor = 3.0f * k_relax * (rho_b - rho0);

    const Scalar c3 = has_m ? f_curr[3 * n + idx_m] : b3;
    const Scalar c6 = has_m ? f_curr[6 * n + idx_m] : b6;
    const Scalar c7 = has_m ? f_curr[7 * n + idx_m] : b7;
    f3 = one_m_uc * b3 + u_c * c3 - anchor * kW[3];
    f6 = one_m_uc * b6 + u_c * c6 - anchor * kW[6];
    f7 = one_m_uc * b7 + u_c * c7 - anchor * kW[7];
    return true;
}

} // namespace aero_rl::cuda
