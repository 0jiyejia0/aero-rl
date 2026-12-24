#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cpu/d2q9/boundaries.hpp"
#include "core/cpu/d2q9/collide.hpp"
#include "core/cpu/d2q9/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

namespace outlet_detail {

inline constexpr Scalar kCs2 = Scalar{1} / Scalar{3};
inline constexpr Scalar kCs = Scalar{0.5773502691896258f};     // 1 / sqrt(3)
inline constexpr Scalar kInv2Cs2 = Scalar{1.5f};                // 1 / (2 * c_s^2)
inline constexpr Scalar kInv2Cs = Scalar{0.8660254037844386f};  // 1 / (2 * c_s)

[[nodiscard]] inline Scalar compute_outlet_k(
    Scalar outlet_sigma, Scalar u_inlet, std::size_t nx) noexcept {
    const Scalar ma = std::abs(u_inlet) / kCs;
    const Scalar one_m_ma2 = std::max(Scalar{0}, Scalar{1} - ma * ma);
    const Scalar k_raw =
        outlet_sigma * one_m_ma2 * kCs / static_cast<Scalar>(nx);
    // Cap K <= 1 so explicit relaxation 0.5 * K <= 0.5 cannot overshoot rho0 on tiny grids.
    return std::min(k_raw, Scalar{1});
}

[[nodiscard]] inline Scalar feq_2d(
    int dir, Scalar rho, Scalar ux, Scalar uy, Scalar base) noexcept {
    const Scalar cu =
        static_cast<Scalar>(kCx[dir]) * ux + static_cast<Scalar>(kCy[dir]) * uy;
    return kW[dir] * rho * (base + Scalar{3} * cu + Scalar{4.5f} * cu * cu);
}

// Compute single east-ghost incoming population f_d*(nx, y_row, t) from row y_row via 1D LODI
// + conservative f_neq(nx - 2, y_row) so corner/edge diagonals sample their true geometric row.
[[nodiscard]] inline bool eval_lodi_ghost_dir_2d(
    const PopArrays2D& src_f,
    const CpuGridSlice& grid,
    std::ptrdiff_t y_row,
    int dir,
    Scalar rho0,
    Scalar k_relax,
    Scalar& out_f) noexcept {
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto ib = static_cast<std::size_t>(y_row * nx_s + (nx_s - 1));
    const std::size_t im = ib - 1;
    const Scalar r0 = src_f[0][ib], r1 = src_f[1][ib], r2 = src_f[2][ib];
    const Scalar r3 = src_f[3][ib], r4 = src_f[4][ib], r5 = src_f[5][ib];
    const Scalar r6 = src_f[6][ib], r7 = src_f[7][ib], r8 = src_f[8][ib];
    const Scalar rho_r = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7 + r8;
    if (!std::isfinite(rho_r) || rho_r <= Scalar{0}) {
        return false;
    }
    const Scalar inv_rr = Scalar{1} / rho_r;
    const Scalar ux_r = ((r1 + r5 + r8) - (r3 + r6 + r7)) * inv_rr;
    const Scalar uy_r = ((r2 + r5 + r6) - (r4 + r7 + r8)) * inv_rr;
    if (!std::isfinite(ux_r) || !std::isfinite(uy_r)) {
        return false;
    }

    const bool has_rm = (grid.mask[im] == 0);
    Scalar rho_rm = rho_r, ux_rm = ux_r, uy_rm = uy_r, fd_rm = Scalar{0};
    if (has_rm) {
        const Scalar q0 = src_f[0][im], q1 = src_f[1][im], q2 = src_f[2][im];
        const Scalar q3 = src_f[3][im], q4 = src_f[4][im], q5 = src_f[5][im];
        const Scalar q6 = src_f[6][im], q7 = src_f[7][im], q8 = src_f[8][im];
        rho_rm = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7 + q8;
        if (!std::isfinite(rho_rm) || rho_rm <= Scalar{0}) {
            return false;
        }
        const Scalar inv_rm = Scalar{1} / rho_rm;
        ux_rm = ((q1 + q5 + q8) - (q3 + q6 + q7)) * inv_rm;
        uy_rm = ((q2 + q5 + q6) - (q4 + q7 + q8)) * inv_rm;
        if (!std::isfinite(ux_rm) || !std::isfinite(uy_rm)) {
            return false;
        }
        fd_rm = src_f[static_cast<std::size_t>(dir)][im];
    }

    const Scalar u_n = (ux_r > Scalar{0}) ? ux_r : Scalar{0};
    const Scalar d5 = kCs2 * (rho_r - rho_rm) + rho_r * kCs * (ux_r - ux_rm);
    const Scalar l1 = k_relax * kCs2 * (rho_r - rho0);
    const Scalar d1 = -l1 / std::max(kCs - u_n, Scalar{0.2f});
    const Scalar rho_g = rho_r + (d5 + d1) * kInv2Cs2;
    const Scalar ux_g = ux_r + (d5 - d1) * (kInv2Cs * inv_rr);
    const bool row_edge = (y_row == 0 || y_row == ny_s - 1);
    const Scalar uy_g = row_edge ? Scalar{0} : (uy_r - u_n * (uy_r - uy_rm));
    if (!std::isfinite(rho_g) || rho_g <= Scalar{0} || !std::isfinite(ux_g) || !std::isfinite(uy_g)) {
        return false;
    }
    const Scalar base_g = Scalar{1} - Scalar{1.5f} * (ux_g * ux_g + uy_g * uy_g);
    Scalar val = feq_2d(dir, rho_g, ux_g, uy_g, base_g);
    if (has_rm) {
        const Scalar base_m = Scalar{1} - Scalar{1.5f} * (ux_rm * ux_rm + uy_rm * uy_rm);
        val += fd_rm - feq_2d(dir, rho_rm, ux_rm, uy_rm, base_m);
    }
    out_f = val;
    return true;
}

} // namespace outlet_detail

// Reconstruct pre-collision f(nx - 1, y, t + 1) from post-collision src_f = f*(t) using either
// 1D LODI non-reflecting NSCBC (Poinsot & Lele 1992 / Wissocq et al. 2017) or explicit convective
// outflow (Lou et al. 2013). Reading only src_f guarantees bit-exact step(1)*N == step(N).
template <BoundaryCondition kBC, bool kMovingWall>
[[nodiscard]] inline bool reconstruct_east_outlet_2d(
    const PopArrays2D& src_f,
    const CpuGridSlice& grid,
    std::ptrdiff_t y,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4,
    Scalar& f5, Scalar& f6, Scalar& f7, Scalar& f8) noexcept {
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const std::ptrdiff_t x = nx_s - 1;
    const auto idx_b = static_cast<std::size_t>(y * nx_s + x);
    const std::size_t idx_m = idx_b - 1;

    // Collision conserves mass & momentum, so src_f(t) yields exact (rho, u) at time t.
    const Scalar b0 = src_f[0][idx_b];
    const Scalar b1 = src_f[1][idx_b];
    const Scalar b2 = src_f[2][idx_b];
    const Scalar b3 = src_f[3][idx_b];
    const Scalar b4 = src_f[4][idx_b];
    const Scalar b5 = src_f[5][idx_b];
    const Scalar b6 = src_f[6][idx_b];
    const Scalar b7 = src_f[7][idx_b];
    const Scalar b8 = src_f[8][idx_b];

    const Scalar rho_b = b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8;
    if (!std::isfinite(rho_b) || rho_b <= Scalar{0}) {
        return false;
    }
    const Scalar inv_rb = Scalar{1} / rho_b;
    const Scalar ux_b = ((b1 + b5 + b8) - (b3 + b6 + b7)) * inv_rb;
    const Scalar uy_b = ((b2 + b5 + b6) - (b4 + b7 + b8)) * inv_rb;
    if (!std::isfinite(ux_b) || !std::isfinite(uy_b)) {
        return false;
    }

    const bool has_m = (grid.mask[idx_m] == 0);
    const Scalar k_relax = outlet_detail::compute_outlet_k(outlet_sigma, u_inlet, grid.nx);
    const bool is_lateral_edge = (y == 0 || y == ny_s - 1);
    const bool solid_south = (y > 0 && grid.mask[idx_b - grid.nx] != 0);
    const bool solid_north = (y + 1 < ny_s && grid.mask[idx_b + grid.nx] != 0);
    const bool touches_wall = is_lateral_edge || solid_south || solid_north;

    Scalar rho_ghost = rho_b;
    Scalar ux_ghost = ux_b;
    Scalar uy_ghost = Scalar{0};
    Scalar rho_m = rho_b;
    Scalar ux_m = ux_b;
    Scalar uy_m = uy_b;
    Scalar m0 = Scalar{0}, m1 = Scalar{0}, m2 = Scalar{0}, m3 = Scalar{0}, m4 = Scalar{0};
    Scalar m5 = Scalar{0}, m6 = Scalar{0}, m7 = Scalar{0}, m8 = Scalar{0};

    if (outlet == OutletModel::NSCBC) {
        if (has_m) {
            m0 = src_f[0][idx_m];
            m1 = src_f[1][idx_m];
            m2 = src_f[2][idx_m];
            m3 = src_f[3][idx_m];
            m4 = src_f[4][idx_m];
            m5 = src_f[5][idx_m];
            m6 = src_f[6][idx_m];
            m7 = src_f[7][idx_m];
            m8 = src_f[8][idx_m];
            rho_m = m0 + m1 + m2 + m3 + m4 + m5 + m6 + m7 + m8;
            if (!std::isfinite(rho_m) || rho_m <= Scalar{0}) {
                return false;
            }
            const Scalar inv_rm = Scalar{1} / rho_m;
            ux_m = ((m1 + m5 + m8) - (m3 + m6 + m7)) * inv_rm;
            uy_m = ((m2 + m5 + m6) - (m4 + m7 + m8)) * inv_rm;
            if (!std::isfinite(ux_m) || !std::isfinite(uy_m)) {
                return false;
            }
        }

        const Scalar drho_dx = rho_b - rho_m;
        const Scalar dux_dx = ux_b - ux_m;
        const Scalar duy_dx = uy_b - uy_m;
        // Clamp outward normal velocity >= 0 to avoid amplifying backflow disturbances.
        const Scalar u_n = (ux_b > Scalar{0}) ? ux_b : Scalar{0};

        const Scalar d5 = outlet_detail::kCs2 * drho_dx + rho_b * outlet_detail::kCs * dux_dx;
        const Scalar l5 = (u_n + outlet_detail::kCs) * d5;
        const Scalar l1 = k_relax * outlet_detail::kCs2 * (rho_b - rho0);
        const Scalar l3 = u_n * duy_dx;

        if (!touches_wall) {
            const Scalar rho_tgt = rho_b - (l5 + l1) * outlet_detail::kInv2Cs2;
            const Scalar ux_tgt = ux_b - (l5 - l1) * (outlet_detail::kInv2Cs * inv_rb);
            const Scalar uy_tgt = uy_b - l3;
            if (!std::isfinite(rho_tgt) || rho_tgt <= Scalar{0} ||
                !std::isfinite(ux_tgt) || !std::isfinite(uy_tgt)) {
                return false;
            }

            const Scalar base_t = Scalar{1} - Scalar{1.5f} * (ux_tgt * ux_tgt + uy_tgt * uy_tgt);
            f0 = outlet_detail::feq_2d(0, rho_tgt, ux_tgt, uy_tgt, base_t);
            f1 = outlet_detail::feq_2d(1, rho_tgt, ux_tgt, uy_tgt, base_t);
            f2 = outlet_detail::feq_2d(2, rho_tgt, ux_tgt, uy_tgt, base_t);
            f3 = outlet_detail::feq_2d(3, rho_tgt, ux_tgt, uy_tgt, base_t);
            f4 = outlet_detail::feq_2d(4, rho_tgt, ux_tgt, uy_tgt, base_t);
            f5 = outlet_detail::feq_2d(5, rho_tgt, ux_tgt, uy_tgt, base_t);
            f6 = outlet_detail::feq_2d(6, rho_tgt, ux_tgt, uy_tgt, base_t);
            f7 = outlet_detail::feq_2d(7, rho_tgt, ux_tgt, uy_tgt, base_t);
            f8 = outlet_detail::feq_2d(8, rho_tgt, ux_tgt, uy_tgt, base_t);

            if (has_m) {
                // Exact conservative non-equilibrium extrapolation: sum(f_neq) == 0, sum(c*f_neq) == 0.
                const Scalar base_m = Scalar{1} - Scalar{1.5f} * (ux_m * ux_m + uy_m * uy_m);
                f0 += m0 - outlet_detail::feq_2d(0, rho_m, ux_m, uy_m, base_m);
                f1 += m1 - outlet_detail::feq_2d(1, rho_m, ux_m, uy_m, base_m);
                f2 += m2 - outlet_detail::feq_2d(2, rho_m, ux_m, uy_m, base_m);
                f3 += m3 - outlet_detail::feq_2d(3, rho_m, ux_m, uy_m, base_m);
                f4 += m4 - outlet_detail::feq_2d(4, rho_m, ux_m, uy_m, base_m);
                f5 += m5 - outlet_detail::feq_2d(5, rho_m, ux_m, uy_m, base_m);
                f6 += m6 - outlet_detail::feq_2d(6, rho_m, ux_m, uy_m, base_m);
                f7 += m7 - outlet_detail::feq_2d(7, rho_m, ux_m, uy_m, base_m);
                f8 += m8 - outlet_detail::feq_2d(8, rho_m, ux_m, uy_m, base_m);
            }
            return true;
        }

        // East-ghost state at (x + 1, t) consistent with LODI (outgoing d5, incoming anchor l1):
        // c_s^2 * drho_g + rho*c_s * dux_g = d5,  c_s^2 * drho_g - rho*c_s * dux_g = -l1/(c_s - u_n).
        // Streams exact non-reflecting c_ix == -1 populations while keeping all eigenvalues < 0.9.
        const Scalar d1 = -l1 / std::max(outlet_detail::kCs - u_n, Scalar{0.2f});
        rho_ghost = rho_b + (d5 + d1) * outlet_detail::kInv2Cs2;
        ux_ghost = ux_b + (d5 - d1) * (outlet_detail::kInv2Cs * inv_rb);
        uy_ghost = is_lateral_edge ? Scalar{0} : (uy_b - l3);
        if (!std::isfinite(rho_ghost) || rho_ghost <= Scalar{0} ||
            !std::isfinite(ux_ghost) || !std::isfinite(uy_ghost)) {
            return false;
        }
    }

    // Pull known c_ix >= 0 via lateral-BC-aware pull_dir (shared by Convective everywhere and
    // NSCBC on y = 0 / ny - 1 corner or obstacle-adjacent cells to preserve wall bounce-back).
    const Scalar* wux = kMovingWall ? grid.wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy : nullptr;
    f0 = b0;
    f1 = pull_dir_2d<kBC, kMovingWall, 1>(src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx_b);
    f2 = pull_dir_2d<kBC, kMovingWall, 2>(src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx_b);
    f4 = pull_dir_2d<kBC, kMovingWall, 4>(src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx_b);
    f5 = pull_dir_2d<kBC, kMovingWall, 5>(src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx_b);
    f8 = pull_dir_2d<kBC, kMovingWall, 8>(src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx_b);

    if (outlet == OutletModel::NSCBC) {
        // Lateral-wall-compatible LODI ghost-cell reconstruction on unknown east-incoming dirs
        // (3, 6, 7): local wall bounce-back on links hitting a solid wall, specular reflection on
        // free-slip walls, and true geometric row y - c_iy LODI ghost on interior-facing diagonals.
        const Scalar base_g = Scalar{1} - Scalar{1.5f} * (ux_ghost * ux_ghost + uy_ghost * uy_ghost);
        const Scalar base_m = Scalar{1} - Scalar{1.5f} * (ux_m * ux_m + uy_m * uy_m);
        auto lodi_curr = [&](int d, Scalar md) noexcept -> Scalar {
            Scalar val = outlet_detail::feq_2d(d, rho_ghost, ux_ghost, uy_ghost, base_g);
            if (has_m) {
                val += md - outlet_detail::feq_2d(d, rho_m, ux_m, uy_m, base_m);
            }
            return val;
        };
        f3 = lodi_curr(3, m3);

        // Dir 6 = (-1, +1) streams from (x + 1, y - 1); opposite is 8 = (+1, -1).
        if (y == 0) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f6 = b8;
            } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround) {
                f6 = b8 - (Scalar{6} * kW[6]) * rho0 * u_inlet;
            } else {
                f6 = lodi_curr(7, m7);
            }
        } else if (solid_south) {
            const std::size_t sb = idx_b - grid.nx;
            f6 = b8;
            if constexpr (kMovingWall) {
                f6 -= (Scalar{6} * kW[6]) * rho0 * (wux[sb] - wuy[sb]);
            }
        } else {
            if (!outlet_detail::eval_lodi_ghost_dir_2d(src_f, grid, y - 1, 6, rho0, k_relax, f6)) {
                return false;
            }
        }

        // Dir 7 = (-1, -1) streams from (x + 1, y + 1); opposite is 5 = (+1, +1).
        if (y == ny_s - 1) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f7 = b5;
            } else {
                f7 = lodi_curr(6, m6);
            }
        } else if (solid_north) {
            const std::size_t nb = idx_b + grid.nx;
            f7 = b5;
            if constexpr (kMovingWall) {
                f7 -= (Scalar{6} * kW[7]) * rho0 * (wux[nb] + wuy[nb]);
            }
        } else {
            if (!outlet_detail::eval_lodi_ghost_dir_2d(src_f, grid, y + 1, 7, rho0, k_relax, f7)) {
                return false;
            }
        }
        return true;
    }

    // Convective outflow (Lou et al. 2013): explicitly advect unknown incoming c_ix == -1 (3, 6, 7).
    Scalar u_c = std::max(u_inlet, ux_b);
    u_c = std::clamp(u_c, Scalar{1e-3f}, Scalar{0.5f});
    const Scalar one_m_uc = Scalar{1} - u_c;
    // sum_{c_ix=-1} w_i = 1/6 with symmetric c_iy -> -3*K*w_i*(rho_b-rho0) shifts rho by -0.5*K*drho
    // and introduces zero transverse momentum while preserving exact uniform-flow fixed points.
    const Scalar anchor = Scalar{3} * k_relax * (rho_b - rho0);

    const Scalar c3 = has_m ? src_f[3][idx_m] : b3;
    const Scalar c6 = has_m ? src_f[6][idx_m] : b6;
    const Scalar c7 = has_m ? src_f[7][idx_m] : b7;
    f3 = one_m_uc * b3 + u_c * c3 - anchor * kW[3];
    f6 = one_m_uc * b6 + u_c * c6 - anchor * kW[6];
    f7 = one_m_uc * b7 + u_c * c7 - anchor * kW[7];
    return true;
}

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
inline void east_outlet_fused_cell_2d(
    const PopArrays2D& src_f,
    PopArrays2D& dst_f,
    const CpuGridSlice& grid,
    std::ptrdiff_t y,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams& params,
    int& local_div) noexcept {
    const std::size_t x = grid.nx - 1;
    const std::size_t idx = static_cast<std::size_t>(y) * grid.nx + x;
    if (grid.mask[idx] != 0) {
        return;
    }
    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    if (!reconstruct_east_outlet_2d<kBC, kMovingWall>(
            src_f, grid, y, rho0, u_inlet, outlet, outlet_sigma,
            f0, f1, f2, f3, f4, f5, f6, f7, f8)) {
        local_div = 1;
        return;
    }

    const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
    if (!std::isfinite(rho) || rho <= Scalar{0}) {
        local_div = 1;
        return;
    }
    const Scalar inv_rho = Scalar{1} / rho;
    const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
    const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;
    if (!std::isfinite(ux) || !std::isfinite(uy)) {
        local_div = 1;
        return;
    }

    collide_scalars_2d<kMode>(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho, ux, uy, x, params);
    dst_f[0][idx] = f0;
    dst_f[1][idx] = f1;
    dst_f[2][idx] = f2;
    dst_f[3][idx] = f3;
    dst_f[4][idx] = f4;
    dst_f[5][idx] = f5;
    dst_f[6][idx] = f6;
    dst_f[7][idx] = f7;
    dst_f[8][idx] = f8;
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void east_outlet_epilogue_cell_2d(
    const PopArrays2D& src_f,
    PopArrays2D& dst_f,
    const CpuGridSlice& grid,
    std::ptrdiff_t y,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    int& local_div) noexcept {
    const std::size_t idx = static_cast<std::size_t>(y) * grid.nx + (grid.nx - 1);
    if (grid.mask[idx] != 0) {
        return;
    }
    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    if (!reconstruct_east_outlet_2d<kBC, kMovingWall>(
            src_f, grid, y, rho0, u_inlet, outlet, outlet_sigma,
            f0, f1, f2, f3, f4, f5, f6, f7, f8)) {
        local_div = 1;
        return;
    }

    dst_f[0][idx] = f0;
    dst_f[1][idx] = f1;
    dst_f[2][idx] = f2;
    dst_f[3][idx] = f3;
    dst_f[4][idx] = f4;
    dst_f[5][idx] = f5;
    dst_f[6][idx] = f6;
    dst_f[7][idx] = f7;
    dst_f[8][idx] = f8;

    const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
    if (!std::isfinite(rho) || rho <= Scalar{0}) {
        grid.rho[idx] = rho;
        grid.ux[idx] = Scalar{0};
        grid.uy[idx] = Scalar{0};
        local_div = 1;
        return;
    }
    const Scalar inv_rho = Scalar{1} / rho;
    const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
    const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;
    grid.rho[idx] = rho;
    grid.ux[idx] = ux;
    grid.uy[idx] = uy;
    if (!std::isfinite(ux) || !std::isfinite(uy)) {
        local_div = 1;
    }
}

} // namespace aero_rl::cpu
