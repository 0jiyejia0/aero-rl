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

    if (outlet == OutletModel::NSCBC) {
        Scalar rho_m = rho_b;
        Scalar ux_m = ux_b;
        Scalar uy_m = uy_b;
        Scalar m0 = Scalar{0}, m1 = Scalar{0}, m2 = Scalar{0}, m3 = Scalar{0}, m4 = Scalar{0};
        Scalar m5 = Scalar{0}, m6 = Scalar{0}, m7 = Scalar{0}, m8 = Scalar{0};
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

        const Scalar l5 = (u_n + outlet_detail::kCs) *
                          (outlet_detail::kCs2 * drho_dx + rho_b * outlet_detail::kCs * dux_dx);
        const Scalar l1 = k_relax * outlet_detail::kCs2 * (rho_b - rho0);
        const Scalar l3 = u_n * duy_dx;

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

    // Convective outflow (Lou et al. 2013): pull known c_ix >= 0 via lateral-BC-aware pull_dir,
    // and explicitly advect unknown incoming c_ix == -1 (dirs 3, 6, 7) with optional weak anchor.
    const Scalar* wux = kMovingWall ? grid.wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy : nullptr;
    f0 = b0;
    f1 = pull_dir_2d<kBC, kMovingWall, 1>(src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx_b);
    f2 = pull_dir_2d<kBC, kMovingWall, 2>(src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx_b);
    f4 = pull_dir_2d<kBC, kMovingWall, 4>(src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx_b);
    f5 = pull_dir_2d<kBC, kMovingWall, 5>(src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx_b);
    f8 = pull_dir_2d<kBC, kMovingWall, 8>(src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx_b);

    Scalar u_c = std::max(u_inlet, ux_b);
    u_c = std::clamp(u_c, Scalar{1e-3f}, Scalar{0.5f});
    const Scalar one_m_uc = Scalar{1} - u_c;
    // sum_{c_ix=-1} w_i = 1/6 with symmetric c_iy -> -3*K*w_i*(rho_b-rho0) shifts rho by -0.5*K*drho
    // and introduces zero transverse momentum while preserving exact uniform-flow fixed points.
    const Scalar anchor = Scalar{3} * k_relax * (rho_b - rho0);

    const Scalar m3 = has_m ? src_f[3][idx_m] : b3;
    const Scalar m6 = has_m ? src_f[6][idx_m] : b6;
    const Scalar m7 = has_m ? src_f[7][idx_m] : b7;
    f3 = one_m_uc * b3 + u_c * m3 - anchor * kW[3];
    f6 = one_m_uc * b6 + u_c * m6 - anchor * kW[6];
    f7 = one_m_uc * b7 + u_c * m7 - anchor * kW[7];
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
