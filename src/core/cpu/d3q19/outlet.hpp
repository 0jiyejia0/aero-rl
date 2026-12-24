#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cpu/d3q19/boundaries.hpp"
#include "core/cpu/d3q19/collide.hpp"
#include "core/cpu/d3q19/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu::d3q19 {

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
    return std::min(k_raw, Scalar{1});
}

[[nodiscard]] inline Scalar feq_3d(
    int dir, Scalar rho, Scalar ux, Scalar uy, Scalar uz, Scalar base) noexcept {
    const Scalar cu = static_cast<Scalar>(kCx[dir]) * ux +
                      static_cast<Scalar>(kCy[dir]) * uy +
                      static_cast<Scalar>(kCz[dir]) * uz;
    return kW[dir] * rho * (base + Scalar{3} * cu + Scalar{4.5f} * cu * cu);
}

inline void load_cell_macro_3d(
    const PopArrays3D& src_f,
    std::size_t idx,
    Scalar& rho,
    Scalar& jx,
    Scalar& jy,
    Scalar& jz) noexcept {
    compute_macro_3d(
        src_f[0][idx], src_f[1][idx], src_f[2][idx], src_f[3][idx], src_f[4][idx],
        src_f[5][idx], src_f[6][idx], src_f[7][idx], src_f[8][idx], src_f[9][idx],
        src_f[10][idx], src_f[11][idx], src_f[12][idx], src_f[13][idx], src_f[14][idx],
        src_f[15][idx], src_f[16][idx], src_f[17][idx], src_f[18][idx],
        rho, jx, jy, jz);
}

// Compute single 3D east-ghost incoming population f_d*(nx, y_row, z_row, t) via 1D LODI + f_neq
// so east edge/corner diagonal links sample their true geometric neighbor row (y_row, z_row).
[[nodiscard]] inline bool eval_lodi_ghost_dir_3d(
    const PopArrays3D& src_f,
    const CpuGrid3D& grid,
    std::ptrdiff_t y_row,
    std::ptrdiff_t z_row,
    int dir,
    Scalar rho0,
    Scalar k_relax,
    Scalar& out_f) noexcept {
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(grid.nz);
    const auto ib = static_cast<std::size_t>((z_row * ny_s + y_row) * nx_s + (nx_s - 1));
    const std::size_t im = ib - 1;
    Scalar rho_r, jx_r, jy_r, jz_r;
    load_cell_macro_3d(src_f, ib, rho_r, jx_r, jy_r, jz_r);
    if (!std::isfinite(rho_r) || rho_r <= Scalar{0}) {
        return false;
    }
    const Scalar inv_rr = Scalar{1} / rho_r;
    const Scalar ux_r = jx_r * inv_rr;
    const Scalar uy_r = jy_r * inv_rr;
    const Scalar uz_r = jz_r * inv_rr;
    if (!std::isfinite(ux_r) || !std::isfinite(uy_r) || !std::isfinite(uz_r)) {
        return false;
    }

    const bool has_rm = (grid.mask[im] == 0);
    Scalar rho_rm = rho_r, ux_rm = ux_r, uy_rm = uy_r, uz_rm = uz_r;
    if (has_rm) {
        Scalar jx_m, jy_m, jz_m;
        load_cell_macro_3d(src_f, im, rho_rm, jx_m, jy_m, jz_m);
        if (!std::isfinite(rho_rm) || rho_rm <= Scalar{0}) {
            return false;
        }
        const Scalar inv_rm = Scalar{1} / rho_rm;
        ux_rm = jx_m * inv_rm;
        uy_rm = jy_m * inv_rm;
        uz_rm = jz_m * inv_rm;
        if (!std::isfinite(ux_rm) || !std::isfinite(uy_rm) || !std::isfinite(uz_rm)) {
            return false;
        }
    }

    const Scalar u_n = (ux_r > Scalar{0}) ? ux_r : Scalar{0};
    const Scalar d5 = kCs2 * (rho_r - rho_rm) + rho_r * kCs * (ux_r - ux_rm);
    const Scalar l1 = k_relax * kCs2 * (rho_r - rho0);
    const Scalar d1 = -l1 / std::max(kCs - u_n, Scalar{0.2f});
    const Scalar rho_g = rho_r + (d5 + d1) * kInv2Cs2;
    const Scalar ux_g = ux_r + (d5 - d1) * (kInv2Cs * inv_rr);
    const Scalar uy_g = (y_row == 0 || y_row == ny_s - 1) ? Scalar{0} : (uy_r - u_n * (uy_r - uy_rm));
    const Scalar uz_g = (z_row == 0 || z_row == nz_s - 1) ? Scalar{0} : (uz_r - u_n * (uz_r - uz_rm));
    if (!std::isfinite(rho_g) || rho_g <= Scalar{0} ||
        !std::isfinite(ux_g) || !std::isfinite(uy_g) || !std::isfinite(uz_g)) {
        return false;
    }
    const Scalar base_g = Scalar{1} - Scalar{1.5f} * (ux_g * ux_g + uy_g * uy_g + uz_g * uz_g);
    Scalar val = feq_3d(dir, rho_g, ux_g, uy_g, uz_g, base_g);
    if (has_rm) {
        const Scalar base_m =
            Scalar{1} - Scalar{1.5f} * (ux_rm * ux_rm + uy_rm * uy_rm + uz_rm * uz_rm);
        val += src_f[static_cast<std::size_t>(dir)][im] - feq_3d(dir, rho_rm, ux_rm, uy_rm, uz_rm, base_m);
    }
    out_f = val;
    return true;
}

} // namespace outlet_detail

// Reconstruct pre-collision 3D f(nx - 1, y, z, t + 1) from post-collision src_f = f*(t) using
// 1D LODI NSCBC or explicit convective outflow. Reading only src_f preserves step(1)*N == step(N).
template <BoundaryCondition kBC, bool kMovingWall>
[[nodiscard]] inline bool reconstruct_east_outlet_3d(
    const PopArrays3D& src_f,
    const CpuGrid3D& grid,
    std::ptrdiff_t z,
    std::ptrdiff_t y,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4, Scalar& f5, Scalar& f6,
    Scalar& f7, Scalar& f8, Scalar& f9, Scalar& f10, Scalar& f11, Scalar& f12,
    Scalar& f13, Scalar& f14, Scalar& f15, Scalar& f16, Scalar& f17, Scalar& f18) noexcept {
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(grid.nz);
    const std::ptrdiff_t x = nx_s - 1;
    const auto idx_b = static_cast<std::size_t>((z * ny_s + y) * nx_s + x);
    const std::size_t idx_m = idx_b - 1;

    Scalar rho_b, jx_b, jy_b, jz_b;
    outlet_detail::load_cell_macro_3d(src_f, idx_b, rho_b, jx_b, jy_b, jz_b);
    if (!std::isfinite(rho_b) || rho_b <= Scalar{0}) {
        return false;
    }
    const Scalar inv_rb = Scalar{1} / rho_b;
    const Scalar ux_b = jx_b * inv_rb;
    const Scalar uy_b = jy_b * inv_rb;
    const Scalar uz_b = jz_b * inv_rb;
    if (!std::isfinite(ux_b) || !std::isfinite(uy_b) || !std::isfinite(uz_b)) {
        return false;
    }

    const bool has_m = (grid.mask[idx_m] == 0);
    const Scalar k_relax = outlet_detail::compute_outlet_k(outlet_sigma, u_inlet, grid.nx);
    const std::size_t y_stride = grid.nx;
    const std::size_t z_stride = grid.nx * grid.ny;
    const bool on_y_wall = (y == 0 || y == ny_s - 1);
    const bool on_z_wall = (z == 0 || z == nz_s - 1);
    const bool solid_ym = (y > 0 && grid.mask[idx_b - y_stride] != 0);
    const bool solid_yp = (y + 1 < ny_s && grid.mask[idx_b + y_stride] != 0);
    const bool solid_zm = (z > 0 && grid.mask[idx_b - z_stride] != 0);
    const bool solid_zp = (z + 1 < nz_s && grid.mask[idx_b + z_stride] != 0);
    const bool touches_wall =
        on_y_wall || on_z_wall || solid_ym || solid_yp || solid_zm || solid_zp;
    Scalar rho_ghost = rho_b;
    Scalar ux_ghost = ux_b;
    Scalar uy_edge = Scalar{0};
    Scalar uz_edge = Scalar{0};
    Scalar rho_m = rho_b;
    Scalar ux_m = ux_b;
    Scalar uy_m = uy_b;
    Scalar uz_m = uz_b;

    if (outlet == OutletModel::NSCBC) {
        if (has_m) {
            Scalar jx_m, jy_m, jz_m;
            outlet_detail::load_cell_macro_3d(src_f, idx_m, rho_m, jx_m, jy_m, jz_m);
            if (!std::isfinite(rho_m) || rho_m <= Scalar{0}) {
                return false;
            }
            const Scalar inv_rm = Scalar{1} / rho_m;
            ux_m = jx_m * inv_rm;
            uy_m = jy_m * inv_rm;
            uz_m = jz_m * inv_rm;
            if (!std::isfinite(ux_m) || !std::isfinite(uy_m) || !std::isfinite(uz_m)) {
                return false;
            }
        }

        const Scalar drho_dx = rho_b - rho_m;
        const Scalar dux_dx = ux_b - ux_m;
        const Scalar duy_dx = uy_b - uy_m;
        const Scalar duz_dx = uz_b - uz_m;
        const Scalar u_n = (ux_b > Scalar{0}) ? ux_b : Scalar{0};

        const Scalar d5 = outlet_detail::kCs2 * drho_dx + rho_b * outlet_detail::kCs * dux_dx;
        const Scalar l5 = (u_n + outlet_detail::kCs) * d5;
        const Scalar l1 = k_relax * outlet_detail::kCs2 * (rho_b - rho0);
        const Scalar l3 = u_n * duy_dx;
        const Scalar l4 = u_n * duz_dx;

        if (!touches_wall) {
            const Scalar rho_tgt = rho_b - (l5 + l1) * outlet_detail::kInv2Cs2;
            const Scalar ux_tgt = ux_b - (l5 - l1) * (outlet_detail::kInv2Cs * inv_rb);
            const Scalar uy_tgt = uy_b - l3;
            const Scalar uz_tgt = uz_b - l4;
            if (!std::isfinite(rho_tgt) || rho_tgt <= Scalar{0} ||
                !std::isfinite(ux_tgt) || !std::isfinite(uy_tgt) || !std::isfinite(uz_tgt)) {
                return false;
            }

            const Scalar base_t =
                Scalar{1} - Scalar{1.5f} * (ux_tgt * ux_tgt + uy_tgt * uy_tgt + uz_tgt * uz_tgt);
            const Scalar base_m =
                Scalar{1} - Scalar{1.5f} * (ux_m * ux_m + uy_m * uy_m + uz_m * uz_m);

            auto recon_dir = [&](int d) noexcept -> Scalar {
                Scalar val = outlet_detail::feq_3d(d, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t);
                if (has_m) {
                    val += src_f[d][idx_m] - outlet_detail::feq_3d(d, rho_m, ux_m, uy_m, uz_m, base_m);
                }
                return val;
            };
            f0 = recon_dir(0);
            f1 = recon_dir(1);
            f2 = recon_dir(2);
            f3 = recon_dir(3);
            f4 = recon_dir(4);
            f5 = recon_dir(5);
            f6 = recon_dir(6);
            f7 = recon_dir(7);
            f8 = recon_dir(8);
            f9 = recon_dir(9);
            f10 = recon_dir(10);
            f11 = recon_dir(11);
            f12 = recon_dir(12);
            f13 = recon_dir(13);
            f14 = recon_dir(14);
            f15 = recon_dir(15);
            f16 = recon_dir(16);
            f17 = recon_dir(17);
            f18 = recon_dir(18);
            return true;
        }
        // East-ghost state at (x + 1, t) consistent with LODI (outgoing d5, incoming anchor l1).
        const Scalar d1 = -l1 / std::max(outlet_detail::kCs - u_n, Scalar{0.2f});
        rho_ghost = rho_b + (d5 + d1) * outlet_detail::kInv2Cs2;
        ux_ghost = ux_b + (d5 - d1) * (outlet_detail::kInv2Cs * inv_rb);
        uy_edge = on_y_wall ? Scalar{0} : (uy_b - l3);
        uz_edge = on_z_wall ? Scalar{0} : (uz_b - l4);
        if (!std::isfinite(rho_ghost) || rho_ghost <= Scalar{0} ||
            !std::isfinite(ux_ghost) || !std::isfinite(uy_edge) || !std::isfinite(uz_edge)) {
            return false;
        }
    }

    // Pull known c_ix >= 0 via lateral-BC-aware pull_dir_3d (shared by Convective everywhere and
    // NSCBC on the 4 east-outlet lateral edges/corners to preserve lateral wall BCs).
    const std::uint8_t* mask = grid.mask.data();
    const Scalar* wux = kMovingWall ? grid.wall_ux.data() : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy.data() : nullptr;
    const Scalar* wuz = kMovingWall ? grid.wall_uz.data() : nullptr;
    f0 = src_f[0][idx_b];
    f1 = pull_dir_3d<kBC, kMovingWall, 1>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f3 = pull_dir_3d<kBC, kMovingWall, 3>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f4 = pull_dir_3d<kBC, kMovingWall, 4>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f5 = pull_dir_3d<kBC, kMovingWall, 5>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f6 = pull_dir_3d<kBC, kMovingWall, 6>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f7 = pull_dir_3d<kBC, kMovingWall, 7>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f9 = pull_dir_3d<kBC, kMovingWall, 9>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f11 = pull_dir_3d<kBC, kMovingWall, 11>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f13 = pull_dir_3d<kBC, kMovingWall, 13>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f15 = pull_dir_3d<kBC, kMovingWall, 15>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f16 = pull_dir_3d<kBC, kMovingWall, 16>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f17 = pull_dir_3d<kBC, kMovingWall, 17>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);
    f18 = pull_dir_3d<kBC, kMovingWall, 18>(src_f, mask, wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx_b);

    if (outlet == OutletModel::NSCBC) {
        // Lateral-wall-compatible LODI ghost-cell reconstruction on unknown east-incoming dirs
        // (2, 8, 10, 12, 14): local solid-wall bounce-back, specular reflection on free-slip
        // walls, and true geometric neighbor-row LODI ghost on interior-facing diagonals.
        const Scalar base_g =
            Scalar{1} - Scalar{1.5f} * (ux_ghost * ux_ghost + uy_edge * uy_edge + uz_edge * uz_edge);
        const Scalar base_m =
            Scalar{1} - Scalar{1.5f} * (ux_m * ux_m + uy_m * uy_m + uz_m * uz_m);
        auto lodi_curr = [&](int d) noexcept -> Scalar {
            Scalar val = outlet_detail::feq_3d(d, rho_ghost, ux_ghost, uy_edge, uz_edge, base_g);
            if (has_m) {
                val += src_f[static_cast<std::size_t>(d)][idx_m] -
                       outlet_detail::feq_3d(d, rho_m, ux_m, uy_m, uz_m, base_m);
            }
            return val;
        };
        f2 = lodi_curr(2);

        // Dir 8 = (-1, -1, 0) streams from (x + 1, y + 1, z); opposite is 7 = (+1, +1, 0).
        if (y == ny_s - 1) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f8 = src_f[7][idx_b];
            } else {
                f8 = lodi_curr(10);
            }
        } else if (solid_yp) {
            const std::size_t nb = idx_b + y_stride;
            f8 = src_f[7][idx_b];
            if constexpr (kMovingWall) {
                f8 -= (Scalar{6} * kW[8]) * rho0 * (wux[nb] + wuy[nb]);
            }
        } else {
            if (!outlet_detail::eval_lodi_ghost_dir_3d(src_f, grid, y + 1, z, 8, rho0, k_relax, f8)) {
                return false;
            }
        }

        // Dir 10 = (-1, +1, 0) streams from (x + 1, y - 1, z); opposite is 9 = (+1, -1, 0).
        if (y == 0) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f10 = src_f[9][idx_b];
            } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround) {
                f10 = src_f[9][idx_b] - (Scalar{6} * kW[10]) * rho0 * u_inlet;
            } else {
                f10 = lodi_curr(8);
            }
        } else if (solid_ym) {
            const std::size_t nb = idx_b - y_stride;
            f10 = src_f[9][idx_b];
            if constexpr (kMovingWall) {
                f10 -= (Scalar{6} * kW[10]) * rho0 * (wux[nb] - wuy[nb]);
            }
        } else {
            if (!outlet_detail::eval_lodi_ghost_dir_3d(src_f, grid, y - 1, z, 10, rho0, k_relax, f10)) {
                return false;
            }
        }

        // Dir 12 = (-1, 0, -1) streams from (x + 1, y, z + 1); opposite is 11 = (+1, 0, +1).
        if (z == nz_s - 1) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f12 = src_f[11][idx_b];
            } else {
                f12 = lodi_curr(14);
            }
        } else if (solid_zp) {
            const std::size_t nb = idx_b + z_stride;
            f12 = src_f[11][idx_b];
            if constexpr (kMovingWall) {
                f12 -= (Scalar{6} * kW[12]) * rho0 * (wux[nb] + wuz[nb]);
            }
        } else {
            if (!outlet_detail::eval_lodi_ghost_dir_3d(src_f, grid, y, z + 1, 12, rho0, k_relax, f12)) {
                return false;
            }
        }

        // Dir 14 = (-1, 0, +1) streams from (x + 1, y, z - 1); opposite is 13 = (+1, 0, -1).
        if (z == 0) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f14 = src_f[13][idx_b];
            } else {
                f14 = lodi_curr(12);
            }
        } else if (solid_zm) {
            const std::size_t nb = idx_b - z_stride;
            f14 = src_f[13][idx_b];
            if constexpr (kMovingWall) {
                f14 -= (Scalar{6} * kW[14]) * rho0 * (wux[nb] - wuz[nb]);
            }
        } else {
            if (!outlet_detail::eval_lodi_ghost_dir_3d(src_f, grid, y, z - 1, 14, rho0, k_relax, f14)) {
                return false;
            }
        }
        return true;
    }

    // Convective outflow (Lou et al. 2013): advect unknown incoming dirs 2, 8, 10, 12, 14.
    Scalar u_c = std::max(u_inlet, ux_b);
    u_c = std::clamp(u_c, Scalar{1e-3f}, Scalar{0.5f});
    const Scalar one_m_uc = Scalar{1} - u_c;
    const Scalar anchor = Scalar{3} * k_relax * (rho_b - rho0);

    auto advect_in = [&](int d) noexcept -> Scalar {
        const Scalar fb = src_f[d][idx_b];
        const Scalar fm = has_m ? src_f[d][idx_m] : fb;
        return one_m_uc * fb + u_c * fm - anchor * kW[d];
    };
    f2 = advect_in(2);
    f8 = advect_in(8);
    f10 = advect_in(10);
    f12 = advect_in(12);
    f14 = advect_in(14);
    return true;
}

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
inline void east_outlet_fused_cell_3d(
    const PopArrays3D& src_f,
    PopArrays3D& dst_f,
    const CpuGrid3D& grid,
    std::ptrdiff_t z,
    std::ptrdiff_t y,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams3D& params,
    int& local_div) noexcept {
    const std::size_t x = grid.nx - 1;
    const std::size_t idx =
        (static_cast<std::size_t>(z) * grid.ny + static_cast<std::size_t>(y)) * grid.nx + x;
    if (grid.mask[idx] != 0) {
        return;
    }
    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18;
    if (!reconstruct_east_outlet_3d<kBC, kMovingWall>(
            src_f, grid, z, y, rho0, u_inlet, outlet, outlet_sigma,
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18)) {
        local_div = 1;
        return;
    }

    Scalar rho, jx, jy, jz;
    compute_macro_3d(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
        rho, jx, jy, jz);
    if (!std::isfinite(rho) || rho <= Scalar{0}) {
        local_div = 1;
        return;
    }
    const Scalar inv_rho = Scalar{1} / rho;
    const Scalar ux = jx * inv_rho;
    const Scalar uy = jy * inv_rho;
    const Scalar uz = jz * inv_rho;
    if (!std::isfinite(ux) || !std::isfinite(uy) || !std::isfinite(uz)) {
        local_div = 1;
        return;
    }

    collide_scalars_3d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
        rho, ux, uy, uz, x, params);
    dst_f[0][idx] = f0;
    dst_f[1][idx] = f1;
    dst_f[2][idx] = f2;
    dst_f[3][idx] = f3;
    dst_f[4][idx] = f4;
    dst_f[5][idx] = f5;
    dst_f[6][idx] = f6;
    dst_f[7][idx] = f7;
    dst_f[8][idx] = f8;
    dst_f[9][idx] = f9;
    dst_f[10][idx] = f10;
    dst_f[11][idx] = f11;
    dst_f[12][idx] = f12;
    dst_f[13][idx] = f13;
    dst_f[14][idx] = f14;
    dst_f[15][idx] = f15;
    dst_f[16][idx] = f16;
    dst_f[17][idx] = f17;
    dst_f[18][idx] = f18;
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void east_outlet_epilogue_cell_3d(
    const PopArrays3D& src_f,
    PopArrays3D& dst_f,
    CpuGrid3D& grid,
    std::ptrdiff_t z,
    std::ptrdiff_t y,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    int& local_div) noexcept {
    const std::size_t x = grid.nx - 1;
    const std::size_t idx =
        (static_cast<std::size_t>(z) * grid.ny + static_cast<std::size_t>(y)) * grid.nx + x;
    if (grid.mask[idx] != 0) {
        return;
    }
    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18;
    if (!reconstruct_east_outlet_3d<kBC, kMovingWall>(
            src_f, grid, z, y, rho0, u_inlet, outlet, outlet_sigma,
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18)) {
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
    dst_f[9][idx] = f9;
    dst_f[10][idx] = f10;
    dst_f[11][idx] = f11;
    dst_f[12][idx] = f12;
    dst_f[13][idx] = f13;
    dst_f[14][idx] = f14;
    dst_f[15][idx] = f15;
    dst_f[16][idx] = f16;
    dst_f[17][idx] = f17;
    dst_f[18][idx] = f18;

    Scalar rho, jx, jy, jz;
    compute_macro_3d(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
        rho, jx, jy, jz);
    if (!std::isfinite(rho) || rho <= Scalar{0}) {
        grid.rho[idx] = rho;
        grid.ux[idx] = Scalar{0};
        grid.uy[idx] = Scalar{0};
        grid.uz[idx] = Scalar{0};
        local_div = 1;
        return;
    }
    const Scalar inv_rho = Scalar{1} / rho;
    const Scalar ux = jx * inv_rho;
    const Scalar uy = jy * inv_rho;
    const Scalar uz = jz * inv_rho;
    grid.rho[idx] = rho;
    grid.ux[idx] = ux;
    grid.uy[idx] = uy;
    grid.uz[idx] = uz;
    if (!std::isfinite(ux) || !std::isfinite(uy) || !std::isfinite(uz)) {
        local_div = 1;
    }
}

} // namespace aero_rl::cpu::d3q19
