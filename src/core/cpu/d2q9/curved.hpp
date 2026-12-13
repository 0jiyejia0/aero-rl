#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cpu/d2q9/boundaries.hpp"
#include "core/cpu/d2q9/collide.hpp"
#include "core/cpu/d2q9/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

inline constexpr std::size_t kCurvedStride2D = static_cast<std::size_t>(kQ - 1);

// Evaluate Bouzidi (2001) linear-interpolated incoming population f_{opp(dir_out)}(xf, t+1)
// from post-collision populations src_f = f*(t) along fluid->solid link (xf, dir_out) with q in (0, 1].
// Automatically degrades to half-way bounce-back (q = 0.5) if the second fluid neighbor xff = xf - c_out
// lies out of domain bounds or inside a solid cell (e.g., 1-cell narrow gap).
template <bool kMovingWall>
inline Scalar bouzidi_incoming_pop_2d(
    const PopArrays2D& src_f,
    const CpuGridSlice& grid,
    bool periodic,
    Scalar rho0,
    std::size_t xf,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    int dir_out,
    Scalar q) noexcept {
    const int dir_in = kOpp[dir_out];
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);

    const Scalar f_out_xf = src_f[dir_out][xf];

    // Optional Ladd moving-wall momentum jump along incoming velocity c_{dir_in} = -c_{dir_out}.
    Scalar ladd_base = Scalar{0};
    if constexpr (kMovingWall) {
        std::ptrdiff_t xs_x = x + kCx[dir_out];
        std::ptrdiff_t xs_y = y + kCy[dir_out];
        if (periodic) {
            xs_x = (xs_x + nx_s) % nx_s;
            xs_y = (xs_y + ny_s) % ny_s;
        }
        const auto xs = static_cast<std::size_t>(xs_y * nx_s + xs_x);
        const Scalar cu_in = static_cast<Scalar>(kCx[dir_in]) * grid.wall_ux[xs] +
                             static_cast<Scalar>(kCy[dir_in]) * grid.wall_uy[xs];
        ladd_base = (Scalar{6} * kW[dir_in]) * rho0 * cu_in;
    }

    // Locate second fluid neighbor xff = xf - c_{dir_out} = xf + c_{dir_in}.
    std::ptrdiff_t ff_x = x - kCx[dir_out];
    std::ptrdiff_t ff_y = y - kCy[dir_out];
    bool xff_valid = true;
    if (periodic) {
        ff_x = (ff_x + nx_s) % nx_s;
        ff_y = (ff_y + ny_s) % ny_s;
    } else if (ff_x < 0 || ff_x >= nx_s || ff_y < 0 || ff_y >= ny_s) {
        xff_valid = false;
    }
    std::size_t xff = 0;
    if (xff_valid) {
        xff = static_cast<std::size_t>(ff_y * nx_s + ff_x);
        if (grid.mask[xff] != 0) {
            xff_valid = false;
        }
    }

    if (!xff_valid) {
        return f_out_xf + ladd_base;
    }
    if (q < Scalar{0.5f}) {
        const Scalar two_q = Scalar{2} * q;
        return two_q * f_out_xf + (Scalar{1} - two_q) * src_f[dir_out][xff] + ladd_base;
    }
    const Scalar inv_2q = Scalar{0.5f} / q;
    return inv_2q * f_out_xf + (Scalar{1} - inv_2q) * src_f[dir_in][xf] + inv_2q * ladd_base;
}

template <BoundaryCondition kBC, bool kMovingWall, int kDir>
inline Scalar pull_dir_curved_2d(
    const PopArrays2D& src_f,
    const CpuGridSlice& grid,
    const Scalar* q_row,
    Scalar rho0,
    Scalar u_inlet,
    std::ptrdiff_t nx,
    std::ptrdiff_t ny,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::size_t idx) noexcept {
    constexpr int dir_out = kOpp[kDir];
    const Scalar q = q_row[dir_out - 1];
    if (q > Scalar{0}) {
        constexpr bool kPeriodic = (kBC == BoundaryCondition::Periodic);
        return bouzidi_incoming_pop_2d<kMovingWall>(
            src_f, grid, kPeriodic, rho0, idx, x, y, dir_out, q);
    }
    const Scalar* wux = kMovingWall ? grid.wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy : nullptr;
    return pull_dir_2d<kBC, kMovingWall, kDir>(
        src_f, grid.mask, wux, wuy, rho0, u_inlet, nx, ny, x, y, idx);
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void pull_and_bc_curved_2d(
    const PopArrays2D& src_f,
    const CpuGridSlice& grid,
    const Scalar* q_row,
    Scalar rho0,
    Scalar u_inlet,
    std::ptrdiff_t nx,
    std::ptrdiff_t ny,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::size_t idx,
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4,
    Scalar& f5, Scalar& f6, Scalar& f7, Scalar& f8) noexcept {
    f0 = src_f[0][idx];
    f2 = pull_dir_curved_2d<kBC, kMovingWall, 2>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
    f4 = pull_dir_curved_2d<kBC, kMovingWall, 4>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);

    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip ||
         kBC == BoundaryCondition::ChannelNoSlip ||
         kBC == BoundaryCondition::ChannelMovingGround);
    if constexpr (kIsChannel) {
        if (x == 0) {
            f3 = pull_dir_curved_2d<kBC, kMovingWall, 3>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
            f6 = pull_dir_curved_2d<kBC, kMovingWall, 6>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
            f7 = pull_dir_curved_2d<kBC, kMovingWall, 7>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
            apply_west_inlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, u_inlet);
        } else if (x == nx - 1) {
            f1 = pull_dir_curved_2d<kBC, kMovingWall, 1>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
            f5 = pull_dir_curved_2d<kBC, kMovingWall, 5>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
            f8 = pull_dir_curved_2d<kBC, kMovingWall, 8>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
            apply_east_outlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho0);
        } else {
            f1 = pull_dir_curved_2d<kBC, kMovingWall, 1>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
            f3 = pull_dir_curved_2d<kBC, kMovingWall, 3>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
            f5 = pull_dir_curved_2d<kBC, kMovingWall, 5>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
            f6 = pull_dir_curved_2d<kBC, kMovingWall, 6>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
            f7 = pull_dir_curved_2d<kBC, kMovingWall, 7>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
            f8 = pull_dir_curved_2d<kBC, kMovingWall, 8>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
        }
    } else {
        f1 = pull_dir_curved_2d<kBC, kMovingWall, 1>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
        f3 = pull_dir_curved_2d<kBC, kMovingWall, 3>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
        f5 = pull_dir_curved_2d<kBC, kMovingWall, 5>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
        f6 = pull_dir_curved_2d<kBC, kMovingWall, 6>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
        f7 = pull_dir_curved_2d<kBC, kMovingWall, 7>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
        f8 = pull_dir_curved_2d<kBC, kMovingWall, 8>(src_f, grid, q_row, rho0, u_inlet, nx, ny, x, y, idx);
    }
}

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
inline void curved_fused_cell_2d(
    const PopArrays2D& src_f,
    PopArrays2D& dst_f,
    const CpuGridSlice& grid,
    std::size_t m,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams& params,
    int& local_div) noexcept {
    const std::size_t idx = grid.curved_cells[m];
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto x = static_cast<std::ptrdiff_t>(idx % grid.nx);
    const auto y = static_cast<std::ptrdiff_t>(idx / grid.nx);
    const Scalar* q_row = grid.curved_q + m * kCurvedStride2D;

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    pull_and_bc_curved_2d<kBC, kMovingWall>(
        src_f, grid, q_row, rho0, u_inlet, nx_s, ny_s, x, y, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8);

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

    collide_scalars_2d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, rho, ux, uy, static_cast<std::size_t>(x), params);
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
inline void curved_epilogue_cell_2d(
    const PopArrays2D& src_f,
    PopArrays2D& dst_f,
    const CpuGridSlice& grid,
    std::size_t m,
    Scalar rho0,
    Scalar u_inlet,
    int& local_div) noexcept {
    const std::size_t idx = grid.curved_cells[m];
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto x = static_cast<std::ptrdiff_t>(idx % grid.nx);
    const auto y = static_cast<std::ptrdiff_t>(idx / grid.nx);
    const std::size_t base = m * kCurvedStride2D;
    const Scalar* q_row = grid.curved_q + base;

    // Cache post-collision outgoing f_i*(xf, t) for exact Mei-Yu-Shyy force/wrench queries.
    for (int i = 1; i < kQ; ++i) {
        if (q_row[i - 1] > Scalar{0}) {
            grid.curved_f_star_out[base + static_cast<std::size_t>(i - 1)] = src_f[i][idx];
        }
    }

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    pull_and_bc_curved_2d<kBC, kMovingWall>(
        src_f, grid, q_row, rho0, u_inlet, nx_s, ny_s, x, y, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8);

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

// Sparse Mei-Yu-Shyy (2002) force delta for curved cell m: replaces bulk half-way transfer
// with exact dF_i = c_i * (f_i*(xf, t) + f_opp(xf, t+1)).
template <bool kMovingWall, bool kFromPostCollision>
inline void accumulate_curved_force_delta_2d(
    const PopArrays2D& f_buf,
    const CpuGridSlice& grid,
    std::size_t m,
    bool periodic,
    Scalar rho0,
    double& fx,
    double& fy) noexcept {
    const std::size_t xf = grid.curved_cells[m];
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto x = static_cast<std::ptrdiff_t>(xf % grid.nx);
    const auto y = static_cast<std::ptrdiff_t>(xf / grid.nx);
    const std::size_t base = m * kCurvedStride2D;
    const Scalar* q_row = grid.curved_q + base;
    const double rho0_d = static_cast<double>(rho0);

    for (int i = 1; i < kQ; ++i) {
        const Scalar q = q_row[i - 1];
        if (q <= Scalar{0}) {
            continue;
        }
        std::ptrdiff_t xs_x = x + kCx[i];
        std::ptrdiff_t xs_y = y + kCy[i];
        if (periodic) {
            xs_x = (xs_x + nx_s) % nx_s;
            xs_y = (xs_y + ny_s) % ny_s;
        }
        const auto xs = static_cast<std::size_t>(xs_y * nx_s + xs_x);

        const double cx_d = static_cast<double>(kCx[i]);
        const double cy_d = static_cast<double>(kCy[i]);
        double ladd = 0.0;
        if constexpr (kMovingWall) {
            const double cu_w = cx_d * static_cast<double>(grid.wall_ux[xs]) +
                                cy_d * static_cast<double>(grid.wall_uy[xs]);
            ladd = 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
        }

        double t_hw = 0.0;
        double t_bz = 0.0;
        if constexpr (kFromPostCollision) {
            const double f_out = static_cast<double>(f_buf[i][xf]);
            const double f_in = static_cast<double>(
                bouzidi_incoming_pop_2d<kMovingWall>(f_buf, grid, periodic, rho0, xf, x, y, i, q));
            t_hw = 2.0 * f_out - ladd;
            t_bz = f_out + f_in;
        } else {
            const double f_in = static_cast<double>(f_buf[kOpp[i]][xf]);
            const double f_out = static_cast<double>(
                grid.curved_f_star_out[base + static_cast<std::size_t>(i - 1)]);
            t_hw = 2.0 * f_in + ladd;
            t_bz = f_out + f_in;
        }
        const double delta = t_bz - t_hw;
        fx += cx_d * delta;
        fy += cy_d * delta;
    }
}

// Sparse Mei-Yu-Shyy wrench delta for curved cell m with exact wall intersection x_w = x_f + q * c_i.
template <bool kMovingWall>
inline void accumulate_curved_wrench_delta_2d(
    const PopArrays2D& f_buf,
    const CpuGridSlice& grid,
    std::size_t m,
    bool periodic,
    Scalar rho0,
    double ref_x,
    double ref_y,
    double& fx,
    double& fy,
    double& mz) noexcept {
    const std::size_t xf = grid.curved_cells[m];
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto x = static_cast<std::ptrdiff_t>(xf % grid.nx);
    const auto y = static_cast<std::ptrdiff_t>(xf / grid.nx);
    const std::size_t base = m * kCurvedStride2D;
    const Scalar* q_row = grid.curved_q + base;
    const double rho0_d = static_cast<double>(rho0);

    for (int i = 1; i < kQ; ++i) {
        const Scalar q = q_row[i - 1];
        if (q <= Scalar{0}) {
            continue;
        }
        std::ptrdiff_t xs_x = x + kCx[i];
        std::ptrdiff_t xs_y = y + kCy[i];
        if (periodic) {
            xs_x = (xs_x + nx_s) % nx_s;
            xs_y = (xs_y + ny_s) % ny_s;
        }
        const auto xs = static_cast<std::size_t>(xs_y * nx_s + xs_x);

        const double cx_d = static_cast<double>(kCx[i]);
        const double cy_d = static_cast<double>(kCy[i]);
        const double f_in = static_cast<double>(f_buf[kOpp[i]][xf]);
        const double f_out = static_cast<double>(
            grid.curved_f_star_out[base + static_cast<std::size_t>(i - 1)]);
        double t_hw = 2.0 * f_in;
        if constexpr (kMovingWall) {
            const double cu_w = cx_d * static_cast<double>(grid.wall_ux[xs]) +
                                cy_d * static_cast<double>(grid.wall_uy[xs]);
            t_hw += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
        }
        const double t_bz = f_out + f_in;
        const double q_d = static_cast<double>(q);

        const double dfx_hw = cx_d * t_hw;
        const double dfy_hw = cy_d * t_hw;
        const double rx_hw = (static_cast<double>(x) + 0.5 * cx_d) - ref_x;
        const double ry_hw = (static_cast<double>(y) + 0.5 * cy_d) - ref_y;

        const double dfx_bz = cx_d * t_bz;
        const double dfy_bz = cy_d * t_bz;
        const double rx_bz = (static_cast<double>(x) + q_d * cx_d) - ref_x;
        const double ry_bz = (static_cast<double>(y) + q_d * cy_d) - ref_y;

        fx += dfx_bz - dfx_hw;
        fy += dfy_bz - dfy_hw;
        mz += (rx_bz * dfy_bz - ry_bz * dfx_bz) - (rx_hw * dfy_hw - ry_hw * dfx_hw);
    }
}

template <bool kMovingWall>
inline void accumulate_curved_body_wrench_delta_2d(
    const PopArrays2D& f_buf,
    const CpuGridSlice& grid,
    std::size_t m,
    bool periodic,
    Scalar rho0,
    double ref_x,
    double ref_y,
    std::array<std::array<double, 3>, 256>& local_w) noexcept {
    const std::size_t xf = grid.curved_cells[m];
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto x = static_cast<std::ptrdiff_t>(xf % grid.nx);
    const auto y = static_cast<std::ptrdiff_t>(xf / grid.nx);
    const std::size_t base = m * kCurvedStride2D;
    const Scalar* q_row = grid.curved_q + base;
    const double rho0_d = static_cast<double>(rho0);

    for (int i = 1; i < kQ; ++i) {
        const Scalar q = q_row[i - 1];
        if (q <= Scalar{0}) {
            continue;
        }
        std::ptrdiff_t xs_x = x + kCx[i];
        std::ptrdiff_t xs_y = y + kCy[i];
        if (periodic) {
            xs_x = (xs_x + nx_s) % nx_s;
            xs_y = (xs_y + ny_s) % ny_s;
        }
        const auto xs = static_cast<std::size_t>(xs_y * nx_s + xs_x);
        const std::uint8_t bid = grid.mask[xs];

        const double cx_d = static_cast<double>(kCx[i]);
        const double cy_d = static_cast<double>(kCy[i]);
        const double f_in = static_cast<double>(f_buf[kOpp[i]][xf]);
        const double f_out = static_cast<double>(
            grid.curved_f_star_out[base + static_cast<std::size_t>(i - 1)]);
        double t_hw = 2.0 * f_in;
        if constexpr (kMovingWall) {
            const double cu_w = cx_d * static_cast<double>(grid.wall_ux[xs]) +
                                cy_d * static_cast<double>(grid.wall_uy[xs]);
            t_hw += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
        }
        const double t_bz = f_out + f_in;
        const double q_d = static_cast<double>(q);

        const double dfx_hw = cx_d * t_hw;
        const double dfy_hw = cy_d * t_hw;
        const double rx_hw = (static_cast<double>(x) + 0.5 * cx_d) - ref_x;
        const double ry_hw = (static_cast<double>(y) + 0.5 * cy_d) - ref_y;

        const double dfx_bz = cx_d * t_bz;
        const double dfy_bz = cy_d * t_bz;
        const double rx_bz = (static_cast<double>(x) + q_d * cx_d) - ref_x;
        const double ry_bz = (static_cast<double>(y) + q_d * cy_d) - ref_y;

        auto& bin = local_w[bid];
        bin[0] += dfx_bz - dfx_hw;
        bin[1] += dfy_bz - dfy_hw;
        bin[2] += (rx_bz * dfy_bz - ry_bz * dfx_bz) - (rx_hw * dfy_hw - ry_hw * dfx_hw);
    }
}

} // namespace aero_rl::cpu
