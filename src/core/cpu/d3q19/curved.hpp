#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cpu/d3q19/boundaries.hpp"
#include "core/cpu/d3q19/collide.hpp"
#include "core/cpu/d3q19/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu::d3q19 {

inline constexpr std::size_t kCurvedStride3D = static_cast<std::size_t>(kQ - 1);

// Evaluate Bouzidi (2001) linear-interpolated incoming population f_{opp(dir_out)}(xf, t+1)
// from post-collision populations src_f = f*(t) along fluid->solid link (xf, dir_out) with q in (0, 1].
// Automatically degrades to half-way bounce-back (q = 0.5) if xff = xf - c_out is out of bounds or solid.
template <bool kMovingWall>
inline Scalar bouzidi_incoming_pop_3d(
    const PopArrays3D& src_f,
    const CpuGrid3D& grid,
    bool periodic,
    Scalar rho0,
    std::size_t xf,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::ptrdiff_t z,
    int dir_out,
    Scalar q) noexcept {
    const int dir_in = kOpp[dir_out];
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(grid.nz);

    const Scalar f_out_xf = src_f[dir_out][xf];

    Scalar ladd_base = Scalar{0};
    if constexpr (kMovingWall) {
        std::ptrdiff_t xs_x = x + kCx[dir_out];
        std::ptrdiff_t xs_y = y + kCy[dir_out];
        std::ptrdiff_t xs_z = z + kCz[dir_out];
        if (periodic) {
            xs_x = (xs_x + nx_s) % nx_s;
            xs_y = (xs_y + ny_s) % ny_s;
            xs_z = (xs_z + nz_s) % nz_s;
        }
        const auto xs = static_cast<std::size_t>((xs_z * ny_s + xs_y) * nx_s + xs_x);
        const Scalar cu_in = static_cast<Scalar>(kCx[dir_in]) * grid.wall_ux[xs] +
                             static_cast<Scalar>(kCy[dir_in]) * grid.wall_uy[xs] +
                             static_cast<Scalar>(kCz[dir_in]) * grid.wall_uz[xs];
        ladd_base = (Scalar{6} * kW[dir_in]) * rho0 * cu_in;
    }

    std::ptrdiff_t ff_x = x - kCx[dir_out];
    std::ptrdiff_t ff_y = y - kCy[dir_out];
    std::ptrdiff_t ff_z = z - kCz[dir_out];
    bool xff_valid = true;
    if (periodic) {
        ff_x = (ff_x + nx_s) % nx_s;
        ff_y = (ff_y + ny_s) % ny_s;
        ff_z = (ff_z + nz_s) % nz_s;
    } else if (ff_x < 0 || ff_x >= nx_s || ff_y < 0 || ff_y >= ny_s ||
               ff_z < 0 || ff_z >= nz_s) {
        xff_valid = false;
    }
    std::size_t xff = 0;
    if (xff_valid) {
        xff = static_cast<std::size_t>((ff_z * ny_s + ff_y) * nx_s + ff_x);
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
inline Scalar pull_dir_curved_3d(
    const PopArrays3D& src_f,
    const CpuGrid3D& grid,
    const Scalar* q_row,
    Scalar rho0,
    Scalar u_inlet,
    std::ptrdiff_t nx,
    std::ptrdiff_t ny,
    std::ptrdiff_t nz,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::ptrdiff_t z,
    std::size_t idx) noexcept {
    constexpr int dir_out = kOpp[kDir];
    const Scalar q = q_row[dir_out - 1];
    if (q > Scalar{0}) {
        constexpr bool kPeriodic = (kBC == BoundaryCondition::Periodic);
        return bouzidi_incoming_pop_3d<kMovingWall>(
            src_f, grid, kPeriodic, rho0, idx, x, y, z, dir_out, q);
    }
    const Scalar* wux = kMovingWall ? grid.wall_ux.data() : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy.data() : nullptr;
    const Scalar* wuz = kMovingWall ? grid.wall_uz.data() : nullptr;
    return pull_dir_3d<kBC, kMovingWall, kDir>(
        src_f, grid.mask.data(), wux, wuy, wuz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void pull_and_bc_curved_3d(
    const PopArrays3D& src_f,
    const CpuGrid3D& grid,
    const Scalar* q_row,
    Scalar rho0,
    Scalar u_inlet,
    std::ptrdiff_t nx,
    std::ptrdiff_t ny,
    std::ptrdiff_t nz,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::ptrdiff_t z,
    std::size_t idx,
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4, Scalar& f5, Scalar& f6,
    Scalar& f7, Scalar& f8, Scalar& f9, Scalar& f10, Scalar& f11, Scalar& f12,
    Scalar& f13, Scalar& f14, Scalar& f15, Scalar& f16, Scalar& f17, Scalar& f18) noexcept {
    f0 = src_f[0][idx];
    f3 = pull_dir_curved_3d<kBC, kMovingWall, 3>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f4 = pull_dir_curved_3d<kBC, kMovingWall, 4>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f5 = pull_dir_curved_3d<kBC, kMovingWall, 5>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f6 = pull_dir_curved_3d<kBC, kMovingWall, 6>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f15 = pull_dir_curved_3d<kBC, kMovingWall, 15>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f16 = pull_dir_curved_3d<kBC, kMovingWall, 16>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f17 = pull_dir_curved_3d<kBC, kMovingWall, 17>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f18 = pull_dir_curved_3d<kBC, kMovingWall, 18>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);

    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip ||
         kBC == BoundaryCondition::ChannelNoSlip ||
         kBC == BoundaryCondition::ChannelMovingGround);
    if constexpr (kIsChannel) {
        if (x == 0) {
            f2 = pull_dir_curved_3d<kBC, kMovingWall, 2>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f8 = pull_dir_curved_3d<kBC, kMovingWall, 8>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f10 = pull_dir_curved_3d<kBC, kMovingWall, 10>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f12 = pull_dir_curved_3d<kBC, kMovingWall, 12>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f14 = pull_dir_curved_3d<kBC, kMovingWall, 14>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            apply_west_inlet_3d(
                f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
                f11, f12, f13, f14, f15, f16, f17, f18, u_inlet);
        } else if (x == nx - 1) {
            f1 = pull_dir_curved_3d<kBC, kMovingWall, 1>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f7 = pull_dir_curved_3d<kBC, kMovingWall, 7>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f9 = pull_dir_curved_3d<kBC, kMovingWall, 9>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f11 = pull_dir_curved_3d<kBC, kMovingWall, 11>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f13 = pull_dir_curved_3d<kBC, kMovingWall, 13>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            apply_east_outlet_3d(
                f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
                f11, f12, f13, f14, f15, f16, f17, f18, rho0);
        } else {
            f1 = pull_dir_curved_3d<kBC, kMovingWall, 1>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f2 = pull_dir_curved_3d<kBC, kMovingWall, 2>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f7 = pull_dir_curved_3d<kBC, kMovingWall, 7>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f8 = pull_dir_curved_3d<kBC, kMovingWall, 8>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f9 = pull_dir_curved_3d<kBC, kMovingWall, 9>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f10 = pull_dir_curved_3d<kBC, kMovingWall, 10>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f11 = pull_dir_curved_3d<kBC, kMovingWall, 11>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f12 = pull_dir_curved_3d<kBC, kMovingWall, 12>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f13 = pull_dir_curved_3d<kBC, kMovingWall, 13>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f14 = pull_dir_curved_3d<kBC, kMovingWall, 14>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        }
    } else {
        f1 = pull_dir_curved_3d<kBC, kMovingWall, 1>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f2 = pull_dir_curved_3d<kBC, kMovingWall, 2>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f7 = pull_dir_curved_3d<kBC, kMovingWall, 7>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f8 = pull_dir_curved_3d<kBC, kMovingWall, 8>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f9 = pull_dir_curved_3d<kBC, kMovingWall, 9>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f10 = pull_dir_curved_3d<kBC, kMovingWall, 10>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f11 = pull_dir_curved_3d<kBC, kMovingWall, 11>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f12 = pull_dir_curved_3d<kBC, kMovingWall, 12>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f13 = pull_dir_curved_3d<kBC, kMovingWall, 13>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f14 = pull_dir_curved_3d<kBC, kMovingWall, 14>(src_f, grid, q_row, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    }
}

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
inline void curved_fused_cell_3d(
    const PopArrays3D& src_f,
    PopArrays3D& dst_f,
    const CpuGrid3D& grid,
    std::size_t m,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams3D& params,
    int& local_div) noexcept {
    const std::size_t idx = grid.curved_cells[m];
    const std::size_t plane = grid.nx * grid.ny;
    const auto z = static_cast<std::ptrdiff_t>(idx / plane);
    const std::size_t rem = idx - static_cast<std::size_t>(z) * plane;
    const auto y = static_cast<std::ptrdiff_t>(rem / grid.nx);
    const auto x = static_cast<std::ptrdiff_t>(rem - static_cast<std::size_t>(y) * grid.nx);
    const Scalar* q_row = grid.curved_q.data() + m * kCurvedStride3D;

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18;
    pull_and_bc_curved_3d<kBC, kMovingWall>(
        src_f, grid, q_row, rho0, u_inlet,
        static_cast<std::ptrdiff_t>(grid.nx),
        static_cast<std::ptrdiff_t>(grid.ny),
        static_cast<std::ptrdiff_t>(grid.nz),
        x, y, z, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);

    const Scalar face_sum = (f1 + f2) + (f3 + f4) + (f5 + f6);
    const Scalar edge_sum = ((f7 + f8) + (f9 + f10)) +
                            ((f11 + f12) + (f13 + f14)) +
                            ((f15 + f16) + (f17 + f18));
    const Scalar rho = f0 + (face_sum + edge_sum);
    if (!std::isfinite(rho) || rho <= Scalar{0}) {
        local_div = 1;
        return;
    }
    const Scalar inv_rho = Scalar{1} / rho;
    const Scalar ux = ((f1 - f2) + ((f7 - f8) + (f9 - f10)) + ((f11 - f12) + (f13 - f14))) * inv_rho;
    const Scalar uy = ((f3 - f4) + ((f7 - f8) - (f9 - f10)) + ((f15 - f16) + (f17 - f18))) * inv_rho;
    const Scalar uz = ((f5 - f6) + ((f11 - f12) - (f13 - f14)) + ((f15 - f16) - (f17 - f18))) * inv_rho;
    if (!std::isfinite(ux) || !std::isfinite(uy) || !std::isfinite(uz)) {
        local_div = 1;
        return;
    }

    collide_scalars_3d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
        f11, f12, f13, f14, f15, f16, f17, f18,
        rho, ux, uy, uz, static_cast<std::size_t>(x), params);
    dst_f[0][idx] = f0;   dst_f[1][idx] = f1;   dst_f[2][idx] = f2;
    dst_f[3][idx] = f3;   dst_f[4][idx] = f4;   dst_f[5][idx] = f5;
    dst_f[6][idx] = f6;   dst_f[7][idx] = f7;   dst_f[8][idx] = f8;
    dst_f[9][idx] = f9;   dst_f[10][idx] = f10; dst_f[11][idx] = f11;
    dst_f[12][idx] = f12; dst_f[13][idx] = f13; dst_f[14][idx] = f14;
    dst_f[15][idx] = f15; dst_f[16][idx] = f16; dst_f[17][idx] = f17;
    dst_f[18][idx] = f18;
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void curved_epilogue_cell_3d(
    const PopArrays3D& src_f,
    PopArrays3D& dst_f,
    CpuGrid3D& grid,
    std::size_t m,
    Scalar rho0,
    Scalar u_inlet,
    int& local_div) noexcept {
    const std::size_t idx = grid.curved_cells[m];
    const std::size_t plane = grid.nx * grid.ny;
    const auto z = static_cast<std::ptrdiff_t>(idx / plane);
    const std::size_t rem = idx - static_cast<std::size_t>(z) * plane;
    const auto y = static_cast<std::ptrdiff_t>(rem / grid.nx);
    const auto x = static_cast<std::ptrdiff_t>(rem - static_cast<std::size_t>(y) * grid.nx);
    const std::size_t base = m * kCurvedStride3D;
    const Scalar* q_row = grid.curved_q.data() + base;

    for (int i = 1; i < kQ; ++i) {
        if (q_row[i - 1] > Scalar{0}) {
            grid.curved_f_star_out[base + static_cast<std::size_t>(i - 1)] = src_f[i][idx];
        }
    }

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18;
    pull_and_bc_curved_3d<kBC, kMovingWall>(
        src_f, grid, q_row, rho0, u_inlet,
        static_cast<std::ptrdiff_t>(grid.nx),
        static_cast<std::ptrdiff_t>(grid.ny),
        static_cast<std::ptrdiff_t>(grid.nz),
        x, y, z, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);

    dst_f[0][idx] = f0;   dst_f[1][idx] = f1;   dst_f[2][idx] = f2;
    dst_f[3][idx] = f3;   dst_f[4][idx] = f4;   dst_f[5][idx] = f5;
    dst_f[6][idx] = f6;   dst_f[7][idx] = f7;   dst_f[8][idx] = f8;
    dst_f[9][idx] = f9;   dst_f[10][idx] = f10; dst_f[11][idx] = f11;
    dst_f[12][idx] = f12; dst_f[13][idx] = f13; dst_f[14][idx] = f14;
    dst_f[15][idx] = f15; dst_f[16][idx] = f16; dst_f[17][idx] = f17;
    dst_f[18][idx] = f18;

    const Scalar face_sum = (f1 + f2) + (f3 + f4) + (f5 + f6);
    const Scalar edge_sum = ((f7 + f8) + (f9 + f10)) +
                            ((f11 + f12) + (f13 + f14)) +
                            ((f15 + f16) + (f17 + f18));
    const Scalar rho = f0 + (face_sum + edge_sum);
    if (!std::isfinite(rho) || rho <= Scalar{0}) {
        grid.rho[idx] = rho;
        grid.ux[idx] = Scalar{0};
        grid.uy[idx] = Scalar{0};
        grid.uz[idx] = Scalar{0};
        local_div = 1;
        return;
    }
    const Scalar inv_rho = Scalar{1} / rho;
    const Scalar ux = ((f1 - f2) + ((f7 - f8) + (f9 - f10)) + ((f11 - f12) + (f13 - f14))) * inv_rho;
    const Scalar uy = ((f3 - f4) + ((f7 - f8) - (f9 - f10)) + ((f15 - f16) + (f17 - f18))) * inv_rho;
    const Scalar uz = ((f5 - f6) + ((f11 - f12) - (f13 - f14)) + ((f15 - f16) - (f17 - f18))) * inv_rho;
    grid.rho[idx] = rho;
    grid.ux[idx] = ux;
    grid.uy[idx] = uy;
    grid.uz[idx] = uz;
    if (!std::isfinite(ux) || !std::isfinite(uy) || !std::isfinite(uz)) {
        local_div = 1;
    }
}

template <bool kMovingWall, bool kFromPostCollision>
inline void accumulate_curved_force_delta_3d(
    const PopArrays3D& f_buf,
    const CpuGrid3D& grid,
    std::size_t m,
    bool periodic,
    Scalar rho0,
    double& fx,
    double& fy,
    double& fz) noexcept {
    const std::size_t xf = grid.curved_cells[m];
    const std::size_t plane = grid.nx * grid.ny;
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(grid.nz);
    const auto z = static_cast<std::ptrdiff_t>(xf / plane);
    const std::size_t rem = xf - static_cast<std::size_t>(z) * plane;
    const auto y = static_cast<std::ptrdiff_t>(rem / grid.nx);
    const auto x = static_cast<std::ptrdiff_t>(rem - static_cast<std::size_t>(y) * grid.nx);
    const std::size_t base = m * kCurvedStride3D;
    const Scalar* q_row = grid.curved_q.data() + base;
    const double rho0_d = static_cast<double>(rho0);

    for (int i = 1; i < kQ; ++i) {
        const Scalar q = q_row[i - 1];
        if (q <= Scalar{0}) {
            continue;
        }
        std::ptrdiff_t xs_x = x + kCx[i];
        std::ptrdiff_t xs_y = y + kCy[i];
        std::ptrdiff_t xs_z = z + kCz[i];
        if (periodic) {
            xs_x = (xs_x + nx_s) % nx_s;
            xs_y = (xs_y + ny_s) % ny_s;
            xs_z = (xs_z + nz_s) % nz_s;
        }
        const auto xs = static_cast<std::size_t>((xs_z * ny_s + xs_y) * nx_s + xs_x);

        const double cx_d = static_cast<double>(kCx[i]);
        const double cy_d = static_cast<double>(kCy[i]);
        const double cz_d = static_cast<double>(kCz[i]);
        double ladd = 0.0;
        if constexpr (kMovingWall) {
            const double cu_w = cx_d * static_cast<double>(grid.wall_ux[xs]) +
                                cy_d * static_cast<double>(grid.wall_uy[xs]) +
                                cz_d * static_cast<double>(grid.wall_uz[xs]);
            ladd = 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
        }

        double t_hw = 0.0;
        double t_bz = 0.0;
        if constexpr (kFromPostCollision) {
            const double f_out = static_cast<double>(f_buf[i][xf]);
            const double f_in = static_cast<double>(
                bouzidi_incoming_pop_3d<kMovingWall>(
                    f_buf, grid, periodic, rho0, xf, x, y, z, i, q));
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
        fz += cz_d * delta;
    }
}

template <bool kMovingWall>
inline void accumulate_curved_wrench_delta_3d(
    const PopArrays3D& f_buf,
    const CpuGrid3D& grid,
    std::size_t m,
    bool periodic,
    Scalar rho0,
    double ref_x,
    double ref_y,
    double ref_z,
    double& fx,
    double& fy,
    double& fz,
    double& mx,
    double& my,
    double& mz) noexcept {
    const std::size_t xf = grid.curved_cells[m];
    const std::size_t plane = grid.nx * grid.ny;
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(grid.nz);
    const auto z = static_cast<std::ptrdiff_t>(xf / plane);
    const std::size_t rem = xf - static_cast<std::size_t>(z) * plane;
    const auto y = static_cast<std::ptrdiff_t>(rem / grid.nx);
    const auto x = static_cast<std::ptrdiff_t>(rem - static_cast<std::size_t>(y) * grid.nx);
    const std::size_t base = m * kCurvedStride3D;
    const Scalar* q_row = grid.curved_q.data() + base;
    const double rho0_d = static_cast<double>(rho0);

    for (int i = 1; i < kQ; ++i) {
        const Scalar q = q_row[i - 1];
        if (q <= Scalar{0}) {
            continue;
        }
        std::ptrdiff_t xs_x = x + kCx[i];
        std::ptrdiff_t xs_y = y + kCy[i];
        std::ptrdiff_t xs_z = z + kCz[i];
        if (periodic) {
            xs_x = (xs_x + nx_s) % nx_s;
            xs_y = (xs_y + ny_s) % ny_s;
            xs_z = (xs_z + nz_s) % nz_s;
        }
        const auto xs = static_cast<std::size_t>((xs_z * ny_s + xs_y) * nx_s + xs_x);

        const double cx_d = static_cast<double>(kCx[i]);
        const double cy_d = static_cast<double>(kCy[i]);
        const double cz_d = static_cast<double>(kCz[i]);
        const double f_in = static_cast<double>(f_buf[kOpp[i]][xf]);
        const double f_out = static_cast<double>(
            grid.curved_f_star_out[base + static_cast<std::size_t>(i - 1)]);
        double t_hw = 2.0 * f_in;
        if constexpr (kMovingWall) {
            const double cu_w = cx_d * static_cast<double>(grid.wall_ux[xs]) +
                                cy_d * static_cast<double>(grid.wall_uy[xs]) +
                                cz_d * static_cast<double>(grid.wall_uz[xs]);
            t_hw += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
        }
        const double t_bz = f_out + f_in;
        const double q_d = static_cast<double>(q);

        const double dfx_hw = cx_d * t_hw, dfy_hw = cy_d * t_hw, dfz_hw = cz_d * t_hw;
        const double rx_hw = (static_cast<double>(x) + 0.5 * cx_d) - ref_x;
        const double ry_hw = (static_cast<double>(y) + 0.5 * cy_d) - ref_y;
        const double rz_hw = (static_cast<double>(z) + 0.5 * cz_d) - ref_z;

        const double dfx_bz = cx_d * t_bz, dfy_bz = cy_d * t_bz, dfz_bz = cz_d * t_bz;
        const double rx_bz = (static_cast<double>(x) + q_d * cx_d) - ref_x;
        const double ry_bz = (static_cast<double>(y) + q_d * cy_d) - ref_y;
        const double rz_bz = (static_cast<double>(z) + q_d * cz_d) - ref_z;

        fx += dfx_bz - dfx_hw;
        fy += dfy_bz - dfy_hw;
        fz += dfz_bz - dfz_hw;
        mx += (ry_bz * dfz_bz - rz_bz * dfy_bz) - (ry_hw * dfz_hw - rz_hw * dfy_hw);
        my += (rz_bz * dfx_bz - rx_bz * dfz_bz) - (rz_hw * dfx_hw - rx_hw * dfz_hw);
        mz += (rx_bz * dfy_bz - ry_bz * dfx_bz) - (rx_hw * dfy_hw - ry_hw * dfx_hw);
    }
}

template <bool kMovingWall>
inline void accumulate_curved_body_wrench_delta_3d(
    const PopArrays3D& f_buf,
    const CpuGrid3D& grid,
    std::size_t m,
    bool periodic,
    Scalar rho0,
    double ref_x,
    double ref_y,
    double ref_z,
    std::array<std::array<double, 6>, 256>& local_w) noexcept {
    const std::size_t xf = grid.curved_cells[m];
    const std::size_t plane = grid.nx * grid.ny;
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(grid.nz);
    const auto z = static_cast<std::ptrdiff_t>(xf / plane);
    const std::size_t rem = xf - static_cast<std::size_t>(z) * plane;
    const auto y = static_cast<std::ptrdiff_t>(rem / grid.nx);
    const auto x = static_cast<std::ptrdiff_t>(rem - static_cast<std::size_t>(y) * grid.nx);
    const std::size_t base = m * kCurvedStride3D;
    const Scalar* q_row = grid.curved_q.data() + base;
    const double rho0_d = static_cast<double>(rho0);

    for (int i = 1; i < kQ; ++i) {
        const Scalar q = q_row[i - 1];
        if (q <= Scalar{0}) {
            continue;
        }
        std::ptrdiff_t xs_x = x + kCx[i];
        std::ptrdiff_t xs_y = y + kCy[i];
        std::ptrdiff_t xs_z = z + kCz[i];
        if (periodic) {
            xs_x = (xs_x + nx_s) % nx_s;
            xs_y = (xs_y + ny_s) % ny_s;
            xs_z = (xs_z + nz_s) % nz_s;
        }
        const auto xs = static_cast<std::size_t>((xs_z * ny_s + xs_y) * nx_s + xs_x);
        const std::uint8_t bid = grid.mask[xs];

        const double cx_d = static_cast<double>(kCx[i]);
        const double cy_d = static_cast<double>(kCy[i]);
        const double cz_d = static_cast<double>(kCz[i]);
        const double f_in = static_cast<double>(f_buf[kOpp[i]][xf]);
        const double f_out = static_cast<double>(
            grid.curved_f_star_out[base + static_cast<std::size_t>(i - 1)]);
        double t_hw = 2.0 * f_in;
        if constexpr (kMovingWall) {
            const double cu_w = cx_d * static_cast<double>(grid.wall_ux[xs]) +
                                cy_d * static_cast<double>(grid.wall_uy[xs]) +
                                cz_d * static_cast<double>(grid.wall_uz[xs]);
            t_hw += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
        }
        const double t_bz = f_out + f_in;
        const double q_d = static_cast<double>(q);

        const double dfx_hw = cx_d * t_hw, dfy_hw = cy_d * t_hw, dfz_hw = cz_d * t_hw;
        const double rx_hw = (static_cast<double>(x) + 0.5 * cx_d) - ref_x;
        const double ry_hw = (static_cast<double>(y) + 0.5 * cy_d) - ref_y;
        const double rz_hw = (static_cast<double>(z) + 0.5 * cz_d) - ref_z;

        const double dfx_bz = cx_d * t_bz, dfy_bz = cy_d * t_bz, dfz_bz = cz_d * t_bz;
        const double rx_bz = (static_cast<double>(x) + q_d * cx_d) - ref_x;
        const double ry_bz = (static_cast<double>(y) + q_d * cy_d) - ref_y;
        const double rz_bz = (static_cast<double>(z) + q_d * cz_d) - ref_z;

        auto& bin = local_w[bid];
        bin[0] += dfx_bz - dfx_hw;
        bin[1] += dfy_bz - dfy_hw;
        bin[2] += dfz_bz - dfz_hw;
        bin[3] += (ry_bz * dfz_bz - rz_bz * dfy_bz) - (ry_hw * dfz_hw - rz_hw * dfy_hw);
        bin[4] += (rz_bz * dfx_bz - rx_bz * dfz_bz) - (rz_hw * dfx_hw - rx_hw * dfz_hw);
        bin[5] += (rx_bz * dfy_bz - ry_bz * dfx_bz) - (rx_hw * dfy_hw - ry_hw * dfx_hw);
    }
}

} // namespace aero_rl::cpu::d3q19
