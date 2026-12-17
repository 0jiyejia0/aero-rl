#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/d2q9/device_ops.cuh"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda {

inline constexpr std::size_t kCurvedStride2D = static_cast<std::size_t>(kQ - 1);

// Evaluate Bouzidi (2001) linear-interpolated incoming population f_{opp(dir_out)}(xf, t+1)
// from post-collision populations f_curr = f*(t) along fluid->solid link (xf, dir_out) with
// q in (0, 1]. Automatically degrades to half-way bounce-back (q = 0.5) if xff = xf - c_out
// lies out of bounds or inside a solid cell (1-cell narrow-gap safeguard).
template <bool kMovingWall>
__device__ inline Scalar bouzidi_incoming_pop_2d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    bool periodic,
    Scalar rho0,
    int nx,
    int ny,
    std::size_t n,
    std::size_t xf,
    int x,
    int y,
    int dir_out,
    Scalar q) {
    const int dir_in = kOpp[dir_out];
    const Scalar f_out_xf = f_curr[static_cast<std::size_t>(dir_out) * n + xf];

    Scalar ladd_base = 0.0f;
    if constexpr (kMovingWall) {
        int xs_x = x + kCx[dir_out];
        int xs_y = y + kCy[dir_out];
        if (periodic) {
            if (xs_x < 0) xs_x = nx - 1;
            else if (xs_x >= nx) xs_x = 0;
            if (xs_y < 0) xs_y = ny - 1;
            else if (xs_y >= ny) xs_y = 0;
        }
        const std::size_t xs =
            static_cast<std::size_t>(xs_y) * static_cast<std::size_t>(nx) +
            static_cast<std::size_t>(xs_x);
        const Scalar cu_in = static_cast<Scalar>(kCx[dir_in]) * wall_ux[xs] +
                             static_cast<Scalar>(kCy[dir_in]) * wall_uy[xs];
        ladd_base = (6.0f * kW[dir_in]) * rho0 * cu_in;
    }

    int ff_x = x - kCx[dir_out];
    int ff_y = y - kCy[dir_out];
    bool xff_valid = true;
    if (periodic) {
        if (ff_x < 0) ff_x = nx - 1;
        else if (ff_x >= nx) ff_x = 0;
        if (ff_y < 0) ff_y = ny - 1;
        else if (ff_y >= ny) ff_y = 0;
    } else if (ff_x < 0 || ff_x >= nx || ff_y < 0 || ff_y >= ny) {
        xff_valid = false;
    }

    std::size_t xff = 0;
    if (xff_valid) {
        xff = static_cast<std::size_t>(ff_y) * static_cast<std::size_t>(nx) +
              static_cast<std::size_t>(ff_x);
        if (mask[xff] != 0) {
            xff_valid = false;
        }
    }

    if (!xff_valid) {
        return f_out_xf + ladd_base;
    }
    if (q < 0.5f) {
        const Scalar two_q = 2.0f * q;
        return two_q * f_out_xf +
               (1.0f - two_q) * f_curr[static_cast<std::size_t>(dir_out) * n + xff] +
               ladd_base;
    }
    const Scalar inv_2q = 0.5f / q;
    return inv_2q * f_out_xf +
           (1.0f - inv_2q) * f_curr[static_cast<std::size_t>(dir_in) * n + xf] +
           inv_2q * ladd_base;
}

template <BoundaryCondition kBC, bool kMovingWall, int kDir>
__device__ inline Scalar pull_dir_curved_2d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ q_row,
    Scalar rho0,
    Scalar u_inlet,
    int nx,
    int ny,
    std::size_t n,
    int x,
    int y,
    std::size_t idx) {
    constexpr int dir_out = kOpp[kDir];
    const Scalar q = q_row[dir_out - 1];
    if (q > 0.0f) {
        constexpr bool kPeriodic = (kBC == BoundaryCondition::Periodic);
        return bouzidi_incoming_pop_2d<kMovingWall>(
            f_curr, mask, wall_ux, wall_uy, kPeriodic, rho0, nx, ny, n, idx, x, y, dir_out, q);
    }
    return pull_dir_2d<kBC, kMovingWall, kDir>(
        f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
}

template <BoundaryCondition kBC, bool kMovingWall>
__device__ inline void pull_and_bc_curved_2d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ q_row,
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
    f2 = pull_dir_curved_2d<kBC, kMovingWall, 2>(
        f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
    f4 = pull_dir_curved_2d<kBC, kMovingWall, 4>(
        f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);

    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip ||
         kBC == BoundaryCondition::ChannelNoSlip ||
         kBC == BoundaryCondition::ChannelMovingGround);
    if constexpr (kIsChannel) {
        if (x > 0) {
            f1 = pull_dir_curved_2d<kBC, kMovingWall, 1>(
                f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
            f5 = pull_dir_curved_2d<kBC, kMovingWall, 5>(
                f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
            f8 = pull_dir_curved_2d<kBC, kMovingWall, 8>(
                f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        }
        if (x < nx - 1) {
            f3 = pull_dir_curved_2d<kBC, kMovingWall, 3>(
                f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
            f6 = pull_dir_curved_2d<kBC, kMovingWall, 6>(
                f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
            f7 = pull_dir_curved_2d<kBC, kMovingWall, 7>(
                f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        }
        if (x == 0) {
            apply_west_inlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, u_inlet);
        } else if (x == nx - 1) {
            apply_east_outlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho0);
        }
    } else {
        f1 = pull_dir_curved_2d<kBC, kMovingWall, 1>(
            f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        f3 = pull_dir_curved_2d<kBC, kMovingWall, 3>(
            f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        f5 = pull_dir_curved_2d<kBC, kMovingWall, 5>(
            f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        f6 = pull_dir_curved_2d<kBC, kMovingWall, 6>(
            f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        f7 = pull_dir_curved_2d<kBC, kMovingWall, 7>(
            f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        f8 = pull_dir_curved_2d<kBC, kMovingWall, 8>(
            f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
    }
}

} // namespace aero_rl::cuda
