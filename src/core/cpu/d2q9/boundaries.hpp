#pragma once

#include <cstddef>
#include <cstdint>

#include "core/cpu/d2q9/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

// Compile-time specialized 2D pull for direction kDir on arbitrary (including outer boundary) cells.
template <BoundaryCondition kBC, bool kMovingWall, int kDir>
inline Scalar pull_dir_2d(
    const PopArrays2D& src_f,
    const std::uint8_t* mask,
    const Scalar* wall_ux,
    const Scalar* wall_uy,
    Scalar rho0,
    Scalar u_inlet,
    std::ptrdiff_t nx,
    std::ptrdiff_t ny,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::size_t dst) noexcept {
    constexpr int cx = kCx[kDir];
    constexpr int cy = kCy[kDir];
    constexpr int opp = kOpp[kDir];

    std::ptrdiff_t sx = x - cx;
    std::ptrdiff_t sy = y - cy;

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
            return src_f[opp][dst];
        }
    } else {
        // Channel modes: caller skips out-of-bounds x pulls and reconstructs via Zou-He.
        if constexpr (cy != 0) {
            const bool oob_y = (cy == 1) ? (sy < 0) : (sy >= ny);
            if (oob_y) {
                if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                    return src_f[opp][dst];
                } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround && cy == 1) {
                    // Moving ground at y = 0 with u_ground = (u_inlet, 0): Ladd bounce-back.
                    Scalar f_val = src_f[opp][dst];
                    if constexpr (cx != 0) {
                        f_val += (Scalar{6} * kW[kDir]) * rho0 * (static_cast<Scalar>(cx) * u_inlet);
                    }
                    return f_val;
                } else {
                    const auto slip_src = static_cast<std::size_t>(y * nx + sx);
                    return (mask[slip_src] != 0) ? src_f[opp][dst] : src_f[kFlipY[kDir]][slip_src];
                }
            }
        }
    }

    const auto src = static_cast<std::size_t>(sy * nx + sx);
    if (mask[src] != 0) {
        Scalar f_val = src_f[opp][dst];
        if constexpr (kMovingWall) {
            Scalar cu_w = Scalar{0};
            if constexpr (cx != 0) {
                cu_w += static_cast<Scalar>(cx) * wall_ux[src];
            }
            if constexpr (cy != 0) {
                cu_w += static_cast<Scalar>(cy) * wall_uy[src];
            }
            f_val += (Scalar{6} * kW[kDir]) * rho0 * cu_w;
        }
        return f_val;
    }
    return src_f[kDir][src];
}

// Inline Zou-He velocity inlet (x = 0: u_x = u_inlet, u_y = 0) in local scalars.
inline void apply_west_inlet_2d(
    Scalar f0, Scalar& f1, Scalar f2, Scalar f3, Scalar f4,
    Scalar& f5, Scalar f6, Scalar f7, Scalar& f8, Scalar u_inlet) noexcept {
    const Scalar rho_w = (f0 + f2 + f4 + Scalar{2} * (f3 + f6 + f7)) / (Scalar{1} - u_inlet);
    const Scalar rho_u = rho_w * u_inlet;
    const Scalar half_diff = Scalar{0.5f} * (f2 - f4);
    f1 = f3 + (Scalar{2} / Scalar{3}) * rho_u;
    f5 = f7 - half_diff + (Scalar{1} / Scalar{6}) * rho_u;
    f8 = f6 + half_diff + (Scalar{1} / Scalar{6}) * rho_u;
}

// Inline Zou-He constant-pressure outlet (x = nx - 1: rho = rho0, u_y = 0) in local scalars.
inline void apply_east_outlet_2d(
    Scalar f0, Scalar f1, Scalar f2, Scalar& f3, Scalar f4,
    Scalar f5, Scalar& f6, Scalar& f7, Scalar f8, Scalar rho0) noexcept {
    const Scalar ux_out = Scalar{-1} + (f0 + f2 + f4 + Scalar{2} * (f1 + f5 + f8)) / rho0;
    const Scalar rho_u = rho0 * ux_out;
    const Scalar half_diff = Scalar{0.5f} * (f2 - f4);
    f3 = f1 - (Scalar{2} / Scalar{3}) * rho_u;
    f7 = f5 + half_diff - (Scalar{1} / Scalar{6}) * rho_u;
    f6 = f8 - half_diff - (Scalar{1} / Scalar{6}) * rho_u;
}

// General single-cell pull + inline Channel Zou-He reconstruction (used for boundary cells/rows).
template <BoundaryCondition kBC, bool kMovingWall>
inline void pull_and_bc_2d(
    const PopArrays2D& src_f,
    const std::uint8_t* mask,
    const Scalar* wall_ux,
    const Scalar* wall_uy,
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
    f2 = pull_dir_2d<kBC, kMovingWall, 2>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
    f4 = pull_dir_2d<kBC, kMovingWall, 4>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);

    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip ||
         kBC == BoundaryCondition::ChannelNoSlip ||
         kBC == BoundaryCondition::ChannelMovingGround);
    if constexpr (kIsChannel) {
        if (x == 0) {
            f3 = pull_dir_2d<kBC, kMovingWall, 3>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
            f6 = pull_dir_2d<kBC, kMovingWall, 6>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
            f7 = pull_dir_2d<kBC, kMovingWall, 7>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
            apply_west_inlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, u_inlet);
        } else if (x == nx - 1) {
            f1 = pull_dir_2d<kBC, kMovingWall, 1>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
            f5 = pull_dir_2d<kBC, kMovingWall, 5>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
            f8 = pull_dir_2d<kBC, kMovingWall, 8>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
            apply_east_outlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho0);
        } else {
            f1 = pull_dir_2d<kBC, kMovingWall, 1>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
            f3 = pull_dir_2d<kBC, kMovingWall, 3>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
            f5 = pull_dir_2d<kBC, kMovingWall, 5>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
            f6 = pull_dir_2d<kBC, kMovingWall, 6>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
            f7 = pull_dir_2d<kBC, kMovingWall, 7>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
            f8 = pull_dir_2d<kBC, kMovingWall, 8>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
        }
    } else {
        f1 = pull_dir_2d<kBC, kMovingWall, 1>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
        f3 = pull_dir_2d<kBC, kMovingWall, 3>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
        f5 = pull_dir_2d<kBC, kMovingWall, 5>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
        f6 = pull_dir_2d<kBC, kMovingWall, 6>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
        f7 = pull_dir_2d<kBC, kMovingWall, 7>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
        f8 = pull_dir_2d<kBC, kMovingWall, 8>(src_f, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, x, y, idx);
    }
}

// Interior obstacle-aware pull helper for 1 <= x <= nx - 2, 1 <= y <= ny - 2 (no outer-BC checks).
template <bool kMovingWall, int kDir>
inline Scalar pull_interior_solid_2d(
    const Scalar* src_dir,
    const Scalar* src_opp,
    const std::uint8_t* mask,
    const Scalar* wall_ux,
    const Scalar* wall_uy,
    Scalar rho0,
    std::size_t dst,
    std::size_t src) noexcept {
    if (mask[src] != 0) {
        Scalar f_val = src_opp[dst];
        if constexpr (kMovingWall) {
            constexpr int cx = kCx[kDir];
            constexpr int cy = kCy[kDir];
            Scalar cu_w = Scalar{0};
            if constexpr (cx != 0) {
                cu_w += static_cast<Scalar>(cx) * wall_ux[src];
            }
            if constexpr (cy != 0) {
                cu_w += static_cast<Scalar>(cy) * wall_uy[src];
            }
            f_val += (Scalar{6} * kW[kDir]) * rho0 * cu_w;
        }
        return f_val;
    }
    return src_dir[src];
}

} // namespace aero_rl::cpu
