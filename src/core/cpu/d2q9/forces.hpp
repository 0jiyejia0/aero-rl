#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "core/cpu/d2q9/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

// Accumulate half-way bounce-back momentum transfer across fluid->obstacle links for one row y:
//   From pre-collision  f(t+1): dF = c_k * (2 * f_opp(xf, t+1) + 6 * w_k * rho0 * (c_k . u_w(xs)))
//   From post-collision f*(t):  dF = c_k * (2 * f_k*(xf, t)    - 6 * w_k * rho0 * (c_k . u_w(xs)))
template <bool kMovingWall, bool kFromPostCollision>
inline void accumulate_row_force_2d(
    const PopArrays2D& f_buf,
    const CpuGridSlice& grid,
    bool periodic,
    Scalar rho0,
    std::ptrdiff_t y,
    double& fx,
    double& fy) noexcept {
    if (grid.row_near_solid[static_cast<std::size_t>(y)] == 0) {
        return;
    }
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const double rho0_d = static_cast<double>(rho0);

    for (std::ptrdiff_t x = 0; x < nx; ++x) {
        const auto cell = static_cast<std::size_t>(y * nx + x);
        if (grid.mask[cell] != 0) {
            continue;
        }
        for (int i = 1; i < kQ; ++i) {
            std::ptrdiff_t nb_x = x + kCx[i];
            std::ptrdiff_t nb_y = y + kCy[i];
            if (periodic) {
                nb_x = (nb_x + nx) % nx;
                nb_y = (nb_y + ny) % ny;
            } else if (nb_x < 0 || nb_x >= nx || nb_y < 0 || nb_y >= ny) {
                continue;
            }
            const auto nb_cell = static_cast<std::size_t>(nb_y * nx + nb_x);
            if (grid.mask[nb_cell] != 0) {
                const int pop_dir = kFromPostCollision ? i : kOpp[i];
                const double f_val = static_cast<double>(f_buf[pop_dir][cell]);
                double transfer = 2.0 * f_val;
                if constexpr (kMovingWall) {
                    const double cu_w =
                        static_cast<double>(kCx[i]) * static_cast<double>(grid.wall_ux[nb_cell]) +
                        static_cast<double>(kCy[i]) * static_cast<double>(grid.wall_uy[nb_cell]);
                    const double ladd = 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
                    if constexpr (kFromPostCollision) {
                        transfer -= ladd;
                    } else {
                        transfer += ladd;
                    }
                }
                fx += static_cast<double>(kCx[i]) * transfer;
                fy += static_cast<double>(kCy[i]) * transfer;
            }
        }
    }
}

// Compute hydrodynamic force on solid obstacle cells (mask != 0) via the momentum-exchange method
// (with optional Ladd moving-wall correction when has_wall_velocity is true).
[[nodiscard]] ForceResult compute_obstacle_forces(
    const CpuGridSlice& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool& diverged,
    bool from_post_collision = false,
    bool use_omp = true) noexcept;

// Compute total 2D wrench (fx, fy, mz; fz = mx = my = 0) about (ref_x, ref_y) using half-way
// bounce-back wall midpoints x_w = x_f + 0.5 * c_i.
[[nodiscard]] WrenchResult compute_obstacle_wrench(
    const CpuGridSlice& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    bool& diverged,
    bool use_omp = true) noexcept;

// Compute per-part 2D wrenches grouped by active uint8 mask label (1..255), sorted ascending.
[[nodiscard]] std::vector<BodyWrenchResult> compute_obstacle_body_wrenches(
    const CpuGridSlice& grid,
    const std::array<bool, 256>& present_body_ids,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    bool& diverged,
    bool use_omp = true);

} // namespace aero_rl::cpu
