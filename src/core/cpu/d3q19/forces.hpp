#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "core/cpu/d3q19/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu::d3q19 {

// Accumulate half-way bounce-back momentum transfer across fluid->obstacle links for row (z, y):
//   From pre-collision  f(t+1): dF = c_k * (2 * f_opp(xf, t+1) + 6 * w_k * rho0 * (c_k . u_w(xs)))
//   From post-collision f*(t):  dF = c_k * (2 * f_k*(xf, t)    - 6 * w_k * rho0 * (c_k . u_w(xs)))
template <bool kMovingWall, bool kFromPostCollision>
inline void accumulate_row_force_3d(
    const PopArrays3D& f_buf,
    const CpuGrid3D& grid,
    bool periodic,
    Scalar rho0,
    std::ptrdiff_t z,
    std::ptrdiff_t y,
    double& fx,
    double& fy,
    double& fz) noexcept {
    const std::size_t row_id =
        static_cast<std::size_t>(z) * grid.ny + static_cast<std::size_t>(y);
    if (grid.row_near_solid[row_id] == 0) {
        return;
    }
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz = static_cast<std::ptrdiff_t>(grid.nz);
    const double rho0_d = static_cast<double>(rho0);

    for (std::ptrdiff_t x = 0; x < nx; ++x) {
        const auto cell = static_cast<std::size_t>((z * ny + y) * nx + x);
        if (grid.mask[cell] != 0) {
            continue;
        }
        for (int i = 1; i < kQ; ++i) {
            std::ptrdiff_t nb_x = x + kCx[i];
            std::ptrdiff_t nb_y = y + kCy[i];
            std::ptrdiff_t nb_z = z + kCz[i];
            if (periodic) {
                nb_x = (nb_x + nx) % nx;
                nb_y = (nb_y + ny) % ny;
                nb_z = (nb_z + nz) % nz;
            } else if (nb_x < 0 || nb_x >= nx || nb_y < 0 || nb_y >= ny ||
                       nb_z < 0 || nb_z >= nz) {
                continue;
            }
            const auto nb_cell = static_cast<std::size_t>((nb_z * ny + nb_y) * nx + nb_x);
            if (grid.mask[nb_cell] != 0) {
                const int pop_dir = kFromPostCollision ? i : kOpp[i];
                const double f_val = static_cast<double>(f_buf[pop_dir][cell]);
                double transfer = 2.0 * f_val;
                if constexpr (kMovingWall) {
                    const double cu_w =
                        static_cast<double>(kCx[i]) * static_cast<double>(grid.wall_ux[nb_cell]) +
                        static_cast<double>(kCy[i]) * static_cast<double>(grid.wall_uy[nb_cell]) +
                        static_cast<double>(kCz[i]) * static_cast<double>(grid.wall_uz[nb_cell]);
                    const double ladd = 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
                    if constexpr (kFromPostCollision) {
                        transfer -= ladd;
                    } else {
                        transfer += ladd;
                    }
                }
                fx += static_cast<double>(kCx[i]) * transfer;
                fy += static_cast<double>(kCy[i]) * transfer;
                fz += static_cast<double>(kCz[i]) * transfer;
            }
        }
    }
}

// Compute raw 3D hydrodynamic force (fx, fy, fz) on solid obstacle cells (mask != 0)
// via the half-way bounce-back momentum-exchange method (+ optional Ladd moving-wall correction).
[[nodiscard]] ForceResult compute_obstacle_forces(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool& diverged,
    bool from_post_collision = false) noexcept;

// Compute total 3D 6-DoF wrench (fx, fy, fz, mx, my, mz) about (ref_x, ref_y, ref_z)
// using exact half-way bounce-back wall midpoints x_w = x_f + 0.5 * c_i.
[[nodiscard]] WrenchResult compute_obstacle_wrench(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    double ref_z,
    bool& diverged) noexcept;

// Compute per-part 3D 6-DoF wrenches grouped by active uint8 mask label (1..255), sorted ascending.
[[nodiscard]] std::vector<BodyWrenchResult> compute_obstacle_body_wrenches(
    const CpuGrid3D& grid,
    const std::array<bool, 256>& present_body_ids,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    double ref_z,
    bool& diverged);

} // namespace aero_rl::cpu::d3q19
