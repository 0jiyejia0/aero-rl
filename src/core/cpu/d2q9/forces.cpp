#include "core/cpu/d2q9/forces.hpp"

#include <cmath>
#include <cstddef>

namespace aero_rl::cpu {

namespace {

// Half-way bounce-back momentum transfer from fluid to solid across each fluid->obstacle link:
//   Stationary: dF = c_k * (2 * f_opp(xf, t+1))
//   Moving/jet: dF = c_k * (2 * f_opp(xf, t+1) + 6 * w_k * rho0 * (c_k . u_w(xs)))
template <bool kMovingWall>
ForceResult compute_obstacle_forces_impl(
    const CpuGrid& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool& diverged) noexcept {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    const double rho0_d = static_cast<double>(rho0);

    double fx = 0.0;
    double fy = 0.0;

#ifdef _OPENMP
#pragma omp parallel for reduction(+ : fx, fy) schedule(static)
#endif
    for (std::ptrdiff_t y = 0; y < ny; ++y) {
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
                    const double f_bounce = static_cast<double>(grid.f_curr[kOpp[i]][cell]);
                    double transfer = 2.0 * f_bounce;
                    if constexpr (kMovingWall) {
                        const double cu_w =
                            static_cast<double>(kCx[i]) * static_cast<double>(grid.wall_ux[nb_cell]) +
                            static_cast<double>(kCy[i]) * static_cast<double>(grid.wall_uy[nb_cell]);
                        transfer += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
                    }
                    fx += static_cast<double>(kCx[i]) * transfer;
                    fy += static_cast<double>(kCy[i]) * transfer;
                }
            }
        }
    }

    if (!std::isfinite(fx) || !std::isfinite(fy)) {
        diverged = true;
        return ForceResult{0.0, 0.0};
    }
    return ForceResult{fx, fy};
}

} // namespace

ForceResult compute_obstacle_forces(
    const CpuGrid& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool& diverged) noexcept {
    if (has_wall_velocity) {
        return compute_obstacle_forces_impl<true>(grid, boundary, rho0, diverged);
    }
    return compute_obstacle_forces_impl<false>(grid, boundary, rho0, diverged);
}

} // namespace aero_rl::cpu
