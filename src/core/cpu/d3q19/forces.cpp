#include "core/cpu/d3q19/forces.hpp"

#include <cmath>
#include <cstddef>

namespace aero_rl::cpu::d3q19 {

namespace {

// Accumulate momentum-exchange force across fluid->obstacle links for one fluid cell:
//   Stationary: dF = c_k * (2 * f_opp(xf, t+1))
//   Moving/jet: dF = c_k * (2 * f_opp(xf, t+1) + 6 * w_k * rho0 * (c_k . u_w(xs)))
template <bool kMovingWall>
void accumulate_cell_force(
    const CpuGrid3D& grid,
    Scalar rho0,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::ptrdiff_t z,
    std::size_t cell,
    bool periodic,
    double& fx,
    double& fy,
    double& fz) noexcept {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz = static_cast<std::ptrdiff_t>(grid.nz);
    const double rho0_d = static_cast<double>(rho0);

    for (int i = 1; i < kQ; ++i) {
        std::ptrdiff_t nb_x = x + kCx[i];
        std::ptrdiff_t nb_y = y + kCy[i];
        std::ptrdiff_t nb_z = z + kCz[i];
        if (periodic) {
            nb_x = (nb_x + nx) % nx;
            nb_y = (nb_y + ny) % ny;
            nb_z = (nb_z + nz) % nz;
        } else if (nb_x < 0 || nb_x >= nx || nb_y < 0 || nb_y >= ny || nb_z < 0 || nb_z >= nz) {
            continue;
        }
        const auto nb_cell = static_cast<std::size_t>((nb_z * ny + nb_y) * nx + nb_x);
        if (grid.mask[nb_cell] != 0) {
            const double f_bounce = static_cast<double>(grid.f_curr[kOpp[i]][cell]);
            double transfer = 2.0 * f_bounce;
            if constexpr (kMovingWall) {
                const double cu_w =
                    static_cast<double>(kCx[i]) * static_cast<double>(grid.wall_ux[nb_cell]) +
                    static_cast<double>(kCy[i]) * static_cast<double>(grid.wall_uy[nb_cell]) +
                    static_cast<double>(kCz[i]) * static_cast<double>(grid.wall_uz[nb_cell]);
                transfer += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
            }
            fx += static_cast<double>(kCx[i]) * transfer;
            fy += static_cast<double>(kCy[i]) * transfer;
            fz += static_cast<double>(kCz[i]) * transfer;
        }
    }
}

template <bool kMovingWall>
ForceResult compute_obstacle_forces_impl(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool& diverged) noexcept {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz = static_cast<std::ptrdiff_t>(grid.nz);
    const bool periodic = (boundary == BoundaryCondition::Periodic);

    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+ : fx, fy, fz) schedule(static)
#endif
    for (std::ptrdiff_t z = 0; z < nz; ++z) {
        for (std::ptrdiff_t y = 0; y < ny; ++y) {
            for (std::ptrdiff_t x = 0; x < nx; ++x) {
                const auto cell = static_cast<std::size_t>((z * ny + y) * nx + x);
                if (grid.mask[cell] == 0) {
                    accumulate_cell_force<kMovingWall>(
                        grid, rho0, x, y, z, cell, periodic, fx, fy, fz);
                }
            }
        }
    }

    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) {
        diverged = true;
        return ForceResult{0.0, 0.0, 0.0};
    }
    return ForceResult{fx, fy, fz};
}

} // namespace

ForceResult compute_obstacle_forces(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool& diverged) noexcept {
    if (has_wall_velocity) {
        return compute_obstacle_forces_impl<true>(grid, boundary, rho0, diverged);
    }
    return compute_obstacle_forces_impl<false>(grid, boundary, rho0, diverged);
}

} // namespace aero_rl::cpu::d3q19
