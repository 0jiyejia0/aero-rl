#include "core/cpu/d3q19/forces.hpp"

#include <cmath>
#include <cstddef>

namespace aero_rl::cpu::d3q19 {

namespace {

// Accumulate momentum-exchange force across fluid->obstacle links for one fluid cell:
//   dF = c_i * (f_i*(xf, t-1) + f_opp(xf, t)) = 2 * c_i * f_opp(xf, t).
void accumulate_cell_force(
    const CpuGrid3D& grid,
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
            fx += 2.0 * static_cast<double>(kCx[i]) * f_bounce;
            fy += 2.0 * static_cast<double>(kCy[i]) * f_bounce;
            fz += 2.0 * static_cast<double>(kCz[i]) * f_bounce;
        }
    }
}

} // namespace

ForceResult compute_obstacle_forces(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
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
                    accumulate_cell_force(grid, x, y, z, cell, periodic, fx, fy, fz);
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

} // namespace aero_rl::cpu::d3q19
