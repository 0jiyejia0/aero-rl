#include "core/cpu/d2q9/forces.hpp"

#include <cmath>
#include <cstddef>

namespace aero_rl::cpu {

ForceResult compute_obstacle_forces(
    const CpuGrid& grid,
    BoundaryCondition boundary,
    bool& diverged) noexcept {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const bool periodic = (boundary == BoundaryCondition::Periodic);

    double fx = 0.0;
    double fy = 0.0;

    // Half-way bounce-back on a stationary solid wall sets f_opp(xf, t) = f_i*(xf, t-1).
    // Momentum transferred from fluid to solid across each fluid->obstacle link is therefore:
    //   dF = c_i * (f_i*(xf, t-1) + f_opp(xf, t)) = 2 * c_i * f_opp(xf, t).
    // Only mask != 0 obstacle neighbors are counted (outer domain walls are excluded).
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
                    fx += 2.0 * static_cast<double>(kCx[i]) * f_bounce;
                    fy += 2.0 * static_cast<double>(kCy[i]) * f_bounce;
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

} // namespace aero_rl::cpu
