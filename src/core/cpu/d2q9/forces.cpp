#include "core/cpu/d2q9/forces.hpp"

#include <cmath>
#include <cstddef>

#include "core/cpu/omp_utils.hpp"

namespace aero_rl::cpu {

namespace {

template <bool kMovingWall, bool kFromPostCollision>
ForceResult compute_obstacle_forces_impl(
    const CpuGridSlice& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool& diverged,
    bool use_omp) noexcept {
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    [[maybe_unused]] const int n_threads =
        use_omp ? choose_omp_threads(grid.num_cells, grid.ny, /*is_3d=*/false) : 1;

    double fx = 0.0;
    double fy = 0.0;

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) if (n_threads > 1) reduction(+ : fx, fy) schedule(static)
#endif
    for (std::ptrdiff_t y = 0; y < ny; ++y) {
        accumulate_row_force_2d<kMovingWall, kFromPostCollision>(
            *grid.f_curr, grid, periodic, rho0, y, fx, fy);
    }

    if (!std::isfinite(fx) || !std::isfinite(fy)) {
        diverged = true;
        return ForceResult{0.0, 0.0};
    }
    return ForceResult{fx, fy};
}

} // namespace

ForceResult compute_obstacle_forces(
    const CpuGridSlice& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool& diverged,
    bool from_post_collision,
    bool use_omp) noexcept {
    if (from_post_collision) {
        return has_wall_velocity
            ? compute_obstacle_forces_impl<true, true>(grid, boundary, rho0, diverged, use_omp)
            : compute_obstacle_forces_impl<false, true>(grid, boundary, rho0, diverged, use_omp);
    }
    return has_wall_velocity
        ? compute_obstacle_forces_impl<true, false>(grid, boundary, rho0, diverged, use_omp)
        : compute_obstacle_forces_impl<false, false>(grid, boundary, rho0, diverged, use_omp);
}

} // namespace aero_rl::cpu
