#include "core/cpu/d3q19/forces.hpp"

#include <cmath>
#include <cstddef>

#include "core/cpu/omp_utils.hpp"

namespace aero_rl::cpu::d3q19 {

namespace {

template <bool kMovingWall, bool kFromPostCollision>
ForceResult compute_obstacle_forces_impl(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool& diverged) noexcept {
    const std::size_t ny = grid.ny;
    const std::size_t n_rows = ny * grid.nz;
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    [[maybe_unused]] const int n_threads =
        choose_omp_threads(grid.num_cells, n_rows, /*is_3d=*/true);

    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) if (n_threads > 1) reduction(+ : fx, fy, fz) schedule(static)
#endif
    for (std::size_t r = 0; r < n_rows; ++r) {
        const auto z = static_cast<std::ptrdiff_t>(r / ny);
        const auto y = static_cast<std::ptrdiff_t>(r - static_cast<std::size_t>(z) * ny);
        accumulate_row_force_3d<kMovingWall, kFromPostCollision>(
            grid.f_curr, grid, periodic, rho0, z, y, fx, fy, fz);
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
    bool& diverged,
    bool from_post_collision) noexcept {
    if (from_post_collision) {
        return has_wall_velocity
            ? compute_obstacle_forces_impl<true, true>(grid, boundary, rho0, diverged)
            : compute_obstacle_forces_impl<false, true>(grid, boundary, rho0, diverged);
    }
    return has_wall_velocity
        ? compute_obstacle_forces_impl<true, false>(grid, boundary, rho0, diverged)
        : compute_obstacle_forces_impl<false, false>(grid, boundary, rho0, diverged);
}

} // namespace aero_rl::cpu::d3q19
