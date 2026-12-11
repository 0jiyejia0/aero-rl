#pragma once

#include "core/cpu/d2q9/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

// Compute hydrodynamic force on solid obstacle cells (mask != 0) via the momentum-exchange method
// (with optional Ladd moving-wall correction when has_wall_velocity is true).
[[nodiscard]] ForceResult compute_obstacle_forces(
    const CpuGrid& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool& diverged) noexcept;

} // namespace aero_rl::cpu
