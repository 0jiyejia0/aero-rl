#pragma once

#include "core/cpu/d2q9/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

// Compute hydrodynamic force on solid obstacle cells (mask != 0) via the momentum-exchange method.
// Accumulates in double precision and updates `diverged` if any non-finite force is detected.
[[nodiscard]] ForceResult compute_obstacle_forces(
    const CpuGrid& grid,
    BoundaryCondition boundary,
    bool& diverged) noexcept;

} // namespace aero_rl::cpu
