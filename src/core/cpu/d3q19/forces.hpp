#pragma once

#include "core/cpu/d3q19/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu::d3q19 {

// Compute raw 3D hydrodynamic force (fx, fy, fz) on solid obstacle cells (mask != 0)
// via the half-way bounce-back momentum-exchange method. Sets diverged on non-finite sums.
[[nodiscard]] ForceResult compute_obstacle_forces(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
    bool& diverged) noexcept;

} // namespace aero_rl::cpu::d3q19
