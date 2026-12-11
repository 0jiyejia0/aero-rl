#pragma once

#include "core/cpu/d2q9/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

// Pull-stream populations from f_curr into f_next with half-way bounce-back on
// solid obstacles (mask != 0), optional Ladd moving-wall term, and outer boundary handling.
void stream_grid(
    CpuGrid& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity) noexcept;

// Apply Zou-He velocity inlet at x = 0 (u_x = u_inlet, u_y = 0) on f_next.
void apply_west_inlet(CpuGrid& grid, Scalar u_inlet) noexcept;

// Apply Zou-He constant-pressure outlet at x = nx - 1 (rho = rho0, u_y = 0) on f_next.
void apply_east_outlet(CpuGrid& grid, Scalar rho0) noexcept;

} // namespace aero_rl::cpu
