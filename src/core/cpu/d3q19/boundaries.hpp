#pragma once

#include "core/cpu/d3q19/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu::d3q19 {

// Pull-stream populations from f_curr into f_next with half-way bounce-back on
// solid obstacles (mask != 0), optional Ladd moving-wall term, and outer boundary handling.
void stream_grid(
    CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity) noexcept;

// Apply Hecht-Harting 3D Zou-He velocity inlet at x = 0 (u_x = u_inlet, u_y = 0, u_z = 0).
void apply_west_inlet(CpuGrid3D& grid, Scalar u_inlet) noexcept;

// Apply Hecht-Harting 3D Zou-He constant-pressure outlet at x = nx - 1 (rho = rho0, u_y = u_z = 0).
void apply_east_outlet(CpuGrid3D& grid, Scalar rho0) noexcept;

} // namespace aero_rl::cpu::d3q19
