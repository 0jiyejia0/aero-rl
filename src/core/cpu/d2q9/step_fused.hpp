#pragma once

#include <cstddef>

#include "core/cpu/d2q9/collide.hpp"
#include "core/cpu/d2q9/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

// Execute n_steps (>= 1) using Prologue -> single-pass fused Pull-BC-Macro-Collide -> Epilogue
// inside one persistent OpenMP parallel region (1 barrier/step when use_omp is true).
// Updates step_count and diverged.
void run_fused_steps_2d(
    CpuGridSlice grid,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams& params,
    std::size_t n_steps,
    std::size_t& step_count,
    bool& diverged,
    bool use_omp = true) noexcept;

// Execute total_steps and aggregate obstacle forces every sample_stride steps over the trailing
// sample_window inside a single persistent OpenMP region without breaking kernel fusion.
[[nodiscard]] ForceStats run_fused_step_and_sample_2d(
    CpuGridSlice grid,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams& params,
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride,
    std::size_t& step_count,
    bool& diverged,
    bool use_omp = true) noexcept;

} // namespace aero_rl::cpu
