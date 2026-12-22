#pragma once

#include <cstddef>

#include "core/cpu/d2q9/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

// Parameters for the two-stage velocity-gradient collision path (Vreman SGS and/or HRR).
// Kept separate from CollideParams so existing single-pass fused kernels remain untouched.
struct GradCollideParams2D {
    Scalar tau0 = Scalar{1};
    Scalar three_nu = Scalar{0};
    Scalar wp = Scalar{1};
    Scalar wm = Scalar{1};
    Scalar smag_coeff = Scalar{0};
    Scalar vreman_cv = Scalar{0};      // 2.5 * C_s^2 (Vreman 2004)
    Scalar hrr_sigma = Scalar{0.98f};  // HRR blending weight in [0, 1]
    Scalar trt_magic = Scalar{0.25f};
    std::size_t sponge_x0 = 0;
    Scalar sponge_inv_w = Scalar{0};
    Scalar sponge_strength = Scalar{0};
    CollisionModel collision = CollisionModel::TRT;
    bool use_vreman = false;
};

// Execute n_steps (>= 1) using two-stage race-free stepping:
//   Stage 1: collide f_curr in-place using read-only time-t velocity gradients (Vreman / HRR).
//   Stage 2: pull + outer BC + optional Bouzidi + optional custom east outlet -> f_next & rho/u.
// Preserves exact pre-collision + macro invariants every step (step(1)*N == step(N)).
void run_grad_steps_2d(
    CpuGridSlice grid,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const GradCollideParams2D& params,
    std::size_t n_steps,
    std::size_t& step_count,
    bool& diverged,
    bool use_omp = true) noexcept;

[[nodiscard]] ForceStats run_grad_step_and_sample_2d(
    CpuGridSlice grid,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const GradCollideParams2D& params,
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride,
    std::size_t& step_count,
    bool& diverged,
    bool use_omp = true) noexcept;

} // namespace aero_rl::cpu
