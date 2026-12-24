#pragma once

#include <cstddef>
#include <cstdint>

#include "core/cuda/d2q9/buffers.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda {

enum class CollisionMode : std::uint8_t {
    Laminar,
    Sponge,
    Les,
    RR,
};

struct CollideParams {
    Scalar tau0 = 1.0f;
    Scalar three_nu = 0.0f;
    Scalar wp = 1.0f;
    Scalar wm = 1.0f;
    Scalar smag_coeff = 0.0f;
    Scalar trt_magic = 0.25f;
    int sponge_x0 = 0;
    Scalar sponge_inv_w = 0.0f;
    Scalar sponge_strength = 0.0f;
    bool is_trt = true;
};

struct GradCollideParams {
    Scalar tau0 = 1.0f;
    Scalar three_nu = 0.0f;
    Scalar wp = 1.0f;
    Scalar wm = 1.0f;
    Scalar smag_coeff = 0.0f;
    Scalar vreman_cv = 0.0f;
    Scalar hrr_sigma = 0.98f;
    Scalar trt_magic = 0.25f;
    int sponge_x0 = 0;
    Scalar sponge_inv_w = 0.0f;
    Scalar sponge_strength = 0.0f;
    CollisionModel collision = CollisionModel::TRT;
    bool is_trt = true;
    bool use_vreman = false;
};

// Pure C++-callable kernel launchers defined in kernels.cu, fused_step.cu, boundaries.cu, reductions.cu.
void launch_init_equilibrium(const CudaBuffers& buf, Scalar rho0, Scalar u_inlet);
void launch_apply_mask(const CudaBuffers& buf, BoundaryCondition boundary, Scalar rho0);

// Prologue in-place collision on d_f_curr (transitions pre-collision -> post-collision).
void launch_prologue_collide(const CudaBuffers& buf, CollisionMode mode, const CollideParams& params);

// Single-pass fused hot-loop step: Pull -> inline Zou-He -> Macro/diverge -> Collide -> write d_f_next.
// Skips writing global d_rho/d_ux/d_uy on intermediate steps to minimize VRAM traffic.
void launch_fused_pull_collide(
    const CudaBuffers& buf,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams& params);

// Epilogue step: Pull -> inline Zou-He -> write pre-collision d_f_next + global d_rho/d_ux/d_uy.
void launch_epilogue_pull_macro(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet);

void launch_clear_wall_velocity_cells(const CudaBuffers& buf, std::size_t count);
void launch_scatter_wall_velocity_cells(const CudaBuffers& buf, std::size_t count);

void launch_momentum_exchange_forces(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool from_post_collision = false);
void launch_momentum_exchange_wrench(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y);
void launch_momentum_exchange_body_wrenches(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y);
void launch_accumulate_force_welford(const CudaBuffers& buf);
void launch_total_mass(const CudaBuffers& buf);

// Sparse Bouzidi (2001) curved-boundary overwrite and Mei-Yu-Shyy (2002) force/wrench delta launchers.
void launch_curved_fused_pull_collide(
    const CudaBuffers& buf,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams& params);
void launch_curved_epilogue_pull_macro(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet);
void launch_curved_force_delta(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool from_post_collision);
void launch_curved_wrench_delta(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y);
void launch_curved_body_wrenches_delta(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y);

// Sparse non-reflecting (NSCBC) and convective east-outlet overwrite launchers (x = nx - 1).
void launch_east_outlet_fused(
    const CudaBuffers& buf,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams& params);
void launch_east_outlet_epilogue(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma);

// Two-stage velocity-gradient collision launcher (Vreman SGS and/or HRR, zero extra global memory).
void launch_grad_collide(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar u_inlet,
    const GradCollideParams& params);

} // namespace aero_rl::cuda
