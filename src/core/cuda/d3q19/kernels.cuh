#pragma once

#include <cstddef>
#include <cstdint>

#include "core/cuda/d3q19/buffers.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda::d3q19 {

enum class CollisionMode : std::uint8_t {
    Laminar,
    Sponge,
    Les,
    RR,
};

struct CollideParams3D {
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

struct GradCollideParams3D {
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

// Pure C++-callable launchers defined in kernels.cu, fused_step.cu, boundaries.cu, reductions.cu.
void launch_init_equilibrium_3d(const CudaBuffers3D& buf, Scalar rho0, Scalar u_inlet);
void launch_apply_mask_3d(const CudaBuffers3D& buf, BoundaryCondition boundary, Scalar rho0);

// Prologue in-place collision on d_f_curr (transitions pre-collision -> post-collision).
void launch_prologue_collide_3d(
    const CudaBuffers3D& buf, CollisionMode mode, const CollideParams3D& params);

// Single-pass fused hot-loop step: Pull -> inline Hecht-Harting -> Macro/diverge -> Collide.
// Skips global d_rho/d_u writes on intermediate steps to minimize VRAM traffic (152 B/cell).
void launch_fused_pull_collide_3d(
    const CudaBuffers3D& buf,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams3D& params);

// Epilogue step: Pull -> inline Hecht-Harting -> write pre-collision d_f_next + global macros.
void launch_epilogue_pull_macro_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet);

void launch_clear_wall_velocity_cells_3d(const CudaBuffers3D& buf, std::size_t count);
void launch_scatter_wall_velocity_cells_3d(const CudaBuffers3D& buf, std::size_t count);

void launch_momentum_exchange_forces_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool from_post_collision = false);
void launch_momentum_exchange_wrench_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    double ref_z);
void launch_momentum_exchange_body_wrenches_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    double ref_z);
void launch_accumulate_force_welford_3d(const CudaBuffers3D& buf);
void launch_total_mass_3d(const CudaBuffers3D& buf);

// Sparse Bouzidi (2001) curved-boundary overwrite and Mei-Yu-Shyy (2002) force/wrench delta launchers.
void launch_curved_fused_pull_collide_3d(
    const CudaBuffers3D& buf,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams3D& params);
void launch_curved_epilogue_pull_macro_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet);
void launch_curved_force_delta_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool from_post_collision);
void launch_curved_wrench_delta_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    double ref_z);
void launch_curved_body_wrenches_delta_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    double ref_z);

// Sparse 3D east-outlet overwrite launchers (x = nx - 1: NSCBC & Convective).
void launch_east_outlet_fused_3d(
    const CudaBuffers3D& buf,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams3D& params);
void launch_east_outlet_epilogue_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma);

// Two-stage 3D velocity-gradient collision launcher (Vreman SGS and/or HRR, 0 local spill).
void launch_grad_collide_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar u_inlet,
    const GradCollideParams3D& params);

} // namespace aero_rl::cuda::d3q19
