#pragma once

#include <cstddef>
#include <cstdint>

#include "core/cuda/d2q9/batched_buffers.hpp"
#include "core/cuda/d2q9/kernels.cuh"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda {

// Batched initialization, mask update, snapshot restore, and wall-velocity launchers.
void launch_batched_init_equilibrium(
    const BatchedCudaBuffers& buf,
    Scalar rho0,
    Scalar u_inlet,
    bool use_active_mask);

void launch_batched_apply_mask_broadcast(
    const BatchedCudaBuffers& buf, BoundaryCondition boundary, Scalar rho0);
void launch_batched_apply_masks_all(
    const BatchedCudaBuffers& buf, BoundaryCondition boundary, Scalar rho0);
void launch_batched_apply_mask_single_env(
    const BatchedCudaBuffers& buf, std::size_t env_id, BoundaryCondition boundary, Scalar rho0);

void launch_batched_restore_snapshot_masked(
    const BatchedCudaBuffers& buf, std::size_t snapshot_id, bool snap_has_wall);

void launch_batched_clear_wall_velocities(
    const BatchedCudaBuffers& buf, bool use_active_mask);
void launch_batched_scatter_wall_velocities(
    const BatchedCudaBuffers& buf, std::size_t count_per_env);

// Batched single-pass fused stepping launchers (dim3 grid(blocks_per_env, b_count)).
// Supports L2-cache-aware batch chunking over [b_offset, b_offset + b_count) with explicit
// population buffer pointers so independent chunks remain L2-resident across multi-step loops.
void launch_batched_prologue_collide(
    const BatchedCudaBuffers& buf,
    Scalar* f_curr,
    CollisionMode mode,
    const CollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count);

void launch_batched_fused_pull_collide(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count);

void launch_batched_epilogue_pull_macro(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    bool use_active_mask,
    bool copy_inactive,
    std::size_t b_offset,
    std::size_t b_count);

// Batched force reduction, device-side Welford update, and total-mass reduction launchers.
void launch_batched_momentum_exchange_forces(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool from_post_collision,
    std::size_t b_offset,
    std::size_t b_count);

void launch_batched_accumulate_force_welford(
    const BatchedCudaBuffers& buf, std::size_t b_offset, std::size_t b_count);
void launch_batched_total_mass(const BatchedCudaBuffers& buf);

// Batched sparse Bouzidi (2001) curved boundary overwrite, force delta, and snapshot helpers.
void launch_batched_curved_fused_pull_collide(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count);

void launch_batched_curved_epilogue_pull_macro(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count);

void launch_batched_curved_force_delta(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool from_post_collision,
    std::size_t b_offset,
    std::size_t b_count);

void launch_batched_restore_curved_snapshot_masked(
    const BatchedCudaBuffers& buf,
    std::size_t snapshot_id,
    bool snap_curved_f_star_valid);

void launch_batched_clear_curved_valid_masked(const BatchedCudaBuffers& buf);

// Batched sparse east-outlet overwrite (NSCBC / Convective) and velocity-gradient Vreman/HRR launchers.
void launch_batched_east_outlet_fused(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count);

void launch_batched_east_outlet_epilogue(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count);

void launch_batched_grad_collide(
    const BatchedCudaBuffers& buf,
    Scalar* f_curr,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar u_inlet,
    const GradCollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count);

} // namespace aero_rl::cuda
