#pragma once

#include <cstddef>

#include "core/cuda/d2q9/buffers.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda {

// Pure C++-callable kernel launchers defined in kernels.cu, boundaries.cu, and reductions.cu.
void launch_init_equilibrium(const CudaBuffers& buf, Scalar rho0, Scalar u_inlet);
void launch_apply_mask(const CudaBuffers& buf, Scalar rho0);
void launch_collide(const CudaBuffers& buf, Scalar omega_plus, Scalar omega_minus);
void launch_collide_sponge(
    const CudaBuffers& buf,
    Scalar tau0,
    Scalar three_nu,
    Scalar omega_plus,
    Scalar omega_minus,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength);
void launch_collide_les(
    const CudaBuffers& buf,
    Scalar tau0,
    Scalar three_nu,
    Scalar smag_coeff,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength);
void launch_stream_and_macro(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity);
void launch_channel_inlet_outlet(const CudaBuffers& buf, Scalar u_inlet, Scalar rho0);
void launch_clear_wall_velocity_cells(const CudaBuffers& buf, std::size_t count);
void launch_scatter_wall_velocity_cells(const CudaBuffers& buf, std::size_t count);

void launch_momentum_exchange_forces(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity);
void launch_accumulate_force_welford(const CudaBuffers& buf);
void launch_total_mass(const CudaBuffers& buf);

} // namespace aero_rl::cuda
