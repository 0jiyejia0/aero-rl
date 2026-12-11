#pragma once

#include <cstddef>

#include "core/cuda/d3q19/buffers.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda::d3q19 {

// Pure C++-callable kernel launchers defined in kernels.cu, boundaries.cu, and reductions.cu.
void launch_init_equilibrium_3d(const CudaBuffers3D& buf, Scalar rho0, Scalar u_inlet);
void launch_apply_mask_3d(const CudaBuffers3D& buf, Scalar rho0);
void launch_collide_3d(const CudaBuffers3D& buf, Scalar omega_plus, Scalar omega_minus);
void launch_collide_sponge_3d(
    const CudaBuffers3D& buf,
    Scalar tau0,
    Scalar three_nu,
    Scalar omega_plus,
    Scalar omega_minus,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength);
void launch_collide_les_3d(
    const CudaBuffers3D& buf,
    Scalar tau0,
    Scalar three_nu,
    Scalar smag_coeff,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength);
void launch_stream_and_macro_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity);
void launch_channel_inlet_outlet_3d(const CudaBuffers3D& buf, Scalar u_inlet, Scalar rho0);
void launch_clear_wall_velocity_cells_3d(const CudaBuffers3D& buf, std::size_t count);
void launch_scatter_wall_velocity_cells_3d(const CudaBuffers3D& buf, std::size_t count);

void launch_momentum_exchange_forces_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity);
void launch_accumulate_force_welford_3d(const CudaBuffers3D& buf);
void launch_total_mass_3d(const CudaBuffers3D& buf);

} // namespace aero_rl::cuda::d3q19
