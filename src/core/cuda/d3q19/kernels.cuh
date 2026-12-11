#pragma once

#include "core/cuda/d3q19/buffers.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda::d3q19 {

// Pure C++-callable kernel launchers defined in kernels.cu, boundaries.cu, and reductions.cu.
void launch_init_equilibrium_3d(const CudaBuffers3D& buf, Scalar rho0, Scalar u_inlet);
void launch_apply_mask_3d(const CudaBuffers3D& buf, Scalar rho0);
void launch_collide_3d(const CudaBuffers3D& buf, Scalar omega_plus, Scalar omega_minus);
void launch_collide_les_3d(
    const CudaBuffers3D& buf,
    Scalar tau0,
    Scalar three_nu,
    Scalar smag_coeff,
    Scalar trt_magic,
    bool is_trt);
void launch_stream_and_macro_3d(const CudaBuffers3D& buf, BoundaryCondition boundary, Scalar rho0);
void launch_channel_inlet_outlet_3d(const CudaBuffers3D& buf, Scalar u_inlet, Scalar rho0);

void launch_momentum_exchange_forces_3d(const CudaBuffers3D& buf, BoundaryCondition boundary);
void launch_accumulate_force_welford_3d(const CudaBuffers3D& buf);
void launch_total_mass_3d(const CudaBuffers3D& buf);

} // namespace aero_rl::cuda::d3q19
