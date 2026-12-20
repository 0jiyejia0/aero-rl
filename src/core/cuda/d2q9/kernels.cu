#include "core/cuda/d2q9/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

__global__ void init_equilibrium_kernel(
    Scalar* __restrict__ f_curr,
    Scalar* __restrict__ rho,
    Scalar* __restrict__ ux,
    Scalar* __restrict__ uy,
    const std::uint8_t* __restrict__ mask,
    std::size_t n,
    Scalar rho0,
    Scalar u_inlet) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const Scalar ux_init = (mask[idx] != 0) ? 0.0f : u_inlet;
    write_equilibrium(f_curr, rho, ux, uy, n, idx, rho0, ux_init, 0.0f);
}

__global__ void apply_mask_kernel(
    Scalar* __restrict__ f_curr,
    Scalar* __restrict__ rho,
    Scalar* __restrict__ ux,
    Scalar* __restrict__ uy,
    const std::uint8_t* __restrict__ old_mask,
    const std::uint8_t* __restrict__ new_mask,
    int nx,
    int ny,
    std::size_t n,
    bool periodic,
    Scalar rho0) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const std::uint8_t new_label = new_mask[idx];
    const std::uint8_t old_label = old_mask[idx];
    if (new_label != 0) {
        write_equilibrium(f_curr, rho, ux, uy, n, idx, rho0, 0.0f, 0.0f);
    } else if (old_label != 0) {
        refill_exposed_fluid_cell_2d(
            f_curr, rho, ux, uy, old_mask, new_mask, nx, ny, n, idx, periodic, rho0);
    }
}

// Prologue in-place collision kernel: shares collide_scalars_2d with the fused hot-loop kernel
// so split step(a) + step(b) matches a single fused step(a + b) to 0 ULPs.
template <CollisionMode kMode>
__global__ void prologue_collide_kernel(
    Scalar* __restrict__ f_curr,
    const Scalar* __restrict__ rho_arr,
    const Scalar* __restrict__ ux_arr,
    const Scalar* __restrict__ uy_arr,
    const std::uint8_t* __restrict__ mask,
    int nx,
    std::size_t n,
    CollideParams params) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n || mask[idx] != 0) {
        return;
    }

    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    Scalar f0 = f_curr[idx];
    Scalar f1 = f_curr[1 * n + idx];
    Scalar f2 = f_curr[2 * n + idx];
    Scalar f3 = f_curr[3 * n + idx];
    Scalar f4 = f_curr[4 * n + idx];
    Scalar f5 = f_curr[5 * n + idx];
    Scalar f6 = f_curr[6 * n + idx];
    Scalar f7 = f_curr[7 * n + idx];
    Scalar f8 = f_curr[8 * n + idx];

    collide_scalars_2d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8,
        rho_arr[idx], ux_arr[idx], uy_arr[idx], x, params);

    f_curr[idx] = f0;
    f_curr[1 * n + idx] = f1;
    f_curr[2 * n + idx] = f2;
    f_curr[3 * n + idx] = f3;
    f_curr[4 * n + idx] = f4;
    f_curr[5 * n + idx] = f5;
    f_curr[6 * n + idx] = f6;
    f_curr[7 * n + idx] = f7;
    f_curr[8 * n + idx] = f8;
}

} // namespace

void launch_init_equilibrium(const CudaBuffers& buf, Scalar rho0, Scalar u_inlet) {
    init_equilibrium_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, buf.num_cells, rho0, u_inlet);
}

void launch_apply_mask(const CudaBuffers& buf, BoundaryCondition boundary, Scalar rho0) {
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    // Pass 1: race-free refill using read-only old mask (d_mask) and new mask (d_mask_staging).
    apply_mask_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, buf.d_mask_staging,
        static_cast<int>(buf.nx), static_cast<int>(buf.ny), buf.num_cells, periodic, rho0);
    // Pass 2: commit new mask into d_mask in-stream after Pass 1 finishes.
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buf.d_mask, buf.d_mask_staging, buf.num_cells * sizeof(std::uint8_t),
        cudaMemcpyDeviceToDevice, buf.stream));
}

void launch_prologue_collide(
    const CudaBuffers& buf,
    CollisionMode mode,
    const CollideParams& params) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    switch (mode) {
        case CollisionMode::Laminar:
            prologue_collide_kernel<CollisionMode::Laminar><<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, nx, buf.num_cells, params);
            break;
        case CollisionMode::Sponge:
            prologue_collide_kernel<CollisionMode::Sponge><<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, nx, buf.num_cells, params);
            break;
        case CollisionMode::Les:
            prologue_collide_kernel<CollisionMode::Les><<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, nx, buf.num_cells, params);
            break;
        case CollisionMode::RR:
            prologue_collide_kernel<CollisionMode::RR><<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, nx, buf.num_cells, params);
            break;
    }
}

} // namespace aero_rl::cuda
