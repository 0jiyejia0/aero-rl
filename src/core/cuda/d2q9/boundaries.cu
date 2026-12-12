#include "core/cuda/d2q9/kernels.cuh"

#include <cstddef>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

__global__ void clear_wall_velocity_cells_kernel(
    Scalar* wall_ux, Scalar* wall_uy, const std::size_t* active_idx, std::size_t count) {
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= count) {
        return;
    }
    const std::size_t idx = active_idx[k];
    wall_ux[idx] = 0.0f;
    wall_uy[idx] = 0.0f;
}

__global__ void scatter_wall_velocity_cells_kernel(
    Scalar* wall_ux, Scalar* wall_uy,
    const std::size_t* active_idx, const Scalar* sparse_ux, const Scalar* sparse_uy,
    std::size_t count) {
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= count) {
        return;
    }
    const std::size_t idx = active_idx[k];
    wall_ux[idx] = sparse_ux[k];
    wall_uy[idx] = sparse_uy[k];
}

} // namespace

void launch_clear_wall_velocity_cells(const CudaBuffers& buf, std::size_t count) {
    clear_wall_velocity_cells_kernel<<<
        grid_dim_1d(count, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_wall_ux, buf.d_wall_uy, buf.d_active_wall_idx, count);
}

void launch_scatter_wall_velocity_cells(const CudaBuffers& buf, std::size_t count) {
    scatter_wall_velocity_cells_kernel<<<
        grid_dim_1d(count, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_wall_ux, buf.d_wall_uy,
        buf.d_active_wall_idx, buf.d_sparse_wall_ux, buf.d_sparse_wall_uy, count);
}

} // namespace aero_rl::cuda
