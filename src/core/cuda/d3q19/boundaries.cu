#include "core/cuda/d3q19/kernels.cuh"

#include <cstddef>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d3q19/device_ops.cuh"

namespace aero_rl::cuda::d3q19 {

namespace {

__global__ void clear_wall_velocity_cells_3d_kernel(
    Scalar* wall_ux, Scalar* wall_uy, Scalar* wall_uz,
    const std::size_t* active_idx, std::size_t count) {
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= count) {
        return;
    }
    const std::size_t idx = active_idx[k];
    wall_ux[idx] = 0.0f;
    wall_uy[idx] = 0.0f;
    wall_uz[idx] = 0.0f;
}

__global__ void scatter_wall_velocity_cells_3d_kernel(
    Scalar* wall_ux, Scalar* wall_uy, Scalar* wall_uz,
    const std::size_t* active_idx,
    const Scalar* sparse_ux, const Scalar* sparse_uy, const Scalar* sparse_uz,
    std::size_t count) {
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= count) {
        return;
    }
    const std::size_t idx = active_idx[k];
    wall_ux[idx] = sparse_ux[k];
    wall_uy[idx] = sparse_uy[k];
    wall_uz[idx] = sparse_uz[k];
}

} // namespace

void launch_clear_wall_velocity_cells_3d(const CudaBuffers3D& buf, std::size_t count) {
    clear_wall_velocity_cells_3d_kernel<<<
        grid_dim_1d(count, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_wall_ux, buf.d_wall_uy, buf.d_wall_uz, buf.d_active_wall_idx, count);
}

void launch_scatter_wall_velocity_cells_3d(const CudaBuffers3D& buf, std::size_t count) {
    scatter_wall_velocity_cells_3d_kernel<<<
        grid_dim_1d(count, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_wall_ux, buf.d_wall_uy, buf.d_wall_uz, buf.d_active_wall_idx,
        buf.d_sparse_wall_ux, buf.d_sparse_wall_uy, buf.d_sparse_wall_uz, count);
}

} // namespace aero_rl::cuda::d3q19
