#include "core/cuda/d2q9/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

// Zou-He velocity inlet at x = 0 (u_x = u_inlet, u_y = 0) + post-BC macroscopic update.
__device__ void apply_west_inlet_cell(
    Scalar* f_next, Scalar* rho_arr, Scalar* ux_arr, Scalar* uy_arr,
    int* d_diverged, std::size_t n, std::size_t idx, Scalar u_inlet) {
    Scalar f[kQ];
    f[0] = f_next[idx];
    f[2] = f_next[2 * n + idx];
    f[3] = f_next[3 * n + idx];
    f[4] = f_next[4 * n + idx];
    f[6] = f_next[6 * n + idx];
    f[7] = f_next[7 * n + idx];

    const Scalar rho_w = (f[0] + f[2] + f[4] + 2.0f * (f[3] + f[6] + f[7])) / (1.0f - u_inlet);
    const Scalar rho_u = rho_w * u_inlet;
    const Scalar half_diff = 0.5f * (f[2] - f[4]);

    f[1] = f[3] + (2.0f / 3.0f) * rho_u;
    f[5] = f[7] - half_diff + (1.0f / 6.0f) * rho_u;
    f[8] = f[6] + half_diff + (1.0f / 6.0f) * rho_u;

    f_next[1 * n + idx] = f[1];
    f_next[5 * n + idx] = f[5];
    f_next[8 * n + idx] = f[8];
    update_cell_macro(f, rho_arr, ux_arr, uy_arr, d_diverged, idx);
}

// Zou-He constant-pressure outlet at x = nx - 1 (rho = rho0, u_y = 0) + post-BC macro update.
__device__ void apply_east_outlet_cell(
    Scalar* f_next, Scalar* rho_arr, Scalar* ux_arr, Scalar* uy_arr,
    int* d_diverged, std::size_t n, std::size_t idx, Scalar rho0) {
    Scalar f[kQ];
    f[0] = f_next[idx];
    f[1] = f_next[1 * n + idx];
    f[2] = f_next[2 * n + idx];
    f[4] = f_next[4 * n + idx];
    f[5] = f_next[5 * n + idx];
    f[8] = f_next[8 * n + idx];

    const Scalar ux_out = -1.0f + (f[0] + f[2] + f[4] + 2.0f * (f[1] + f[5] + f[8])) / rho0;
    const Scalar rho_u = rho0 * ux_out;
    const Scalar half_diff = 0.5f * (f[2] - f[4]);

    f[3] = f[1] - (2.0f / 3.0f) * rho_u;
    f[7] = f[5] + half_diff - (1.0f / 6.0f) * rho_u;
    f[6] = f[8] - half_diff - (1.0f / 6.0f) * rho_u;

    f_next[3 * n + idx] = f[3];
    f_next[6 * n + idx] = f[6];
    f_next[7 * n + idx] = f[7];
    update_cell_macro(f, rho_arr, ux_arr, uy_arr, d_diverged, idx);
}

__global__ void channel_inlet_outlet_kernel(
    Scalar* f_next, Scalar* rho_arr, Scalar* ux_arr, Scalar* uy_arr,
    const std::uint8_t* mask, int* d_diverged,
    std::size_t nx, std::size_t ny, Scalar u_inlet, Scalar rho0) {
    const std::size_t y = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (y >= ny) {
        return;
    }
    const std::size_t n = nx * ny;
    const std::size_t idx_w = y * nx;
    if (mask[idx_w] == 0) {
        apply_west_inlet_cell(f_next, rho_arr, ux_arr, uy_arr, d_diverged, n, idx_w, u_inlet);
    }
    const std::size_t idx_e = y * nx + (nx - 1);
    if (mask[idx_e] == 0) {
        apply_east_outlet_cell(f_next, rho_arr, ux_arr, uy_arr, d_diverged, n, idx_e, rho0);
    }
}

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

void launch_channel_inlet_outlet(const CudaBuffers& buf, Scalar u_inlet, Scalar rho0) {
    channel_inlet_outlet_kernel<<<grid_dim_1d(buf.ny, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
        buf.d_mask, buf.d_diverged, buf.nx, buf.ny, u_inlet, rho0);
}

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
