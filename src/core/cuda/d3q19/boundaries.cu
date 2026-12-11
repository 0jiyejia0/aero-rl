#include "core/cuda/d3q19/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d3q19/device_ops.cuh"

namespace aero_rl::cuda::d3q19 {

namespace {

// Hecht & Harting (2010) 3D Zou-He velocity inlet at x = 0 (u_x = u_inlet, u_y = u_z = 0)
// fused with post-BC macroscopic update from all 19 populations.
__device__ void apply_west_inlet_cell_3d(
    Scalar* f_next, Scalar* rho_arr, Scalar* ux_arr, Scalar* uy_arr, Scalar* uz_arr,
    int* d_diverged, std::size_t n, std::size_t idx, Scalar u_inlet) {
    const Scalar f0 = f_next[idx];
    const Scalar f2 = f_next[2 * n + idx];
    const Scalar f3 = f_next[3 * n + idx];
    const Scalar f4 = f_next[4 * n + idx];
    const Scalar f5 = f_next[5 * n + idx];
    const Scalar f6 = f_next[6 * n + idx];
    const Scalar f8 = f_next[8 * n + idx];
    const Scalar f10 = f_next[10 * n + idx];
    const Scalar f12 = f_next[12 * n + idx];
    const Scalar f14 = f_next[14 * n + idx];
    const Scalar f15 = f_next[15 * n + idx];
    const Scalar f16 = f_next[16 * n + idx];
    const Scalar f17 = f_next[17 * n + idx];
    const Scalar f18 = f_next[18 * n + idx];

    const Scalar s0 = f0 + (((f3 + f4) + (f5 + f6)) + ((f15 + f16) + (f17 + f18)));
    const Scalar s_minus = f2 + ((f8 + f10) + (f12 + f14));
    const Scalar rho_w = (s0 + 2.0f * s_minus) / (1.0f - u_inlet);
    const Scalar rho_u = rho_w * u_inlet;
    const Scalar ny_corr = 0.5f * ((f3 + f15 + f17) - (f4 + f16 + f18));
    const Scalar nz_corr = 0.5f * ((f5 + f15 + f18) - (f6 + f16 + f17));

    const Scalar f1 = f2 + (1.0f / 3.0f) * rho_u;
    const Scalar f7 = f8 + (1.0f / 6.0f) * rho_u - ny_corr;
    const Scalar f9 = f10 + (1.0f / 6.0f) * rho_u + ny_corr;
    const Scalar f11 = f12 + (1.0f / 6.0f) * rho_u - nz_corr;
    const Scalar f13 = f14 + (1.0f / 6.0f) * rho_u + nz_corr;

    f_next[1 * n + idx] = f1;
    f_next[7 * n + idx] = f7;
    f_next[9 * n + idx] = f9;
    f_next[11 * n + idx] = f11;
    f_next[13 * n + idx] = f13;

    const Scalar s_plus = f1 + ((f7 + f9) + (f11 + f13));
    const Scalar rho = s0 + (s_minus + s_plus);
    const Scalar jx = s_plus - s_minus;
    const Scalar jy = (f3 - f4) + (f7 - f8) - (f9 - f10) + (f15 - f16) + (f17 - f18);
    const Scalar jz = (f5 - f6) + (f11 - f12) - (f13 - f14) + (f15 - f16) - (f17 - f18);
    finalize_cell_macro_3d(rho, jx, jy, jz, rho_arr, ux_arr, uy_arr, uz_arr, d_diverged, idx);
}

// Hecht & Harting (2010) 3D Zou-He constant-pressure outlet at x = nx - 1 (rho = rho0, uy = uz = 0)
// fused with post-BC macroscopic update from all 19 populations.
__device__ void apply_east_outlet_cell_3d(
    Scalar* f_next, Scalar* rho_arr, Scalar* ux_arr, Scalar* uy_arr, Scalar* uz_arr,
    int* d_diverged, std::size_t n, std::size_t idx, Scalar rho0) {
    const Scalar f0 = f_next[idx];
    const Scalar f1 = f_next[1 * n + idx];
    const Scalar f3 = f_next[3 * n + idx];
    const Scalar f4 = f_next[4 * n + idx];
    const Scalar f5 = f_next[5 * n + idx];
    const Scalar f6 = f_next[6 * n + idx];
    const Scalar f7 = f_next[7 * n + idx];
    const Scalar f9 = f_next[9 * n + idx];
    const Scalar f11 = f_next[11 * n + idx];
    const Scalar f13 = f_next[13 * n + idx];
    const Scalar f15 = f_next[15 * n + idx];
    const Scalar f16 = f_next[16 * n + idx];
    const Scalar f17 = f_next[17 * n + idx];
    const Scalar f18 = f_next[18 * n + idx];

    const Scalar s0 = f0 + (((f3 + f4) + (f5 + f6)) + ((f15 + f16) + (f17 + f18)));
    const Scalar s_plus = f1 + ((f7 + f9) + (f11 + f13));
    const Scalar ux_out = -1.0f + (s0 + 2.0f * s_plus) / rho0;
    const Scalar rho_u = rho0 * ux_out;
    const Scalar ny_corr = 0.5f * ((f3 + f15 + f17) - (f4 + f16 + f18));
    const Scalar nz_corr = 0.5f * ((f5 + f15 + f18) - (f6 + f16 + f17));

    const Scalar f2 = f1 - (1.0f / 3.0f) * rho_u;
    const Scalar f8 = f7 - (1.0f / 6.0f) * rho_u + ny_corr;
    const Scalar f10 = f9 - (1.0f / 6.0f) * rho_u - ny_corr;
    const Scalar f12 = f11 - (1.0f / 6.0f) * rho_u + nz_corr;
    const Scalar f14 = f13 - (1.0f / 6.0f) * rho_u - nz_corr;

    f_next[2 * n + idx] = f2;
    f_next[8 * n + idx] = f8;
    f_next[10 * n + idx] = f10;
    f_next[12 * n + idx] = f12;
    f_next[14 * n + idx] = f14;

    const Scalar s_minus = f2 + ((f8 + f10) + (f12 + f14));
    const Scalar rho = s0 + (s_plus + s_minus);
    const Scalar jx = s_plus - s_minus;
    const Scalar jy = (f3 - f4) + (f7 - f8) - (f9 - f10) + (f15 - f16) + (f17 - f18);
    const Scalar jz = (f5 - f6) + (f11 - f12) - (f13 - f14) + (f15 - f16) - (f17 - f18);
    finalize_cell_macro_3d(rho, jx, jy, jz, rho_arr, ux_arr, uy_arr, uz_arr, d_diverged, idx);
}

__global__ void channel_inlet_outlet_3d_kernel(
    Scalar* f_next, Scalar* rho_arr, Scalar* ux_arr, Scalar* uy_arr, Scalar* uz_arr,
    const std::uint8_t* mask, int* d_diverged,
    std::size_t nx, std::size_t ny, std::size_t nz, Scalar u_inlet, Scalar rho0) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= ny * nz) {
        return;
    }
    const std::size_t n = nx * ny * nz;
    const std::size_t idx_w = tid * nx;
    if (mask[idx_w] == 0) {
        apply_west_inlet_cell_3d(
            f_next, rho_arr, ux_arr, uy_arr, uz_arr, d_diverged, n, idx_w, u_inlet);
    }
    const std::size_t idx_e = idx_w + (nx - 1);
    if (mask[idx_e] == 0) {
        apply_east_outlet_cell_3d(
            f_next, rho_arr, ux_arr, uy_arr, uz_arr, d_diverged, n, idx_e, rho0);
    }
}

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

void launch_channel_inlet_outlet_3d(const CudaBuffers3D& buf, Scalar u_inlet, Scalar rho0) {
    const std::size_t face_cells = buf.ny * buf.nz;
    channel_inlet_outlet_3d_kernel<<<
        grid_dim_1d(face_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
        buf.d_mask, buf.d_diverged, buf.nx, buf.ny, buf.nz, u_inlet, rho0);
}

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
