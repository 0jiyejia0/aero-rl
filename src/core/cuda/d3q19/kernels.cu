#include "core/cuda/d3q19/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d3q19/device_ops.cuh"

namespace aero_rl::cuda::d3q19 {

namespace {

__global__ void init_equilibrium_3d_kernel(
    Scalar* __restrict__ f_curr,
    Scalar* __restrict__ rho,
    Scalar* __restrict__ ux,
    Scalar* __restrict__ uy,
    Scalar* __restrict__ uz,
    const std::uint8_t* __restrict__ mask,
    std::size_t n,
    Scalar rho0,
    Scalar u_inlet) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const Scalar ux_init = (mask[idx] != 0) ? 0.0f : u_inlet;
    write_equilibrium_3d(f_curr, rho, ux, uy, uz, n, idx, rho0, ux_init, 0.0f, 0.0f);
}

__global__ void apply_mask_3d_kernel(
    Scalar* __restrict__ f_curr,
    Scalar* __restrict__ rho,
    Scalar* __restrict__ ux,
    Scalar* __restrict__ uy,
    Scalar* __restrict__ uz,
    std::uint8_t* __restrict__ mask,
    const std::uint8_t* __restrict__ mask_staging,
    std::size_t n,
    Scalar rho0) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const std::uint8_t new_label = mask_staging[idx];
    const std::uint8_t old_label = mask[idx];
    mask[idx] = new_label;
    if (new_label != 0 || old_label != 0) {
        write_equilibrium_3d(f_curr, rho, ux, uy, uz, n, idx, rho0, 0.0f, 0.0f, 0.0f);
    }
}

// Prologue in-place collision kernel: shares collide_scalars_3d with the fused hot-loop kernel
// so split step(a) + step(b) matches a single fused step(a + b) to 0 ULPs.
template <CollisionMode kMode>
__global__ void prologue_collide_3d_kernel(
    Scalar* __restrict__ f_curr,
    const Scalar* __restrict__ rho_arr,
    const Scalar* __restrict__ ux_arr,
    const Scalar* __restrict__ uy_arr,
    const Scalar* __restrict__ uz_arr,
    const std::uint8_t* __restrict__ mask,
    int nx,
    std::size_t n,
    CollideParams3D params) {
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
    Scalar f9 = f_curr[9 * n + idx];
    Scalar f10 = f_curr[10 * n + idx];
    Scalar f11 = f_curr[11 * n + idx];
    Scalar f12 = f_curr[12 * n + idx];
    Scalar f13 = f_curr[13 * n + idx];
    Scalar f14 = f_curr[14 * n + idx];
    Scalar f15 = f_curr[15 * n + idx];
    Scalar f16 = f_curr[16 * n + idx];
    Scalar f17 = f_curr[17 * n + idx];
    Scalar f18 = f_curr[18 * n + idx];

    collide_scalars_3d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
        f11, f12, f13, f14, f15, f16, f17, f18,
        rho_arr[idx], ux_arr[idx], uy_arr[idx], uz_arr[idx], x, params);

    f_curr[idx] = f0;
    f_curr[1 * n + idx] = f1;
    f_curr[2 * n + idx] = f2;
    f_curr[3 * n + idx] = f3;
    f_curr[4 * n + idx] = f4;
    f_curr[5 * n + idx] = f5;
    f_curr[6 * n + idx] = f6;
    f_curr[7 * n + idx] = f7;
    f_curr[8 * n + idx] = f8;
    f_curr[9 * n + idx] = f9;
    f_curr[10 * n + idx] = f10;
    f_curr[11 * n + idx] = f11;
    f_curr[12 * n + idx] = f12;
    f_curr[13 * n + idx] = f13;
    f_curr[14 * n + idx] = f14;
    f_curr[15 * n + idx] = f15;
    f_curr[16 * n + idx] = f16;
    f_curr[17 * n + idx] = f17;
    f_curr[18 * n + idx] = f18;
}

} // namespace

void launch_init_equilibrium_3d(const CudaBuffers3D& buf, Scalar rho0, Scalar u_inlet) {
    init_equilibrium_3d_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
        buf.d_mask, buf.num_cells, rho0, u_inlet);
}

void launch_apply_mask_3d(const CudaBuffers3D& buf, Scalar rho0) {
    apply_mask_3d_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
        buf.d_mask, buf.d_mask_staging, buf.num_cells, rho0);
}

void launch_prologue_collide_3d(
    const CudaBuffers3D& buf,
    CollisionMode mode,
    const CollideParams3D& params) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    switch (mode) {
        case CollisionMode::Laminar:
            prologue_collide_3d_kernel<CollisionMode::Laminar>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, nx, buf.num_cells, params);
            break;
        case CollisionMode::Sponge:
            prologue_collide_3d_kernel<CollisionMode::Sponge>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, nx, buf.num_cells, params);
            break;
        case CollisionMode::Les:
            prologue_collide_3d_kernel<CollisionMode::Les>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, nx, buf.num_cells, params);
            break;
        case CollisionMode::RR:
            prologue_collide_3d_kernel<CollisionMode::RR>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, nx, buf.num_cells, params);
            break;
    }
}

} // namespace aero_rl::cuda::d3q19
