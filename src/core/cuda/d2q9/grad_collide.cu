#include "core/cuda/d2q9/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/grad_ops.cuh"

namespace aero_rl::cuda {

namespace {

template <bool kPeriodic, GradMode2D kMode>
__global__ void grad_collide_2d_kernel(
    Scalar* __restrict__ f_curr,
    const Scalar* __restrict__ rho_arr,
    const Scalar* __restrict__ ux_arr,
    const Scalar* __restrict__ uy_arr,
    const std::uint8_t* __restrict__ mask,
    int nx,
    int ny,
    GradCollideParams params) {
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n || mask[idx] != 0) {
        return;
    }
    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    grad_collide_cell_2d_dev<kPeriodic, kMode>(
        f_curr, rho_arr, ux_arr, uy_arr, mask, nx, ny, n, x, y, idx, params);
}

template <bool kPeriodic>
void dispatch_grad_mode_2d(const CudaBuffers& buf, const GradCollideParams& params) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    if (params.collision == CollisionModel::HRR) {
        grad_collide_2d_kernel<kPeriodic, GradMode2D::Hrr>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, nx, ny, params);
    } else if (params.collision == CollisionModel::RR) {
        grad_collide_2d_kernel<kPeriodic, GradMode2D::RrVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, nx, ny, params);
    } else {
        grad_collide_2d_kernel<kPeriodic, GradMode2D::TrtBgkVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, nx, ny, params);
    }
}

} // namespace

void launch_grad_collide(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    const GradCollideParams& params) {
    if (boundary == BoundaryCondition::Periodic) {
        dispatch_grad_mode_2d<true>(buf, params);
    } else {
        dispatch_grad_mode_2d<false>(buf, params);
    }
}

} // namespace aero_rl::cuda
