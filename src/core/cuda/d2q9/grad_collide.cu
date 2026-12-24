#include "core/cuda/d2q9/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/grad_ops.cuh"

namespace aero_rl::cuda {

namespace {

template <BoundaryCondition kBC, GradMode2D kMode>
__global__ void grad_collide_2d_kernel(
    Scalar* __restrict__ f_curr,
    const Scalar* __restrict__ rho_arr,
    const Scalar* __restrict__ ux_arr,
    const Scalar* __restrict__ uy_arr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    Scalar u_inlet,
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
    grad_collide_cell_2d_dev<kBC, kMode>(
        f_curr, rho_arr, ux_arr, uy_arr, mask, wall_ux, wall_uy, u_inlet, nx, ny, n, x, y, idx,
        params);
}

template <BoundaryCondition kBC>
void dispatch_grad_mode_2d(
    const CudaBuffers& buf,
    bool has_wall_velocity,
    Scalar u_inlet,
    const GradCollideParams& params) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const Scalar* wux = has_wall_velocity ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = has_wall_velocity ? buf.d_wall_uy : nullptr;
    if (params.collision == CollisionModel::HRR) {
        grad_collide_2d_kernel<kBC, GradMode2D::Hrr>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
                wux, wuy, u_inlet, nx, ny, params);
    } else if (params.collision == CollisionModel::RR) {
        grad_collide_2d_kernel<kBC, GradMode2D::RrVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
                wux, wuy, u_inlet, nx, ny, params);
    } else {
        grad_collide_2d_kernel<kBC, GradMode2D::TrtBgkVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
                wux, wuy, u_inlet, nx, ny, params);
    }
}

} // namespace

void launch_grad_collide(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar u_inlet,
    const GradCollideParams& params) {
    switch (boundary) {
        case BoundaryCondition::ChannelFreeSlip:
            dispatch_grad_mode_2d<BoundaryCondition::ChannelFreeSlip>(buf, has_wall_velocity, u_inlet, params);
            break;
        case BoundaryCondition::ChannelNoSlip:
            dispatch_grad_mode_2d<BoundaryCondition::ChannelNoSlip>(buf, has_wall_velocity, u_inlet, params);
            break;
        case BoundaryCondition::Periodic:
            dispatch_grad_mode_2d<BoundaryCondition::Periodic>(buf, has_wall_velocity, u_inlet, params);
            break;
        case BoundaryCondition::ClosedBox:
            dispatch_grad_mode_2d<BoundaryCondition::ClosedBox>(buf, has_wall_velocity, u_inlet, params);
            break;
        case BoundaryCondition::ChannelMovingGround:
            dispatch_grad_mode_2d<BoundaryCondition::ChannelMovingGround>(buf, has_wall_velocity, u_inlet, params);
            break;
    }
}

} // namespace aero_rl::cuda
