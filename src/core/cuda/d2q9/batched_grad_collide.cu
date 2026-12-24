#include "core/cuda/d2q9/batched_kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/grad_ops.cuh"

namespace aero_rl::cuda {

namespace {

template <BoundaryCondition kBC, GradMode2D kMode>
__global__ void batched_grad_collide_2d_kernel(
    Scalar* __restrict__ f_curr,
    const Scalar* __restrict__ rho_arr,
    const Scalar* __restrict__ ux_arr,
    const Scalar* __restrict__ uy_arr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const int* __restrict__ d_diverged,
    const std::uint8_t* __restrict__ d_active,
    const Scalar* __restrict__ d_slot_u_inlet,
    const SlotRelaxParams* __restrict__ d_slot_relax,
    std::size_t b_offset,
    int nx,
    int ny,
    Scalar u_inlet,
    GradCollideParams params) {
    const std::size_t b = b_offset + static_cast<std::size_t>(blockIdx.y);
    if (d_diverged[b] != 0 || (d_active != nullptr && d_active[b] == 0)) {
        return;
    }
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t env_off = b * n;
    const std::uint8_t* mask_b = mask + env_off;
    if (idx >= n || mask_b[idx] != 0) {
        return;
    }
    const Scalar eff_u_inlet = (d_slot_u_inlet != nullptr) ? d_slot_u_inlet[b] : u_inlet;
    if (d_slot_relax != nullptr) {
        const SlotRelaxParams sr = d_slot_relax[b];
        params.tau0 = sr.tau0;
        params.three_nu = sr.three_nu;
        params.wp = sr.wp;
        params.wm = sr.wm;
    }

    Scalar* f_b = f_curr + b * static_cast<std::size_t>(kQ) * n;
    const Scalar* wux_b = (wall_ux != nullptr) ? (wall_ux + env_off) : nullptr;
    const Scalar* wuy_b = (wall_uy != nullptr) ? (wall_uy + env_off) : nullptr;
    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    grad_collide_cell_2d_dev<kBC, kMode>(
        f_b, rho_arr + env_off, ux_arr + env_off, uy_arr + env_off, mask_b,
        wux_b, wuy_b, eff_u_inlet, nx, ny, n, x, y, idx, params);
}

template <BoundaryCondition kBC>
void dispatch_batched_grad_mode_2d(
    const BatchedCudaBuffers& buf,
    Scalar* f_curr,
    bool has_wall_velocity,
    Scalar u_inlet,
    const GradCollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count) {
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize), static_cast<unsigned int>(b_count));
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const Scalar* wux = has_wall_velocity ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = has_wall_velocity ? buf.d_wall_uy : nullptr;
    const std::uint8_t* active = use_active_mask ? buf.d_active_mask : nullptr;
    const Scalar* slot_u = buf.slot_u_inlet_active ? buf.d_slot_u_inlet : nullptr;
    const SlotRelaxParams* slot_r = buf.slot_relax_active ? buf.d_slot_relax : nullptr;
    if (params.collision == CollisionModel::HRR) {
        batched_grad_collide_2d_kernel<kBC, GradMode2D::Hrr>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, wux, wuy,
                buf.d_diverged, active, slot_u, slot_r, b_offset, nx, ny, u_inlet, params);
    } else if (params.collision == CollisionModel::RR) {
        batched_grad_collide_2d_kernel<kBC, GradMode2D::RrVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, wux, wuy,
                buf.d_diverged, active, slot_u, slot_r, b_offset, nx, ny, u_inlet, params);
    } else {
        batched_grad_collide_2d_kernel<kBC, GradMode2D::TrtBgkVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, wux, wuy,
                buf.d_diverged, active, slot_u, slot_r, b_offset, nx, ny, u_inlet, params);
    }
}

} // namespace

void launch_batched_grad_collide(
    const BatchedCudaBuffers& buf,
    Scalar* f_curr,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar u_inlet,
    const GradCollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count) {
    switch (boundary) {
        case BoundaryCondition::ChannelFreeSlip:
            dispatch_batched_grad_mode_2d<BoundaryCondition::ChannelFreeSlip>(
                buf, f_curr, has_wall_velocity, u_inlet, params, use_active_mask, b_offset, b_count);
            break;
        case BoundaryCondition::ChannelNoSlip:
            dispatch_batched_grad_mode_2d<BoundaryCondition::ChannelNoSlip>(
                buf, f_curr, has_wall_velocity, u_inlet, params, use_active_mask, b_offset, b_count);
            break;
        case BoundaryCondition::Periodic:
            dispatch_batched_grad_mode_2d<BoundaryCondition::Periodic>(
                buf, f_curr, has_wall_velocity, u_inlet, params, use_active_mask, b_offset, b_count);
            break;
        case BoundaryCondition::ClosedBox:
            dispatch_batched_grad_mode_2d<BoundaryCondition::ClosedBox>(
                buf, f_curr, has_wall_velocity, u_inlet, params, use_active_mask, b_offset, b_count);
            break;
        case BoundaryCondition::ChannelMovingGround:
            dispatch_batched_grad_mode_2d<BoundaryCondition::ChannelMovingGround>(
                buf, f_curr, has_wall_velocity, u_inlet, params, use_active_mask, b_offset, b_count);
            break;
    }
}

} // namespace aero_rl::cuda
