#include "core/cuda/d2q9/batched_kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/grad_ops.cuh"

namespace aero_rl::cuda {

namespace {

template <bool kPeriodic, GradMode2D kMode>
__global__ void batched_grad_collide_2d_kernel(
    Scalar* __restrict__ f_curr,
    const Scalar* __restrict__ rho_arr,
    const Scalar* __restrict__ ux_arr,
    const Scalar* __restrict__ uy_arr,
    const std::uint8_t* __restrict__ mask,
    const int* __restrict__ d_diverged,
    const std::uint8_t* __restrict__ d_active,
    const SlotRelaxParams* __restrict__ d_slot_relax,
    std::size_t b_offset,
    int nx,
    int ny,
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
    if (d_slot_relax != nullptr) {
        const SlotRelaxParams sr = d_slot_relax[b];
        params.tau0 = sr.tau0;
        params.three_nu = sr.three_nu;
        params.wp = sr.wp;
        params.wm = sr.wm;
    }

    Scalar* f_b = f_curr + b * static_cast<std::size_t>(kQ) * n;
    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    grad_collide_cell_2d_dev<kPeriodic, kMode>(
        f_b, rho_arr + env_off, ux_arr + env_off, uy_arr + env_off, mask_b,
        nx, ny, n, x, y, idx, params);
}

template <bool kPeriodic>
void dispatch_batched_grad_mode_2d(
    const BatchedCudaBuffers& buf,
    Scalar* f_curr,
    const GradCollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count) {
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize), static_cast<unsigned int>(b_count));
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const std::uint8_t* active = use_active_mask ? buf.d_active_mask : nullptr;
    const SlotRelaxParams* slot_r = buf.slot_relax_active ? buf.d_slot_relax : nullptr;
    if (params.collision == CollisionModel::HRR) {
        batched_grad_collide_2d_kernel<kPeriodic, GradMode2D::Hrr>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
                buf.d_diverged, active, slot_r, b_offset, nx, ny, params);
    } else if (params.collision == CollisionModel::RR) {
        batched_grad_collide_2d_kernel<kPeriodic, GradMode2D::RrVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
                buf.d_diverged, active, slot_r, b_offset, nx, ny, params);
    } else {
        batched_grad_collide_2d_kernel<kPeriodic, GradMode2D::TrtBgkVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
                buf.d_diverged, active, slot_r, b_offset, nx, ny, params);
    }
}

} // namespace

void launch_batched_grad_collide(
    const BatchedCudaBuffers& buf,
    Scalar* f_curr,
    BoundaryCondition boundary,
    const GradCollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count) {
    if (boundary == BoundaryCondition::Periodic) {
        dispatch_batched_grad_mode_2d<true>(buf, f_curr, params, use_active_mask, b_offset, b_count);
    } else {
        dispatch_batched_grad_mode_2d<false>(buf, f_curr, params, use_active_mask, b_offset, b_count);
    }
}

} // namespace aero_rl::cuda
