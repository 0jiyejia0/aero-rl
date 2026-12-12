#include "core/cuda/d2q9/kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

// Single-pass fused hot-loop kernel: reads post-collision f_curr, writes post-collision f_next.
// Skips global macro writes (d_rho/d_ux/d_uy) on intermediate steps, reducing traffic to 72 B/cell.
template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
__global__ void pull_bc_macro_collide_kernel(
    const Scalar* __restrict__ f_curr,
    Scalar* __restrict__ f_next,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    int* __restrict__ d_diverged,
    int nx,
    int ny,
    Scalar rho0,
    Scalar u_inlet,
    CollideParams params) {
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n || mask[idx] != 0) {
        return;
    }

    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    pull_and_bc_2d<kBC, kMovingWall>(
        f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8);

    const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
    if (!isfinite(rho) || rho <= 0.0f) {
        atomicOr(d_diverged, 1);
        return;
    }
    const Scalar inv_rho = 1.0f / rho;
    const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
    const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;
    if (!isfinite(ux) || !isfinite(uy)) {
        atomicOr(d_diverged, 1);
        return;
    }

    collide_scalars_2d<kMode>(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho, ux, uy, x, params);

    f_next[idx] = f0;
    f_next[1 * n + idx] = f1;
    f_next[2 * n + idx] = f2;
    f_next[3 * n + idx] = f3;
    f_next[4 * n + idx] = f4;
    f_next[5 * n + idx] = f5;
    f_next[6 * n + idx] = f6;
    f_next[7 * n + idx] = f7;
    f_next[8 * n + idx] = f8;
}

// Epilogue kernel: restores pre-collision f_next and updates global d_rho/d_ux/d_uy with inline BC.
template <BoundaryCondition kBC, bool kMovingWall>
__global__ void pull_bc_macro_kernel(
    const Scalar* __restrict__ f_curr,
    Scalar* __restrict__ f_next,
    Scalar* __restrict__ rho_arr,
    Scalar* __restrict__ ux_arr,
    Scalar* __restrict__ uy_arr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    int* __restrict__ d_diverged,
    int nx,
    int ny,
    Scalar rho0,
    Scalar u_inlet) {
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    if (mask[idx] != 0) {
        rho_arr[idx] = rho0;
        ux_arr[idx] = 0.0f;
        uy_arr[idx] = 0.0f;
        return;
    }

    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    pull_and_bc_2d<kBC, kMovingWall>(
        f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8);

    f_next[idx] = f0;
    f_next[1 * n + idx] = f1;
    f_next[2 * n + idx] = f2;
    f_next[3 * n + idx] = f3;
    f_next[4 * n + idx] = f4;
    f_next[5 * n + idx] = f5;
    f_next[6 * n + idx] = f6;
    f_next[7 * n + idx] = f7;
    f_next[8 * n + idx] = f8;

    const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
    if (!isfinite(rho) || rho <= 0.0f) {
        rho_arr[idx] = rho;
        ux_arr[idx] = 0.0f;
        uy_arr[idx] = 0.0f;
        atomicOr(d_diverged, 1);
        return;
    }
    const Scalar inv_rho = 1.0f / rho;
    const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
    const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;
    rho_arr[idx] = rho;
    ux_arr[idx] = ux;
    uy_arr[idx] = uy;
    if (!isfinite(ux) || !isfinite(uy)) {
        atomicOr(d_diverged, 1);
    }
}

template <CollisionMode kMode, bool kMovingWall>
void dispatch_fused_bc(
    const CudaBuffers& buf,
    BoundaryCondition bc,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams& params) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, buf.d_diverged,
                    nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ChannelNoSlip:
            pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, buf.d_diverged,
                    nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::Periodic:
            pull_bc_macro_collide_kernel<kMode, BoundaryCondition::Periodic, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, buf.d_diverged,
                    nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ClosedBox:
            pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ClosedBox, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, buf.d_diverged,
                    nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ChannelMovingGround:
            pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, buf.d_diverged,
                    nx, ny, rho0, u_inlet, params);
            break;
    }
}

template <bool kMovingWall>
void dispatch_epilogue_bc(
    const CudaBuffers& buf,
    BoundaryCondition bc,
    Scalar rho0,
    Scalar u_inlet) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            pull_bc_macro_kernel<BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ChannelNoSlip:
            pull_bc_macro_kernel<BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::Periodic:
            pull_bc_macro_kernel<BoundaryCondition::Periodic, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ClosedBox:
            pull_bc_macro_kernel<BoundaryCondition::ClosedBox, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ChannelMovingGround:
            pull_bc_macro_kernel<BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, nx, ny, rho0, u_inlet);
            break;
    }
}

} // namespace

void launch_fused_pull_collide(
    const CudaBuffers& buf,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams& params) {
    if (has_wall_velocity) {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_fused_bc<CollisionMode::Laminar, true>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Sponge:
                dispatch_fused_bc<CollisionMode::Sponge, true>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Les:
                dispatch_fused_bc<CollisionMode::Les, true>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::RR:
                dispatch_fused_bc<CollisionMode::RR, true>(buf, boundary, rho0, u_inlet, params);
                break;
        }
    } else {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_fused_bc<CollisionMode::Laminar, false>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Sponge:
                dispatch_fused_bc<CollisionMode::Sponge, false>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Les:
                dispatch_fused_bc<CollisionMode::Les, false>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::RR:
                dispatch_fused_bc<CollisionMode::RR, false>(buf, boundary, rho0, u_inlet, params);
                break;
        }
    }
}

void launch_epilogue_pull_macro(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet) {
    if (has_wall_velocity) {
        dispatch_epilogue_bc<true>(buf, boundary, rho0, u_inlet);
    } else {
        dispatch_epilogue_bc<false>(buf, boundary, rho0, u_inlet);
    }
}

} // namespace aero_rl::cuda
