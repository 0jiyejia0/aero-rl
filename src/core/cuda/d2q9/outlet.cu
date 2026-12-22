#include "core/cuda/d2q9/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/outlet_ops.cuh"

namespace aero_rl::cuda {

namespace {

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
__global__ void east_outlet_fused_kernel(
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
    OutletModel outlet,
    Scalar outlet_sigma,
    CollideParams params) {
    const int y = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (y >= ny) {
        return;
    }
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t idx =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(nx - 1);
    if (mask[idx] != 0) {
        return;
    }

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    if (!reconstruct_east_outlet_2d<kBC, kMovingWall>(
            f_curr, mask, wall_ux, wall_uy, nx, ny, n, y, rho0, u_inlet, outlet, outlet_sigma,
            f0, f1, f2, f3, f4, f5, f6, f7, f8)) {
        atomicOr(d_diverged, 1);
        return;
    }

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

    collide_scalars_2d<kMode>(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho, ux, uy, nx - 1, params);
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

template <BoundaryCondition kBC, bool kMovingWall>
__global__ void east_outlet_epilogue_kernel(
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
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma) {
    const int y = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (y >= ny) {
        return;
    }
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t idx =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(nx - 1);
    if (mask[idx] != 0) {
        return;
    }

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    if (!reconstruct_east_outlet_2d<kBC, kMovingWall>(
            f_curr, mask, wall_ux, wall_uy, nx, ny, n, y, rho0, u_inlet, outlet, outlet_sigma,
            f0, f1, f2, f3, f4, f5, f6, f7, f8)) {
        atomicOr(d_diverged, 1);
        return;
    }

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
void dispatch_outlet_fused_bc(
    const CudaBuffers& buf,
    BoundaryCondition bc,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams& params) {
    const unsigned int grid = grid_dim_1d(buf.ny, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            east_outlet_fused_kernel<kMode, BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, buf.d_diverged,
                    nx, ny, rho0, u_inlet, outlet, outlet_sigma, params);
            break;
        case BoundaryCondition::ChannelNoSlip:
            east_outlet_fused_kernel<kMode, BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, buf.d_diverged,
                    nx, ny, rho0, u_inlet, outlet, outlet_sigma, params);
            break;
        case BoundaryCondition::ChannelMovingGround:
            east_outlet_fused_kernel<kMode, BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, buf.d_diverged,
                    nx, ny, rho0, u_inlet, outlet, outlet_sigma, params);
            break;
        default:
            break;
    }
}

template <bool kMovingWall>
void dispatch_outlet_epilogue_bc(
    const CudaBuffers& buf,
    BoundaryCondition bc,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma) {
    const unsigned int grid = grid_dim_1d(buf.ny, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            east_outlet_epilogue_kernel<BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, nx, ny, rho0, u_inlet,
                    outlet, outlet_sigma);
            break;
        case BoundaryCondition::ChannelNoSlip:
            east_outlet_epilogue_kernel<BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, nx, ny, rho0, u_inlet,
                    outlet, outlet_sigma);
            break;
        case BoundaryCondition::ChannelMovingGround:
            east_outlet_epilogue_kernel<BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, nx, ny, rho0, u_inlet,
                    outlet, outlet_sigma);
            break;
        default:
            break;
    }
}

} // namespace

void launch_east_outlet_fused(
    const CudaBuffers& buf,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams& params) {
    if (has_wall_velocity) {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_outlet_fused_bc<CollisionMode::Laminar, true>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::Sponge:
                dispatch_outlet_fused_bc<CollisionMode::Sponge, true>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::Les:
                dispatch_outlet_fused_bc<CollisionMode::Les, true>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::RR:
                dispatch_outlet_fused_bc<CollisionMode::RR, true>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
        }
    } else {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_outlet_fused_bc<CollisionMode::Laminar, false>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::Sponge:
                dispatch_outlet_fused_bc<CollisionMode::Sponge, false>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::Les:
                dispatch_outlet_fused_bc<CollisionMode::Les, false>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::RR:
                dispatch_outlet_fused_bc<CollisionMode::RR, false>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
        }
    }
}

void launch_east_outlet_epilogue(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma) {
    if (has_wall_velocity) {
        dispatch_outlet_epilogue_bc<true>(buf, boundary, rho0, u_inlet, outlet, outlet_sigma);
    } else {
        dispatch_outlet_epilogue_bc<false>(buf, boundary, rho0, u_inlet, outlet, outlet_sigma);
    }
}

} // namespace aero_rl::cuda
