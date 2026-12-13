#include "core/cuda/d3q19/kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d3q19/device_ops.cuh"
#include "core/cuda/d3q19/pull_ops.cuh"

namespace aero_rl::cuda::d3q19 {

namespace {

template <BoundaryCondition kBC, bool kMovingWall>
__device__ inline void pull_and_bc_3d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ wall_uz,
    Scalar rho0,
    Scalar u_inlet,
    int nx,
    int ny,
    int nz,
    std::size_t n,
    int x,
    int y,
    int z,
    std::size_t idx,
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4, Scalar& f5, Scalar& f6,
    Scalar& f7, Scalar& f8, Scalar& f9, Scalar& f10, Scalar& f11, Scalar& f12,
    Scalar& f13, Scalar& f14, Scalar& f15, Scalar& f16, Scalar& f17, Scalar& f18) {
    // cx == 0 populations (always in-bounds in x).
    f0 = f_curr[idx];
    f3 = pull_dir_3d<kBC, kMovingWall, 3>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
    f4 = pull_dir_3d<kBC, kMovingWall, 4>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
    f5 = pull_dir_3d<kBC, kMovingWall, 5>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
    f6 = pull_dir_3d<kBC, kMovingWall, 6>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
    f15 = pull_dir_3d<kBC, kMovingWall, 15>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
    f16 = pull_dir_3d<kBC, kMovingWall, 16>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
    f17 = pull_dir_3d<kBC, kMovingWall, 17>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
    f18 = pull_dir_3d<kBC, kMovingWall, 18>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);

    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip ||
         kBC == BoundaryCondition::ChannelNoSlip ||
         kBC == BoundaryCondition::ChannelMovingGround);
    if constexpr (kIsChannel) {
        if (x > 0) {
            f1 = pull_dir_3d<kBC, kMovingWall, 1>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
            f7 = pull_dir_3d<kBC, kMovingWall, 7>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
            f9 = pull_dir_3d<kBC, kMovingWall, 9>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
            f11 = pull_dir_3d<kBC, kMovingWall, 11>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
            f13 = pull_dir_3d<kBC, kMovingWall, 13>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
        }
        if (x < nx - 1) {
            f2 = pull_dir_3d<kBC, kMovingWall, 2>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
            f8 = pull_dir_3d<kBC, kMovingWall, 8>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
            f10 = pull_dir_3d<kBC, kMovingWall, 10>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
            f12 = pull_dir_3d<kBC, kMovingWall, 12>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
            f14 = pull_dir_3d<kBC, kMovingWall, 14>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
        }
        if (x == 0) {
            apply_west_inlet_3d(
                f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
                f11, f12, f13, f14, f15, f16, f17, f18, u_inlet);
        } else if (x == nx - 1) {
            apply_east_outlet_3d(
                f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
                f11, f12, f13, f14, f15, f16, f17, f18, rho0);
        }
    } else {
        f1 = pull_dir_3d<kBC, kMovingWall, 1>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
        f2 = pull_dir_3d<kBC, kMovingWall, 2>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
        f7 = pull_dir_3d<kBC, kMovingWall, 7>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
        f8 = pull_dir_3d<kBC, kMovingWall, 8>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
        f9 = pull_dir_3d<kBC, kMovingWall, 9>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
        f10 = pull_dir_3d<kBC, kMovingWall, 10>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
        f11 = pull_dir_3d<kBC, kMovingWall, 11>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
        f12 = pull_dir_3d<kBC, kMovingWall, 12>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
        f13 = pull_dir_3d<kBC, kMovingWall, 13>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
        f14 = pull_dir_3d<kBC, kMovingWall, 14>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx);
    }
}

__device__ inline void store_populations_3d(
    Scalar* __restrict__ f_next,
    std::size_t n,
    std::size_t idx,
    Scalar f0, Scalar f1, Scalar f2, Scalar f3, Scalar f4, Scalar f5, Scalar f6,
    Scalar f7, Scalar f8, Scalar f9, Scalar f10, Scalar f11, Scalar f12,
    Scalar f13, Scalar f14, Scalar f15, Scalar f16, Scalar f17, Scalar f18) {
    f_next[idx] = f0;
    f_next[1 * n + idx] = f1;
    f_next[2 * n + idx] = f2;
    f_next[3 * n + idx] = f3;
    f_next[4 * n + idx] = f4;
    f_next[5 * n + idx] = f5;
    f_next[6 * n + idx] = f6;
    f_next[7 * n + idx] = f7;
    f_next[8 * n + idx] = f8;
    f_next[9 * n + idx] = f9;
    f_next[10 * n + idx] = f10;
    f_next[11 * n + idx] = f11;
    f_next[12 * n + idx] = f12;
    f_next[13 * n + idx] = f13;
    f_next[14 * n + idx] = f14;
    f_next[15 * n + idx] = f15;
    f_next[16 * n + idx] = f16;
    f_next[17 * n + idx] = f17;
    f_next[18 * n + idx] = f18;
}

// Single-pass 3D fused hot-loop kernel: reads post-collision f_curr, writes post-collision f_next.
// Explicit scalar registers f0..f18 prevent local memory spill; omits global macro writes (152 B/cell).
template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
__global__ void pull_bc_macro_collide_3d_kernel(
    const Scalar* __restrict__ f_curr,
    Scalar* __restrict__ f_next,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ wall_uz,
    int* __restrict__ d_diverged,
    int nx,
    int ny,
    int nz,
    Scalar rho0,
    Scalar u_inlet,
    CollideParams3D params) {
    const std::size_t plane = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t n = plane * static_cast<std::size_t>(nz);
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n || mask[idx] != 0) {
        return;
    }

    const int z = static_cast<int>(idx / plane);
    const int rem = static_cast<int>(idx - static_cast<std::size_t>(z) * plane);
    const int y = rem / nx;
    const int x = rem - y * nx;

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18;
    pull_and_bc_3d<kBC, kMovingWall>(
        f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);

    Scalar rho, jx, jy, jz;
    compute_macro_3d(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
        rho, jx, jy, jz);
    if (!isfinite(rho) || rho <= 0.0f) {
        atomicOr(d_diverged, 1);
        return;
    }
    const Scalar inv_rho = 1.0f / rho;
    const Scalar ux = jx * inv_rho;
    const Scalar uy = jy * inv_rho;
    const Scalar uz = jz * inv_rho;
    if (!isfinite(ux) || !isfinite(uy) || !isfinite(uz)) {
        atomicOr(d_diverged, 1);
        return;
    }

    collide_scalars_3d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
        rho, ux, uy, uz, x, params);

    store_populations_3d(
        f_next, n, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);
}

// 3D Epilogue kernel: restores pre-collision f_next and updates global d_rho/d_u with inline BC.
template <BoundaryCondition kBC, bool kMovingWall>
__global__ void pull_bc_macro_3d_kernel(
    const Scalar* __restrict__ f_curr,
    Scalar* __restrict__ f_next,
    Scalar* __restrict__ rho_arr,
    Scalar* __restrict__ ux_arr,
    Scalar* __restrict__ uy_arr,
    Scalar* __restrict__ uz_arr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ wall_uz,
    int* __restrict__ d_diverged,
    int nx,
    int ny,
    int nz,
    Scalar rho0,
    Scalar u_inlet) {
    const std::size_t plane = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t n = plane * static_cast<std::size_t>(nz);
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    if (mask[idx] != 0) {
        rho_arr[idx] = rho0;
        ux_arr[idx] = 0.0f;
        uy_arr[idx] = 0.0f;
        uz_arr[idx] = 0.0f;
        return;
    }

    const int z = static_cast<int>(idx / plane);
    const int rem = static_cast<int>(idx - static_cast<std::size_t>(z) * plane);
    const int y = rem / nx;
    const int x = rem - y * nx;

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18;
    pull_and_bc_3d<kBC, kMovingWall>(
        f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);

    store_populations_3d(
        f_next, n, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);

    Scalar rho, jx, jy, jz;
    compute_macro_3d(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
        rho, jx, jy, jz);
    finalize_cell_macro_3d(rho, jx, jy, jz, rho_arr, ux_arr, uy_arr, uz_arr, d_diverged, idx);
}

template <CollisionMode kMode, bool kMovingWall>
void dispatch_fused_bc_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition bc,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams3D& params) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const int nz = static_cast<int>(buf.nz);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    const Scalar* wuz = kMovingWall ? buf.d_wall_uz : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            pull_bc_macro_collide_3d_kernel<kMode, BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, wuz, buf.d_diverged,
                    nx, ny, nz, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ChannelNoSlip:
            pull_bc_macro_collide_3d_kernel<kMode, BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, wuz, buf.d_diverged,
                    nx, ny, nz, rho0, u_inlet, params);
            break;
        case BoundaryCondition::Periodic:
            pull_bc_macro_collide_3d_kernel<kMode, BoundaryCondition::Periodic, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, wuz, buf.d_diverged,
                    nx, ny, nz, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ClosedBox:
            pull_bc_macro_collide_3d_kernel<kMode, BoundaryCondition::ClosedBox, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, wuz, buf.d_diverged,
                    nx, ny, nz, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ChannelMovingGround:
            pull_bc_macro_collide_3d_kernel<kMode, BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, wuz, buf.d_diverged,
                    nx, ny, nz, rho0, u_inlet, params);
            break;
    }
}

template <bool kMovingWall>
void dispatch_epilogue_bc_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition bc,
    Scalar rho0,
    Scalar u_inlet) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const int nz = static_cast<int>(buf.nz);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    const Scalar* wuz = kMovingWall ? buf.d_wall_uz : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            pull_bc_macro_3d_kernel<BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, wux, wuy, wuz, buf.d_diverged, nx, ny, nz, rho0, u_inlet);
            break;
        case BoundaryCondition::ChannelNoSlip:
            pull_bc_macro_3d_kernel<BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, wux, wuy, wuz, buf.d_diverged, nx, ny, nz, rho0, u_inlet);
            break;
        case BoundaryCondition::Periodic:
            pull_bc_macro_3d_kernel<BoundaryCondition::Periodic, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, wux, wuy, wuz, buf.d_diverged, nx, ny, nz, rho0, u_inlet);
            break;
        case BoundaryCondition::ClosedBox:
            pull_bc_macro_3d_kernel<BoundaryCondition::ClosedBox, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, wux, wuy, wuz, buf.d_diverged, nx, ny, nz, rho0, u_inlet);
            break;
        case BoundaryCondition::ChannelMovingGround:
            pull_bc_macro_3d_kernel<BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, wux, wuy, wuz, buf.d_diverged, nx, ny, nz, rho0, u_inlet);
            break;
    }
}

} // namespace

void launch_fused_pull_collide_3d(
    const CudaBuffers3D& buf,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams3D& params) {
    if (has_wall_velocity) {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_fused_bc_3d<CollisionMode::Laminar, true>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Sponge:
                dispatch_fused_bc_3d<CollisionMode::Sponge, true>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Les:
                dispatch_fused_bc_3d<CollisionMode::Les, true>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::RR:
                dispatch_fused_bc_3d<CollisionMode::RR, true>(buf, boundary, rho0, u_inlet, params);
                break;
        }
    } else {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_fused_bc_3d<CollisionMode::Laminar, false>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Sponge:
                dispatch_fused_bc_3d<CollisionMode::Sponge, false>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Les:
                dispatch_fused_bc_3d<CollisionMode::Les, false>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::RR:
                dispatch_fused_bc_3d<CollisionMode::RR, false>(buf, boundary, rho0, u_inlet, params);
                break;
        }
    }
}

void launch_epilogue_pull_macro_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet) {
    if (has_wall_velocity) {
        dispatch_epilogue_bc_3d<true>(buf, boundary, rho0, u_inlet);
    } else {
        dispatch_epilogue_bc_3d<false>(buf, boundary, rho0, u_inlet);
    }
}

} // namespace aero_rl::cuda::d3q19
