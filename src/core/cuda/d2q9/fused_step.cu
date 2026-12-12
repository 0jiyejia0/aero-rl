#include "core/cuda/d2q9/kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

// Compile-time specialized 2D pull for direction kDir: folds lattice offsets/weights/reflections
// and eliminates integer modulo and irrelevant outer-boundary branches from the hot loop.
template <BoundaryCondition kBC, bool kMovingWall, int kDir>
__device__ inline Scalar pull_dir_2d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    Scalar rho0,
    int nx,
    int ny,
    std::size_t n,
    int x,
    int y,
    std::size_t dst) {
    constexpr int cx = kCx[kDir];
    constexpr int cy = kCy[kDir];
    constexpr int opp = kOpp[kDir];

    int sx = x - cx;
    int sy = y - cy;

    if constexpr (kBC == BoundaryCondition::Periodic) {
        if constexpr (cx == 1) {
            if (sx < 0) sx = nx - 1;
        } else if constexpr (cx == -1) {
            if (sx >= nx) sx = 0;
        }
        if constexpr (cy == 1) {
            if (sy < 0) sy = ny - 1;
        } else if constexpr (cy == -1) {
            if (sy >= ny) sy = 0;
        }
    } else if constexpr (kBC == BoundaryCondition::ClosedBox) {
        const bool oob_x = (cx == 1 && sx < 0) || (cx == -1 && sx >= nx);
        const bool oob_y = (cy == 1 && sy < 0) || (cy == -1 && sy >= ny);
        if (oob_x || oob_y) {
            return f_curr[static_cast<std::size_t>(opp) * n + dst];
        }
    } else {
        // Channel modes: caller skips out-of-bounds x pulls and reconstructs them via Zou-He.
        if constexpr (cy != 0) {
            const bool oob_y = (cy == 1) ? (sy < 0) : (sy >= ny);
            if (oob_y) {
                if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                    return f_curr[static_cast<std::size_t>(opp) * n + dst];
                } else {
                    const std::size_t slip_src =
                        static_cast<std::size_t>(y) * static_cast<std::size_t>(nx) +
                        static_cast<std::size_t>(sx);
                    return (mask[slip_src] != 0)
                               ? f_curr[static_cast<std::size_t>(opp) * n + dst]
                               : f_curr[static_cast<std::size_t>(kFlipY[kDir]) * n + slip_src];
                }
            }
        }
    }

    const std::size_t src =
        static_cast<std::size_t>(sy) * static_cast<std::size_t>(nx) +
        static_cast<std::size_t>(sx);
    if (mask[src] != 0) {
        Scalar f_val = f_curr[static_cast<std::size_t>(opp) * n + dst];
        if constexpr (kMovingWall) {
            // Ladd (1994) moving-wall correction using fixed rho0 (exact ZNMF for symmetric jets).
            Scalar cu_w = 0.0f;
            if constexpr (cx != 0) {
                cu_w += static_cast<Scalar>(cx) * wall_ux[src];
            }
            if constexpr (cy != 0) {
                cu_w += static_cast<Scalar>(cy) * wall_uy[src];
            }
            f_val += (6.0f * kW[kDir]) * rho0 * cu_w;
        }
        return f_val;
    }
    return f_curr[static_cast<std::size_t>(kDir) * n + src];
}

// Inline Zou-He velocity inlet (x = 0: ux = u_inlet, uy = 0) in registers.
__device__ inline void apply_west_inlet_2d(
    Scalar f0, Scalar& f1, Scalar f2, Scalar f3, Scalar f4,
    Scalar& f5, Scalar f6, Scalar f7, Scalar& f8, Scalar u_inlet) {
    const Scalar rho_w = (f0 + f2 + f4 + 2.0f * (f3 + f6 + f7)) / (1.0f - u_inlet);
    const Scalar rho_u = rho_w * u_inlet;
    const Scalar half_diff = 0.5f * (f2 - f4);
    f1 = f3 + (2.0f / 3.0f) * rho_u;
    f5 = f7 - half_diff + (1.0f / 6.0f) * rho_u;
    f8 = f6 + half_diff + (1.0f / 6.0f) * rho_u;
}

// Inline Zou-He constant-pressure outlet (x = nx - 1: rho = rho0, uy = 0) in registers.
__device__ inline void apply_east_outlet_2d(
    Scalar f0, Scalar f1, Scalar f2, Scalar& f3, Scalar f4,
    Scalar f5, Scalar& f6, Scalar& f7, Scalar f8, Scalar rho0) {
    const Scalar ux_out = -1.0f + (f0 + f2 + f4 + 2.0f * (f1 + f5 + f8)) / rho0;
    const Scalar rho_u = rho0 * ux_out;
    const Scalar half_diff = 0.5f * (f2 - f4);
    f3 = f1 - (2.0f / 3.0f) * rho_u;
    f7 = f5 + half_diff - (1.0f / 6.0f) * rho_u;
    f6 = f8 - half_diff - (1.0f / 6.0f) * rho_u;
}

template <BoundaryCondition kBC, bool kMovingWall>
__device__ inline void pull_and_bc_2d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    Scalar rho0,
    Scalar u_inlet,
    int nx,
    int ny,
    std::size_t n,
    int x,
    int y,
    std::size_t idx,
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4,
    Scalar& f5, Scalar& f6, Scalar& f7, Scalar& f8) {
    f0 = f_curr[idx];
    f2 = pull_dir_2d<kBC, kMovingWall, 2>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
    f4 = pull_dir_2d<kBC, kMovingWall, 4>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);

    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip || kBC == BoundaryCondition::ChannelNoSlip);
    if constexpr (kIsChannel) {
        if (x > 0) {
            f1 = pull_dir_2d<kBC, kMovingWall, 1>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
            f5 = pull_dir_2d<kBC, kMovingWall, 5>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
            f8 = pull_dir_2d<kBC, kMovingWall, 8>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
        }
        if (x < nx - 1) {
            f3 = pull_dir_2d<kBC, kMovingWall, 3>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
            f6 = pull_dir_2d<kBC, kMovingWall, 6>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
            f7 = pull_dir_2d<kBC, kMovingWall, 7>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
        }
        if (x == 0) {
            apply_west_inlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, u_inlet);
        } else if (x == nx - 1) {
            apply_east_outlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho0);
        }
    } else {
        f1 = pull_dir_2d<kBC, kMovingWall, 1>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
        f3 = pull_dir_2d<kBC, kMovingWall, 3>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
        f5 = pull_dir_2d<kBC, kMovingWall, 5>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
        f6 = pull_dir_2d<kBC, kMovingWall, 6>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
        f7 = pull_dir_2d<kBC, kMovingWall, 7>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
        f8 = pull_dir_2d<kBC, kMovingWall, 8>(f_curr, mask, wall_ux, wall_uy, rho0, nx, ny, n, x, y, idx);
    }
}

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
