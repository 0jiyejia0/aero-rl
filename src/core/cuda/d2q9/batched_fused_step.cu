#include "core/cuda/d2q9/batched_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

template <CollisionMode kMode>
__global__ void batched_prologue_collide_kernel(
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
    std::size_t n,
    CollideParams params) {
    const std::size_t b = b_offset + static_cast<std::size_t>(blockIdx.y);
    if (d_diverged[b] != 0 || (d_active != nullptr && d_active[b] == 0)) {
        return;
    }
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t env_off = b * n;
    if (idx >= n || mask[env_off + idx] != 0) {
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
    Scalar f0 = f_b[idx];
    Scalar f1 = f_b[1 * n + idx];
    Scalar f2 = f_b[2 * n + idx];
    Scalar f3 = f_b[3 * n + idx];
    Scalar f4 = f_b[4 * n + idx];
    Scalar f5 = f_b[5 * n + idx];
    Scalar f6 = f_b[6 * n + idx];
    Scalar f7 = f_b[7 * n + idx];
    Scalar f8 = f_b[8 * n + idx];

    collide_scalars_2d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8,
        rho_arr[env_off + idx], ux_arr[env_off + idx], uy_arr[env_off + idx], x, params);

    f_b[idx] = f0;
    f_b[1 * n + idx] = f1;
    f_b[2 * n + idx] = f2;
    f_b[3 * n + idx] = f3;
    f_b[4 * n + idx] = f4;
    f_b[5 * n + idx] = f5;
    f_b[6 * n + idx] = f6;
    f_b[7 * n + idx] = f7;
    f_b[8 * n + idx] = f8;
}

// Single-pass batched fused hot-loop kernel: reads post-collision f_curr, writes post-collision
// f_next, skipping global macro writes on intermediate steps (72 B/cell).
template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
__global__ void batched_pull_bc_macro_collide_kernel(
    const Scalar* __restrict__ f_curr,
    Scalar* __restrict__ f_next,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    int* __restrict__ d_diverged,
    const std::uint8_t* __restrict__ d_active,
    const Scalar* __restrict__ d_slot_u_inlet,
    const SlotRelaxParams* __restrict__ d_slot_relax,
    std::size_t b_offset,
    int nx,
    int ny,
    Scalar rho0,
    Scalar u_inlet,
    CollideParams params) {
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

    const std::size_t pop_off = b * static_cast<std::size_t>(kQ) * n;
    const Scalar* f_curr_b = f_curr + pop_off;
    Scalar* f_next_b = f_next + pop_off;
    const Scalar* wux_b = kMovingWall ? (wall_ux + env_off) : nullptr;
    const Scalar* wuy_b = kMovingWall ? (wall_uy + env_off) : nullptr;

    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    pull_and_bc_2d<kBC, kMovingWall>(
        f_curr_b, mask_b, wux_b, wuy_b, rho0, eff_u_inlet, nx, ny, n, x, y, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8);

    const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
    if (!isfinite(rho) || rho <= 0.0f) {
        atomicOr(&d_diverged[b], 1);
        return;
    }
    const Scalar inv_rho = 1.0f / rho;
    const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
    const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;
    if (!isfinite(ux) || !isfinite(uy)) {
        atomicOr(&d_diverged[b], 1);
        return;
    }

    collide_scalars_2d<kMode>(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho, ux, uy, x, params);

    f_next_b[idx] = f0;
    f_next_b[1 * n + idx] = f1;
    f_next_b[2 * n + idx] = f2;
    f_next_b[3 * n + idx] = f3;
    f_next_b[4 * n + idx] = f4;
    f_next_b[5 * n + idx] = f5;
    f_next_b[6 * n + idx] = f6;
    f_next_b[7 * n + idx] = f7;
    f_next_b[8 * n + idx] = f8;
}

// Batched Epilogue kernel: restores pre-collision f_next + global d_rho/d_ux/d_uy.
// When step_masked runs an odd step count, copy_inactive preserves healthy inactive slots across
// the final global d_f_curr <-> d_f_next buffer swap.
template <BoundaryCondition kBC, bool kMovingWall>
__global__ void batched_epilogue_pull_macro_kernel(
    const Scalar* __restrict__ f_curr,
    Scalar* __restrict__ f_next,
    Scalar* __restrict__ rho_arr,
    Scalar* __restrict__ ux_arr,
    Scalar* __restrict__ uy_arr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    int* __restrict__ d_diverged,
    const std::uint8_t* __restrict__ d_active,
    const Scalar* __restrict__ d_slot_u_inlet,
    std::size_t b_offset,
    bool copy_inactive,
    int nx,
    int ny,
    Scalar rho0,
    Scalar u_inlet) {
    const std::size_t b = b_offset + static_cast<std::size_t>(blockIdx.y);
    if (d_diverged[b] != 0) {
        return;
    }
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    const std::size_t pop_off = b * static_cast<std::size_t>(kQ) * n;
    const Scalar* f_curr_b = f_curr + pop_off;
    Scalar* f_next_b = f_next + pop_off;

    if (d_active != nullptr && d_active[b] == 0) {
        if (copy_inactive) {
            #pragma unroll
            for (int q = 0; q < kQ; ++q) {
                const std::size_t q_off = static_cast<std::size_t>(q) * n + idx;
                f_next_b[q_off] = f_curr_b[q_off];
            }
        }
        return;
    }

    const std::size_t env_off = b * n;
    const std::uint8_t* mask_b = mask + env_off;
    Scalar* rho_b = rho_arr + env_off;
    Scalar* ux_b = ux_arr + env_off;
    Scalar* uy_b = uy_arr + env_off;

    if (mask_b[idx] != 0) {
        rho_b[idx] = rho0;
        ux_b[idx] = 0.0f;
        uy_b[idx] = 0.0f;
        return;
    }

    const Scalar eff_u_inlet = (d_slot_u_inlet != nullptr) ? d_slot_u_inlet[b] : u_inlet;
    const Scalar* wux_b = kMovingWall ? (wall_ux + env_off) : nullptr;
    const Scalar* wuy_b = kMovingWall ? (wall_uy + env_off) : nullptr;
    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    pull_and_bc_2d<kBC, kMovingWall>(
        f_curr_b, mask_b, wux_b, wuy_b, rho0, eff_u_inlet, nx, ny, n, x, y, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8);

    f_next_b[idx] = f0;
    f_next_b[1 * n + idx] = f1;
    f_next_b[2 * n + idx] = f2;
    f_next_b[3 * n + idx] = f3;
    f_next_b[4 * n + idx] = f4;
    f_next_b[5 * n + idx] = f5;
    f_next_b[6 * n + idx] = f6;
    f_next_b[7 * n + idx] = f7;
    f_next_b[8 * n + idx] = f8;

    const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
    if (!isfinite(rho) || rho <= 0.0f) {
        rho_b[idx] = rho;
        ux_b[idx] = 0.0f;
        uy_b[idx] = 0.0f;
        atomicOr(&d_diverged[b], 1);
        return;
    }
    const Scalar inv_rho = 1.0f / rho;
    const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
    const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;
    rho_b[idx] = rho;
    ux_b[idx] = ux;
    uy_b[idx] = uy;
    if (!isfinite(ux) || !isfinite(uy)) {
        atomicOr(&d_diverged[b], 1);
    }
}

template <CollisionMode kMode, bool kMovingWall>
void dispatch_batched_fused_bc(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    BoundaryCondition bc,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count) {
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize),
                    static_cast<unsigned int>(b_count));
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    const std::uint8_t* active = use_active_mask ? buf.d_active_mask : nullptr;
    const Scalar* slot_u = buf.slot_u_inlet_active ? buf.d_slot_u_inlet : nullptr;
    const SlotRelaxParams* slot_r = buf.slot_relax_active ? buf.d_slot_relax : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            batched_pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_mask, wux, wuy, buf.d_diverged, active,
                    slot_u, slot_r, b_offset, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ChannelNoSlip:
            batched_pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_mask, wux, wuy, buf.d_diverged, active,
                    slot_u, slot_r, b_offset, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::Periodic:
            batched_pull_bc_macro_collide_kernel<kMode, BoundaryCondition::Periodic, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_mask, wux, wuy, buf.d_diverged, active,
                    slot_u, slot_r, b_offset, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ClosedBox:
            batched_pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ClosedBox, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_mask, wux, wuy, buf.d_diverged, active,
                    slot_u, slot_r, b_offset, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ChannelMovingGround:
            batched_pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_mask, wux, wuy, buf.d_diverged, active,
                    slot_u, slot_r, b_offset, nx, ny, rho0, u_inlet, params);
            break;
    }
}

template <bool kMovingWall>
void dispatch_batched_epilogue_bc(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    BoundaryCondition bc,
    Scalar rho0,
    Scalar u_inlet,
    bool use_active_mask,
    bool copy_inactive,
    std::size_t b_offset,
    std::size_t b_count) {
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize),
                    static_cast<unsigned int>(b_count));
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    const std::uint8_t* active = use_active_mask ? buf.d_active_mask : nullptr;
    const Scalar* slot_u = buf.slot_u_inlet_active ? buf.d_slot_u_inlet : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            batched_epilogue_pull_macro_kernel<BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, active, slot_u, b_offset, copy_inactive,
                    nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ChannelNoSlip:
            batched_epilogue_pull_macro_kernel<BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, active, slot_u, b_offset, copy_inactive,
                    nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::Periodic:
            batched_epilogue_pull_macro_kernel<BoundaryCondition::Periodic, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, active, slot_u, b_offset, copy_inactive,
                    nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ClosedBox:
            batched_epilogue_pull_macro_kernel<BoundaryCondition::ClosedBox, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, active, slot_u, b_offset, copy_inactive,
                    nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ChannelMovingGround:
            batched_epilogue_pull_macro_kernel<BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_diverged, active, slot_u, b_offset, copy_inactive,
                    nx, ny, rho0, u_inlet);
            break;
    }
}

} // namespace

void launch_batched_prologue_collide(
    const BatchedCudaBuffers& buf,
    Scalar* f_curr,
    CollisionMode mode,
    const CollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count) {
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize),
                    static_cast<unsigned int>(b_count));
    const int nx = static_cast<int>(buf.nx);
    const std::uint8_t* active = use_active_mask ? buf.d_active_mask : nullptr;
    const SlotRelaxParams* slot_r = buf.slot_relax_active ? buf.d_slot_relax : nullptr;
    switch (mode) {
        case CollisionMode::Laminar:
            batched_prologue_collide_kernel<CollisionMode::Laminar>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
                    buf.d_diverged, active, slot_r, b_offset, nx, buf.num_cells, params);
            break;
        case CollisionMode::Sponge:
            batched_prologue_collide_kernel<CollisionMode::Sponge>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
                    buf.d_diverged, active, slot_r, b_offset, nx, buf.num_cells, params);
            break;
        case CollisionMode::Les:
            batched_prologue_collide_kernel<CollisionMode::Les>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
                    buf.d_diverged, active, slot_r, b_offset, nx, buf.num_cells, params);
            break;
        case CollisionMode::RR:
            batched_prologue_collide_kernel<CollisionMode::RR>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
                    buf.d_diverged, active, slot_r, b_offset, nx, buf.num_cells, params);
            break;
    }
}

void launch_batched_fused_pull_collide(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams& params,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count) {
    if (has_wall_velocity) {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_batched_fused_bc<CollisionMode::Laminar, true>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::Sponge:
                dispatch_batched_fused_bc<CollisionMode::Sponge, true>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::Les:
                dispatch_batched_fused_bc<CollisionMode::Les, true>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::RR:
                dispatch_batched_fused_bc<CollisionMode::RR, true>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
        }
    } else {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_batched_fused_bc<CollisionMode::Laminar, false>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::Sponge:
                dispatch_batched_fused_bc<CollisionMode::Sponge, false>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::Les:
                dispatch_batched_fused_bc<CollisionMode::Les, false>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::RR:
                dispatch_batched_fused_bc<CollisionMode::RR, false>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
        }
    }
}

void launch_batched_epilogue_pull_macro(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    bool use_active_mask,
    bool copy_inactive,
    std::size_t b_offset,
    std::size_t b_count) {
    if (has_wall_velocity) {
        dispatch_batched_epilogue_bc<true>(
            buf, f_curr, f_next, boundary, rho0, u_inlet,
            use_active_mask, copy_inactive, b_offset, b_count);
    } else {
        dispatch_batched_epilogue_bc<false>(
            buf, f_curr, f_next, boundary, rho0, u_inlet,
            use_active_mask, copy_inactive, b_offset, b_count);
    }
}

} // namespace aero_rl::cuda
