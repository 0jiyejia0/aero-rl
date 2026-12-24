#include "core/cuda/d2q9/batched_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/curved_ops.cuh"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

// 128 threads/block yields multiple active blocks across SMs for typical M ~ 80-300 near-wall
// cells per slot while keeping force-delta shared-memory reduction compact (2 KB/block).
inline constexpr unsigned int kCurvedBlockSize = 128;

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
__global__ void batched_curved_step_overwrite_kernel(
    const Scalar* __restrict__ f_curr,
    Scalar* __restrict__ f_next,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const std::size_t* __restrict__ curved_cells,
    const Scalar* __restrict__ curved_q,
    std::size_t n_curved,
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
    const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= n_curved) {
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

    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t env_off = b * n;
    const std::size_t pop_off = b * static_cast<std::size_t>(kQ) * n;
    const Scalar* f_curr_b = f_curr + pop_off;
    Scalar* f_next_b = f_next + pop_off;
    const std::uint8_t* mask_b = mask + env_off;
    const Scalar* wux_b = kMovingWall ? (wall_ux + env_off) : nullptr;
    const Scalar* wuy_b = kMovingWall ? (wall_uy + env_off) : nullptr;

    const std::size_t idx = curved_cells[m];
    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    const Scalar* q_row = curved_q + m * kCurvedStride2D;

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    pull_and_bc_curved_2d<kBC, kMovingWall>(
        f_curr_b, mask_b, wux_b, wuy_b, q_row, rho0, eff_u_inlet, nx, ny, n, x, y, idx,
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

template <BoundaryCondition kBC, bool kMovingWall>
__global__ void batched_curved_epilogue_overwrite_kernel(
    const Scalar* __restrict__ f_curr,
    Scalar* __restrict__ f_next,
    Scalar* __restrict__ rho_arr,
    Scalar* __restrict__ ux_arr,
    Scalar* __restrict__ uy_arr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const std::size_t* __restrict__ curved_cells,
    const Scalar* __restrict__ curved_q,
    Scalar* __restrict__ curved_f_star_out,
    std::uint8_t* __restrict__ d_curved_f_star_valid,
    std::size_t n_curved,
    int* __restrict__ d_diverged,
    const std::uint8_t* __restrict__ d_active,
    const Scalar* __restrict__ d_slot_u_inlet,
    std::size_t b_offset,
    int nx,
    int ny,
    Scalar rho0,
    Scalar u_inlet) {
    const std::size_t b = b_offset + static_cast<std::size_t>(blockIdx.y);
    // Inactive healthy slots already had f_curr copied to f_next by bulk epilogue when needed;
    // skipping them here keeps inactive slots bit-exact across odd and even step_masked calls.
    if (d_diverged[b] != 0 || (d_active != nullptr && d_active[b] == 0)) {
        return;
    }
    const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= n_curved) {
        return;
    }

    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t env_off = b * n;
    const std::size_t pop_off = b * static_cast<std::size_t>(kQ) * n;
    const Scalar* f_curr_b = f_curr + pop_off;
    Scalar* f_next_b = f_next + pop_off;
    Scalar* rho_b = rho_arr + env_off;
    Scalar* ux_b = ux_arr + env_off;
    Scalar* uy_b = uy_arr + env_off;
    const std::uint8_t* mask_b = mask + env_off;
    const Scalar* wux_b = kMovingWall ? (wall_ux + env_off) : nullptr;
    const Scalar* wuy_b = kMovingWall ? (wall_uy + env_off) : nullptr;

    const std::size_t idx = curved_cells[m];
    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    const std::size_t q_base = m * kCurvedStride2D;
    const std::size_t out_base = (b * n_curved + m) * kCurvedStride2D;
    const Scalar* q_row = curved_q + q_base;

    #pragma unroll
    for (int i = 1; i < kQ; ++i) {
        if (q_row[i - 1] > 0.0f) {
            curved_f_star_out[out_base + static_cast<std::size_t>(i - 1)] =
                f_curr_b[static_cast<std::size_t>(i) * n + idx];
        }
    }
    if (m == 0) {
        d_curved_f_star_valid[b] = 1;
    }

    const Scalar eff_u_inlet = (d_slot_u_inlet != nullptr) ? d_slot_u_inlet[b] : u_inlet;
    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    pull_and_bc_curved_2d<kBC, kMovingWall>(
        f_curr_b, mask_b, wux_b, wuy_b, q_row, rho0, eff_u_inlet, nx, ny, n, x, y, idx,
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

template <bool kMovingWall, bool kFromPostCollision>
__global__ void batched_curved_force_delta_kernel(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const std::size_t* __restrict__ curved_cells,
    const Scalar* __restrict__ curved_q,
    const Scalar* __restrict__ curved_f_star_out,
    const std::uint8_t* __restrict__ d_curved_f_star_valid,
    std::size_t n_curved,
    const int* __restrict__ d_diverged,
    std::size_t b_offset,
    int nx,
    int ny,
    bool periodic,
    Scalar rho0,
    double* __restrict__ d_force_accum) {
    const std::size_t b = b_offset + static_cast<std::size_t>(blockIdx.y);
    if (d_diverged[b] != 0) {
        return;
    }
    if constexpr (!kFromPostCollision) {
        if (d_curved_f_star_valid[b] == 0) {
            return;
        }
    }

    __shared__ double s_fx[kCurvedBlockSize];
    __shared__ double s_fy[kCurvedBlockSize];

    const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double lfx = 0.0;
    double lfy = 0.0;

    if (m < n_curved) {
        const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
        const std::size_t env_off = b * n;
        const Scalar* f_curr_b = f_curr + b * static_cast<std::size_t>(kQ) * n;
        const std::uint8_t* mask_b = mask + env_off;
        const Scalar* wux_b = kMovingWall ? (wall_ux + env_off) : nullptr;
        const Scalar* wuy_b = kMovingWall ? (wall_uy + env_off) : nullptr;

        const std::size_t xf = curved_cells[m];
        const int x = static_cast<int>(xf % static_cast<std::size_t>(nx));
        const int y = static_cast<int>(xf / static_cast<std::size_t>(nx));
        const Scalar* q_row = curved_q + m * kCurvedStride2D;
        const std::size_t out_base = (b * n_curved + m) * kCurvedStride2D;
        const double rho0_d = static_cast<double>(rho0);

        for (int i = 1; i < kQ; ++i) {
            const Scalar q = q_row[i - 1];
            if (q <= 0.0f) {
                continue;
            }
            int xs_x = x + kCx[i];
            int xs_y = y + kCy[i];
            if (periodic) {
                if (xs_x < 0) xs_x = nx - 1;
                else if (xs_x >= nx) xs_x = 0;
                if (xs_y < 0) xs_y = ny - 1;
                else if (xs_y >= ny) xs_y = 0;
            }
            const std::size_t xs =
                static_cast<std::size_t>(xs_y) * static_cast<std::size_t>(nx) +
                static_cast<std::size_t>(xs_x);
            const double cx_d = static_cast<double>(kCx[i]);
            const double cy_d = static_cast<double>(kCy[i]);

            double ladd = 0.0;
            if constexpr (kMovingWall) {
                const double cu_w = cx_d * static_cast<double>(wux_b[xs]) +
                                    cy_d * static_cast<double>(wuy_b[xs]);
                ladd = 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
            }
            double t_hw = 0.0;
            double t_bz = 0.0;
            if constexpr (kFromPostCollision) {
                const double f_out =
                    static_cast<double>(f_curr_b[static_cast<std::size_t>(i) * n + xf]);
                const double f_in = static_cast<double>(bouzidi_incoming_pop_2d<kMovingWall>(
                    f_curr_b, mask_b, wux_b, wuy_b, periodic, rho0, nx, ny, n, xf, x, y, i, q));
                t_hw = 2.0 * f_out - ladd;
                t_bz = f_out + f_in;
            } else {
                const double f_in =
                    static_cast<double>(f_curr_b[static_cast<std::size_t>(kOpp[i]) * n + xf]);
                const double f_out = static_cast<double>(
                    curved_f_star_out[out_base + static_cast<std::size_t>(i - 1)]);
                t_hw = 2.0 * f_in + ladd;
                t_bz = f_out + f_in;
            }
            const double delta = t_bz - t_hw;
            lfx += cx_d * delta;
            lfy += cy_d * delta;
        }
    }

    const unsigned int tid = threadIdx.x;
    s_fx[tid] = lfx;
    s_fy[tid] = lfy;
    __syncthreads();
    for (unsigned int stride = kCurvedBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_fx[tid] += s_fx[tid + stride];
            s_fy[tid] += s_fy[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&d_force_accum[2 * b + 0], s_fx[0]);
        atomicAdd(&d_force_accum[2 * b + 1], s_fy[0]);
    }
}

__global__ void batched_restore_curved_snapshot_masked_kernel(
    Scalar* __restrict__ d_curved_f_star_out,
    std::uint8_t* __restrict__ d_curved_f_star_valid,
    const Scalar* __restrict__ d_snap_curved_f_star_out,
    const std::uint8_t* __restrict__ d_active,
    std::size_t stride,
    std::uint8_t snap_valid) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.y);
    if (d_active[b] == 0) {
        return;
    }
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx == 0) {
        d_curved_f_star_valid[b] = snap_valid;
    }
    if (snap_valid != 0 && idx < stride) {
        d_curved_f_star_out[b * stride + idx] = d_snap_curved_f_star_out[idx];
    }
}

__global__ void batched_clear_curved_valid_masked_kernel(
    std::uint8_t* __restrict__ d_curved_f_star_valid,
    const std::uint8_t* __restrict__ d_active,
    std::size_t batch_size) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b < batch_size && d_active[b] != 0) {
        d_curved_f_star_valid[b] = 0;
    }
}

template <CollisionMode kMode, bool kMovingWall>
void dispatch_batched_curved_fused_bc(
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
    const dim3 grid(grid_dim_1d(buf.curved_cell_count, kCurvedBlockSize),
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
            batched_curved_step_overwrite_kernel<kMode, BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.curved_cell_count,
                    buf.d_diverged, active, slot_u, slot_r, b_offset, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ChannelNoSlip:
            batched_curved_step_overwrite_kernel<kMode, BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.curved_cell_count,
                    buf.d_diverged, active, slot_u, slot_r, b_offset, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::Periodic:
            batched_curved_step_overwrite_kernel<kMode, BoundaryCondition::Periodic, kMovingWall>
                <<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.curved_cell_count,
                    buf.d_diverged, active, slot_u, slot_r, b_offset, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ClosedBox:
            batched_curved_step_overwrite_kernel<kMode, BoundaryCondition::ClosedBox, kMovingWall>
                <<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.curved_cell_count,
                    buf.d_diverged, active, slot_u, slot_r, b_offset, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ChannelMovingGround:
            batched_curved_step_overwrite_kernel<kMode, BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.curved_cell_count,
                    buf.d_diverged, active, slot_u, slot_r, b_offset, nx, ny, rho0, u_inlet, params);
            break;
    }
}

template <bool kMovingWall>
void dispatch_batched_curved_epilogue_bc(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    BoundaryCondition bc,
    Scalar rho0,
    Scalar u_inlet,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count) {
    const dim3 grid(grid_dim_1d(buf.curved_cell_count, kCurvedBlockSize),
                    static_cast<unsigned int>(b_count));
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    const std::uint8_t* active = use_active_mask ? buf.d_active_mask : nullptr;
    const Scalar* slot_u = buf.slot_u_inlet_active ? buf.d_slot_u_inlet : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            batched_curved_epilogue_overwrite_kernel<BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                    buf.d_curved_f_star_valid, buf.curved_cell_count,
                    buf.d_diverged, active, slot_u, b_offset, nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ChannelNoSlip:
            batched_curved_epilogue_overwrite_kernel<BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                    buf.d_curved_f_star_valid, buf.curved_cell_count,
                    buf.d_diverged, active, slot_u, b_offset, nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::Periodic:
            batched_curved_epilogue_overwrite_kernel<BoundaryCondition::Periodic, kMovingWall>
                <<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                    buf.d_curved_f_star_valid, buf.curved_cell_count,
                    buf.d_diverged, active, slot_u, b_offset, nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ClosedBox:
            batched_curved_epilogue_overwrite_kernel<BoundaryCondition::ClosedBox, kMovingWall>
                <<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                    buf.d_curved_f_star_valid, buf.curved_cell_count,
                    buf.d_diverged, active, slot_u, b_offset, nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ChannelMovingGround:
            batched_curved_epilogue_overwrite_kernel<BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                    f_curr, f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                    buf.d_curved_f_star_valid, buf.curved_cell_count,
                    buf.d_diverged, active, slot_u, b_offset, nx, ny, rho0, u_inlet);
            break;
    }
}

} // namespace

void launch_batched_curved_fused_pull_collide(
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
    if (buf.curved_cell_count == 0 || b_count == 0) {
        return;
    }
    if (has_wall_velocity) {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_batched_curved_fused_bc<CollisionMode::Laminar, true>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::Sponge:
                dispatch_batched_curved_fused_bc<CollisionMode::Sponge, true>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::Les:
                dispatch_batched_curved_fused_bc<CollisionMode::Les, true>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::RR:
                dispatch_batched_curved_fused_bc<CollisionMode::RR, true>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
        }
    } else {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_batched_curved_fused_bc<CollisionMode::Laminar, false>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::Sponge:
                dispatch_batched_curved_fused_bc<CollisionMode::Sponge, false>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::Les:
                dispatch_batched_curved_fused_bc<CollisionMode::Les, false>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
            case CollisionMode::RR:
                dispatch_batched_curved_fused_bc<CollisionMode::RR, false>(
                    buf, f_curr, f_next, boundary, rho0, u_inlet, params,
                    use_active_mask, b_offset, b_count);
                break;
        }
    }
}

void launch_batched_curved_epilogue_pull_macro(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    Scalar* f_next,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    bool use_active_mask,
    std::size_t b_offset,
    std::size_t b_count) {
    if (buf.curved_cell_count == 0 || b_count == 0) {
        return;
    }
    if (has_wall_velocity) {
        dispatch_batched_curved_epilogue_bc<true>(
            buf, f_curr, f_next, boundary, rho0, u_inlet, use_active_mask, b_offset, b_count);
    } else {
        dispatch_batched_curved_epilogue_bc<false>(
            buf, f_curr, f_next, boundary, rho0, u_inlet, use_active_mask, b_offset, b_count);
    }
}

void launch_batched_curved_force_delta(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool from_post_collision,
    std::size_t b_offset,
    std::size_t b_count) {
    if (buf.curved_cell_count == 0 || b_count == 0) {
        return;
    }
    const dim3 grid(grid_dim_1d(buf.curved_cell_count, kCurvedBlockSize),
                    static_cast<unsigned int>(b_count));
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    if (from_post_collision) {
        if (has_wall_velocity) {
            batched_curved_force_delta_kernel<true, true><<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_mask, buf.d_wall_ux, buf.d_wall_uy,
                buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                buf.d_curved_f_star_valid, buf.curved_cell_count, buf.d_diverged,
                b_offset, nx, ny, periodic, rho0, buf.d_force_accum);
        } else {
            batched_curved_force_delta_kernel<false, true><<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_mask, nullptr, nullptr,
                buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                buf.d_curved_f_star_valid, buf.curved_cell_count, buf.d_diverged,
                b_offset, nx, ny, periodic, rho0, buf.d_force_accum);
        }
    } else {
        if (has_wall_velocity) {
            batched_curved_force_delta_kernel<true, false><<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_mask, buf.d_wall_ux, buf.d_wall_uy,
                buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                buf.d_curved_f_star_valid, buf.curved_cell_count, buf.d_diverged,
                b_offset, nx, ny, periodic, rho0, buf.d_force_accum);
        } else {
            batched_curved_force_delta_kernel<false, false><<<grid, kCurvedBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_mask, nullptr, nullptr,
                buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                buf.d_curved_f_star_valid, buf.curved_cell_count, buf.d_diverged,
                b_offset, nx, ny, periodic, rho0, buf.d_force_accum);
        }
    }
}

void launch_batched_restore_curved_snapshot_masked(
    const BatchedCudaBuffers& buf,
    std::size_t snapshot_id,
    bool snap_curved_f_star_valid) {
    if (buf.curved_cell_count == 0) {
        return;
    }
    const CudaSnapshotSlot& slot = buf.snap_slots[snapshot_id];
    const std::size_t stride = buf.curved_cell_count * kCurvedStride2D;
    const dim3 grid(grid_dim_1d(std::max<std::size_t>(1, stride), kCurvedBlockSize),
                    static_cast<unsigned int>(buf.batch_size));
    batched_restore_curved_snapshot_masked_kernel<<<grid, kCurvedBlockSize, 0, buf.stream>>>(
        buf.d_curved_f_star_out, buf.d_curved_f_star_valid,
        slot.d_curved_f_star_out, buf.d_active_mask, stride,
        snap_curved_f_star_valid ? std::uint8_t{1} : std::uint8_t{0});
}

void launch_batched_clear_curved_valid_masked(const BatchedCudaBuffers& buf) {
    if (buf.d_curved_f_star_valid == nullptr || buf.curved_cell_count == 0) {
        return;
    }
    constexpr unsigned int kClearBlock = 64;
    const unsigned int grid = grid_dim_1d(buf.batch_size, kClearBlock);
    batched_clear_curved_valid_masked_kernel<<<grid, kClearBlock, 0, buf.stream>>>(
        buf.d_curved_f_star_valid, buf.d_active_mask, buf.batch_size);
}

} // namespace aero_rl::cuda
