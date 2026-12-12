#include "core/cuda/d2q9/batched_kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

template <bool kMovingWall, bool kFromPostCollision>
__global__ void batched_momentum_exchange_force_kernel(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const int* __restrict__ d_diverged,
    std::size_t b_offset,
    std::size_t nx,
    std::size_t ny,
    bool periodic,
    Scalar rho0,
    double* __restrict__ d_force_accum) {
    const std::size_t b = b_offset + static_cast<std::size_t>(blockIdx.y);
    if (d_diverged[b] != 0) {
        return;
    }

    __shared__ double s_fx[kBlockSize];
    __shared__ double s_fy[kBlockSize];

    const std::size_t n = nx * ny;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t env_off = b * n;
    const std::uint8_t* mask_b = mask + env_off;

    double local_fx = 0.0;
    double local_fy = 0.0;
    if (idx < n && mask_b[idx] == 0) {
        const Scalar* f_curr_b = f_curr + b * static_cast<std::size_t>(kQ) * n;
        const Scalar* wux_b = kMovingWall ? (wall_ux + env_off) : nullptr;
        const Scalar* wuy_b = kMovingWall ? (wall_uy + env_off) : nullptr;
        cell_obstacle_force<kMovingWall, kFromPostCollision>(
            f_curr_b, mask_b, wux_b, wuy_b, nx, ny, idx, periodic, rho0, local_fx, local_fy);
    }

    const unsigned int tid = threadIdx.x;
    s_fx[tid] = local_fx;
    s_fy[tid] = local_fy;
    __syncthreads();

    for (unsigned int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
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

// One thread per environment slot updates device-side Welford force statistics in parallel,
// eliminating per-sample host-GPU synchronization across the entire sampling window.
__global__ void batched_accumulate_force_welford_kernel(
    const double* __restrict__ d_force_accum,
    double* __restrict__ d_force_stats,
    int* __restrict__ d_diverged,
    std::size_t b_offset,
    std::size_t b_count) {
    const std::size_t local_b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_b >= b_count) {
        return;
    }
    const std::size_t b = b_offset + local_b;
    if (d_diverged[b] != 0) {
        return;
    }
    const double fx = d_force_accum[2 * b + 0];
    const double fy = d_force_accum[2 * b + 1];
    if (!isfinite(fx) || !isfinite(fy)) {
        atomicOr(&d_diverged[b], 1);
        return;
    }

    double* stats = d_force_stats + 5 * b;
    const double k = stats[0] + 1.0;
    stats[0] = k;
    const double inv_k = 1.0 / k;

    const double dx = fx - stats[1];
    stats[1] += dx * inv_k;
    stats[3] += dx * (fx - stats[1]);

    const double dy = fy - stats[2];
    stats[2] += dy * inv_k;
    stats[4] += dy * (fy - stats[2]);
}

__global__ void batched_total_mass_kernel(
    const Scalar* __restrict__ rho,
    const std::uint8_t* __restrict__ mask,
    std::size_t n,
    double* __restrict__ d_mass_accum) {
    __shared__ double s_mass[kBlockSize];

    const std::size_t b = static_cast<std::size_t>(blockIdx.y);
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t env_off = b * n;
    const unsigned int tid = threadIdx.x;
    s_mass[tid] = (idx < n && mask[env_off + idx] == 0)
                      ? static_cast<double>(rho[env_off + idx])
                      : 0.0;
    __syncthreads();

    for (unsigned int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_mass[tid] += s_mass[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&d_mass_accum[b], s_mass[0]);
    }
}

template <bool kFromPostCollision>
void dispatch_batched_force_moving_wall(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    bool periodic,
    Scalar rho0,
    bool has_wall_velocity,
    std::size_t b_offset,
    std::size_t b_count) {
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize),
                    static_cast<unsigned int>(b_count));
    if (has_wall_velocity) {
        batched_momentum_exchange_force_kernel<true, kFromPostCollision>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_mask, buf.d_wall_ux, buf.d_wall_uy, buf.d_diverged,
                b_offset, buf.nx, buf.ny, periodic, rho0, buf.d_force_accum);
    } else {
        batched_momentum_exchange_force_kernel<false, kFromPostCollision>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                f_curr, buf.d_mask, nullptr, nullptr, buf.d_diverged,
                b_offset, buf.nx, buf.ny, periodic, rho0, buf.d_force_accum);
    }
}

} // namespace

void launch_batched_momentum_exchange_forces(
    const BatchedCudaBuffers& buf,
    const Scalar* f_curr,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool from_post_collision,
    std::size_t b_offset,
    std::size_t b_count) {
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    if (from_post_collision) {
        dispatch_batched_force_moving_wall<true>(
            buf, f_curr, periodic, rho0, has_wall_velocity, b_offset, b_count);
    } else {
        dispatch_batched_force_moving_wall<false>(
            buf, f_curr, periodic, rho0, has_wall_velocity, b_offset, b_count);
    }
}

void launch_batched_accumulate_force_welford(
    const BatchedCudaBuffers& buf, std::size_t b_offset, std::size_t b_count) {
    constexpr unsigned int kWelfordBlock = 64;
    const unsigned int grid = grid_dim_1d(b_count, kWelfordBlock);
    batched_accumulate_force_welford_kernel<<<grid, kWelfordBlock, 0, buf.stream>>>(
        buf.d_force_accum, buf.d_force_stats, buf.d_diverged, b_offset, b_count);
}

void launch_batched_total_mass(const BatchedCudaBuffers& buf) {
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize),
                    static_cast<unsigned int>(buf.batch_size));
    batched_total_mass_kernel<<<grid, kBlockSize, 0, buf.stream>>>(
        buf.d_rho, buf.d_mask, buf.num_cells, buf.d_mass_accum);
}

} // namespace aero_rl::cuda
