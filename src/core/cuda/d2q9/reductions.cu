#include "core/cuda/d2q9/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

template <bool kMovingWall, bool kFromPostCollision>
__global__ void momentum_exchange_force_kernel(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    std::size_t nx,
    std::size_t ny,
    bool periodic,
    Scalar rho0,
    double* __restrict__ d_force_accum) {
    __shared__ double s_fx[kBlockSize];
    __shared__ double s_fy[kBlockSize];

    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double local_fx = 0.0;
    double local_fy = 0.0;
    if (idx < nx * ny && mask[idx] == 0) {
        cell_obstacle_force<kMovingWall, kFromPostCollision>(
            f_curr, mask, wall_ux, wall_uy, nx, ny, idx, periodic, rho0, local_fx, local_fy);
    }

    // Shared-memory tree reduction in double precision, then one atomicAdd per block.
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
        atomicAdd(&d_force_accum[0], s_fx[0]);
        atomicAdd(&d_force_accum[1], s_fy[0]);
    }
}

__global__ void total_mass_kernel(
    const Scalar* __restrict__ rho,
    const std::uint8_t* __restrict__ mask,
    std::size_t n,
    double* __restrict__ d_mass_accum) {
    __shared__ double s_mass[kBlockSize];

    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned int tid = threadIdx.x;
    s_mass[tid] = (idx < n && mask[idx] == 0) ? static_cast<double>(rho[idx]) : 0.0;
    __syncthreads();

    for (unsigned int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_mass[tid] += s_mass[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(d_mass_accum, s_mass[0]);
    }
}

// Single-thread device Welford accumulator avoids per-sample host-GPU sync in sampling windows.
__global__ void accumulate_force_welford_kernel(
    const double* d_force_accum, double* d_force_stats, int* d_diverged) {
    if (*d_diverged != 0) {
        return;
    }
    const double fx = d_force_accum[0];
    const double fy = d_force_accum[1];
    if (!isfinite(fx) || !isfinite(fy)) {
        atomicOr(d_diverged, 1);
        return;
    }
    const double k = d_force_stats[0] + 1.0;
    d_force_stats[0] = k;
    const double inv_k = 1.0 / k;

    const double dx = fx - d_force_stats[1];
    d_force_stats[1] += dx * inv_k;
    d_force_stats[3] += dx * (fx - d_force_stats[1]);

    const double dy = fy - d_force_stats[2];
    d_force_stats[2] += dy * inv_k;
    d_force_stats[4] += dy * (fy - d_force_stats[2]);
}

template <bool kFromPostCollision>
void dispatch_force_moving_wall(
    const CudaBuffers& buf, bool periodic, Scalar rho0, bool has_wall_velocity) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    if (has_wall_velocity) {
        momentum_exchange_force_kernel<true, kFromPostCollision>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_mask, buf.d_wall_ux, buf.d_wall_uy,
                buf.nx, buf.ny, periodic, rho0, buf.d_force_accum);
    } else {
        momentum_exchange_force_kernel<false, kFromPostCollision>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_mask, nullptr, nullptr,
                buf.nx, buf.ny, periodic, rho0, buf.d_force_accum);
    }
}

} // namespace

void launch_momentum_exchange_forces(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool from_post_collision) {
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    if (from_post_collision) {
        dispatch_force_moving_wall<true>(buf, periodic, rho0, has_wall_velocity);
    } else {
        dispatch_force_moving_wall<false>(buf, periodic, rho0, has_wall_velocity);
    }
}

void launch_accumulate_force_welford(const CudaBuffers& buf) {
    accumulate_force_welford_kernel<<<1, 1, 0, buf.stream>>>(
        buf.d_force_accum, buf.d_force_stats, buf.d_diverged);
}

void launch_total_mass(const CudaBuffers& buf) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    total_mass_kernel<<<grid, kBlockSize, 0, buf.stream>>>(
        buf.d_rho, buf.d_mask, buf.num_cells, buf.d_mass_accum);
}

} // namespace aero_rl::cuda
