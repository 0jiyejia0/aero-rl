#include "core/cuda/d2q9/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

// Stationary half-way bounce-back: dF = 2 * c_i * f_opp(xf, t) on fluid->obstacle links.
__device__ void cell_obstacle_force(
    const Scalar* f_curr,
    const std::uint8_t* mask,
    std::size_t nx,
    std::size_t ny,
    std::size_t idx,
    bool periodic,
    double& fx_out,
    double& fy_out) {
    const std::size_t n = nx * ny;
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(ny);
    const auto x = static_cast<std::ptrdiff_t>(idx % nx);
    const auto y = static_cast<std::ptrdiff_t>(idx / nx);

    for (int i = 1; i < kQ; ++i) {
        std::ptrdiff_t nb_x = x + kCx[i];
        std::ptrdiff_t nb_y = y + kCy[i];
        if (periodic) {
            nb_x = (nb_x + nx_s) % nx_s;
            nb_y = (nb_y + ny_s) % ny_s;
        } else if (nb_x < 0 || nb_x >= nx_s || nb_y < 0 || nb_y >= ny_s) {
            continue;
        }
        const auto nb_cell = static_cast<std::size_t>(nb_y * nx_s + nb_x);
        if (mask[nb_cell] != 0) {
            const double f_bounce =
                static_cast<double>(f_curr[static_cast<std::size_t>(kOpp[i]) * n + idx]);
            fx_out += 2.0 * static_cast<double>(kCx[i]) * f_bounce;
            fy_out += 2.0 * static_cast<double>(kCy[i]) * f_bounce;
        }
    }
}

__global__ void momentum_exchange_force_kernel(
    const Scalar* f_curr, const std::uint8_t* mask,
    std::size_t nx, std::size_t ny, bool periodic, double* d_force_accum) {
    __shared__ double s_fx[kBlockSize];
    __shared__ double s_fy[kBlockSize];

    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double local_fx = 0.0;
    double local_fy = 0.0;
    if (idx < nx * ny && mask[idx] == 0) {
        cell_obstacle_force(f_curr, mask, nx, ny, idx, periodic, local_fx, local_fy);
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
    const Scalar* rho, const std::uint8_t* mask, std::size_t n, double* d_mass_accum) {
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

} // namespace

void launch_momentum_exchange_forces(const CudaBuffers& buf, BoundaryCondition boundary) {
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    momentum_exchange_force_kernel<<<grid, kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_mask, buf.nx, buf.ny, periodic, buf.d_force_accum);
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
