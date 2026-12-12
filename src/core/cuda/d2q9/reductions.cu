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

template <bool kMovingWall>
__global__ void momentum_exchange_wrench_kernel(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    std::size_t nx,
    std::size_t ny,
    bool periodic,
    Scalar rho0,
    double ref_x,
    double ref_y,
    double* __restrict__ d_wrench_accum) {
    __shared__ double s_fx[kBlockSize];
    __shared__ double s_fy[kBlockSize];
    __shared__ double s_mz[kBlockSize];

    const std::size_t n = nx * ny;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double local_fx = 0.0;
    double local_fy = 0.0;
    double local_mz = 0.0;

    if (idx < n && mask[idx] == 0) {
        const auto nx_s = static_cast<std::ptrdiff_t>(nx);
        const auto ny_s = static_cast<std::ptrdiff_t>(ny);
        const auto x = static_cast<std::ptrdiff_t>(idx % nx);
        const auto y = static_cast<std::ptrdiff_t>(idx / nx);
        const double rho0_d = static_cast<double>(rho0);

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
            if (mask[nb_cell] == 0) {
                continue;
            }
            const double cx_d = static_cast<double>(kCx[i]);
            const double cy_d = static_cast<double>(kCy[i]);
            double transfer =
                2.0 * static_cast<double>(f_curr[static_cast<std::size_t>(kOpp[i]) * n + idx]);
            if constexpr (kMovingWall) {
                const double cu_w = cx_d * static_cast<double>(wall_ux[nb_cell]) +
                                    cy_d * static_cast<double>(wall_uy[nb_cell]);
                transfer += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
            }
            const double dfx = cx_d * transfer;
            const double dfy = cy_d * transfer;
            const double rx = (static_cast<double>(x) + 0.5 * cx_d) - ref_x;
            const double ry = (static_cast<double>(y) + 0.5 * cy_d) - ref_y;
            local_fx += dfx;
            local_fy += dfy;
            local_mz += rx * dfy - ry * dfx;
        }
    }

    const unsigned int tid = threadIdx.x;
    s_fx[tid] = local_fx;
    s_fy[tid] = local_fy;
    s_mz[tid] = local_mz;
    __syncthreads();

    for (unsigned int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_fx[tid] += s_fx[tid + stride];
            s_fy[tid] += s_fy[tid + stride];
            s_mz[tid] += s_mz[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&d_wrench_accum[0], s_fx[0]);
        atomicAdd(&d_wrench_accum[1], s_fy[0]);
        atomicAdd(&d_wrench_accum[5], s_mz[0]);
    }
}

// Per-part 2D wrench reduction into a 12 KB L2-resident [256][6] buffer.
// Coalesces links per thread, skips >95% non-surface warps via __ballot_sync, and applies
// 32x warp-shuffle reduction for uniform-part warps before issuing global atomicAdd.
template <bool kMovingWall>
__global__ void momentum_exchange_body_wrenches_kernel(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    std::size_t nx,
    std::size_t ny,
    bool periodic,
    Scalar rho0,
    double ref_x,
    double ref_y,
    double* __restrict__ d_body_wrenches) {
    const std::size_t n = nx * ny;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::uint8_t cur_id = 0;
    double local_fx = 0.0;
    double local_fy = 0.0;
    double local_mz = 0.0;

    if (idx < n && mask[idx] == 0) {
        const auto nx_s = static_cast<std::ptrdiff_t>(nx);
        const auto ny_s = static_cast<std::ptrdiff_t>(ny);
        const auto x = static_cast<std::ptrdiff_t>(idx % nx);
        const auto y = static_cast<std::ptrdiff_t>(idx / nx);
        const double rho0_d = static_cast<double>(rho0);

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
            const std::uint8_t bid = mask[nb_cell];
            if (bid == 0) {
                continue;
            }
            const double cx_d = static_cast<double>(kCx[i]);
            const double cy_d = static_cast<double>(kCy[i]);
            double transfer =
                2.0 * static_cast<double>(f_curr[static_cast<std::size_t>(kOpp[i]) * n + idx]);
            if constexpr (kMovingWall) {
                const double cu_w = cx_d * static_cast<double>(wall_ux[nb_cell]) +
                                    cy_d * static_cast<double>(wall_uy[nb_cell]);
                transfer += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
            }
            const double dfx = cx_d * transfer;
            const double dfy = cy_d * transfer;
            const double rx = (static_cast<double>(x) + 0.5 * cx_d) - ref_x;
            const double ry = (static_cast<double>(y) + 0.5 * cy_d) - ref_y;
            const double dmz = rx * dfy - ry * dfx;
            if (cur_id == 0 || cur_id == bid) {
                cur_id = bid;
                local_fx += dfx;
                local_fy += dfy;
                local_mz += dmz;
            } else {
                double* dst = d_body_wrenches + static_cast<std::size_t>(bid) * 6;
                atomicAdd(&dst[0], dfx);
                atomicAdd(&dst[1], dfy);
                atomicAdd(&dst[5], dmz);
            }
        }
    }

    const unsigned int active_ballot = __ballot_sync(0xffffffffu, cur_id != 0);
    if (active_ballot == 0u) {
        return;
    }
    const int first_lane = __ffs(static_cast<int>(active_ballot)) - 1;
    const unsigned int ref_id =
        __shfl_sync(0xffffffffu, static_cast<unsigned int>(cur_id), first_lane);
    const bool uniform_id = (__all_sync(0xffffffffu, cur_id == 0 || cur_id == ref_id) != 0);

    if (uniform_id) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_fx += __shfl_down_sync(0xffffffffu, local_fx, offset);
            local_fy += __shfl_down_sync(0xffffffffu, local_fy, offset);
            local_mz += __shfl_down_sync(0xffffffffu, local_mz, offset);
        }
        if ((threadIdx.x & 31U) == 0U) {
            double* dst = d_body_wrenches + static_cast<std::size_t>(ref_id) * 6;
            atomicAdd(&dst[0], local_fx);
            atomicAdd(&dst[1], local_fy);
            atomicAdd(&dst[5], local_mz);
        }
    } else if (cur_id != 0) {
        double* dst = d_body_wrenches + static_cast<std::size_t>(cur_id) * 6;
        atomicAdd(&dst[0], local_fx);
        atomicAdd(&dst[1], local_fy);
        atomicAdd(&dst[5], local_mz);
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

void launch_momentum_exchange_wrench(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    if (has_wall_velocity) {
        momentum_exchange_wrench_kernel<true><<<grid, kBlockSize, 0, buf.stream>>>(
            buf.d_f_curr, buf.d_mask, buf.d_wall_ux, buf.d_wall_uy,
            buf.nx, buf.ny, periodic, rho0, ref_x, ref_y, buf.d_wrench_accum);
    } else {
        momentum_exchange_wrench_kernel<false><<<grid, kBlockSize, 0, buf.stream>>>(
            buf.d_f_curr, buf.d_mask, nullptr, nullptr,
            buf.nx, buf.ny, periodic, rho0, ref_x, ref_y, buf.d_wrench_accum);
    }
}

void launch_momentum_exchange_body_wrenches(
    const CudaBuffers& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    if (has_wall_velocity) {
        momentum_exchange_body_wrenches_kernel<true><<<grid, kBlockSize, 0, buf.stream>>>(
            buf.d_f_curr, buf.d_mask, buf.d_wall_ux, buf.d_wall_uy,
            buf.nx, buf.ny, periodic, rho0, ref_x, ref_y, buf.d_body_wrenches);
    } else {
        momentum_exchange_body_wrenches_kernel<false><<<grid, kBlockSize, 0, buf.stream>>>(
            buf.d_f_curr, buf.d_mask, nullptr, nullptr,
            buf.nx, buf.ny, periodic, rho0, ref_x, ref_y, buf.d_body_wrenches);
    }
}

void launch_total_mass(const CudaBuffers& buf) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    total_mass_kernel<<<grid, kBlockSize, 0, buf.stream>>>(
        buf.d_rho, buf.d_mask, buf.num_cells, buf.d_mass_accum);
}

} // namespace aero_rl::cuda
