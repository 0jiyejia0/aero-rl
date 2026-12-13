#include "core/cuda/d2q9/kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

inline constexpr std::size_t kCurvedStride2D = static_cast<std::size_t>(kQ - 1);

template <bool kMovingWall>
__device__ inline Scalar bouzidi_incoming_pop_2d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    bool periodic,
    Scalar rho0,
    int nx,
    int ny,
    std::size_t n,
    std::size_t xf,
    int x,
    int y,
    int dir_out,
    Scalar q) {
    const int dir_in = kOpp[dir_out];
    const Scalar f_out_xf = f_curr[static_cast<std::size_t>(dir_out) * n + xf];

    Scalar ladd_base = 0.0f;
    if constexpr (kMovingWall) {
        int xs_x = x + kCx[dir_out];
        int xs_y = y + kCy[dir_out];
        if (periodic) {
            if (xs_x < 0) xs_x = nx - 1;
            else if (xs_x >= nx) xs_x = 0;
            if (xs_y < 0) xs_y = ny - 1;
            else if (xs_y >= ny) xs_y = 0;
        }
        const std::size_t xs =
            static_cast<std::size_t>(xs_y) * static_cast<std::size_t>(nx) +
            static_cast<std::size_t>(xs_x);
        const Scalar cu_in = static_cast<Scalar>(kCx[dir_in]) * wall_ux[xs] +
                             static_cast<Scalar>(kCy[dir_in]) * wall_uy[xs];
        ladd_base = (6.0f * kW[dir_in]) * rho0 * cu_in;
    }

    int ff_x = x - kCx[dir_out];
    int ff_y = y - kCy[dir_out];
    bool xff_valid = true;
    if (periodic) {
        if (ff_x < 0) ff_x = nx - 1;
        else if (ff_x >= nx) ff_x = 0;
        if (ff_y < 0) ff_y = ny - 1;
        else if (ff_y >= ny) ff_y = 0;
    } else if (ff_x < 0 || ff_x >= nx || ff_y < 0 || ff_y >= ny) {
        xff_valid = false;
    }

    std::size_t xff = 0;
    if (xff_valid) {
        xff = static_cast<std::size_t>(ff_y) * static_cast<std::size_t>(nx) +
              static_cast<std::size_t>(ff_x);
        if (mask[xff] != 0) {
            xff_valid = false;
        }
    }

    if (!xff_valid) {
        return f_out_xf + ladd_base;
    }
    if (q < 0.5f) {
        const Scalar two_q = 2.0f * q;
        return two_q * f_out_xf +
               (1.0f - two_q) * f_curr[static_cast<std::size_t>(dir_out) * n + xff] +
               ladd_base;
    }
    const Scalar inv_2q = 0.5f / q;
    return inv_2q * f_out_xf +
           (1.0f - inv_2q) * f_curr[static_cast<std::size_t>(dir_in) * n + xf] +
           inv_2q * ladd_base;
}

template <BoundaryCondition kBC, bool kMovingWall, int kDir>
__device__ inline Scalar pull_dir_curved_2d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ q_row,
    Scalar rho0,
    Scalar u_inlet,
    int nx,
    int ny,
    std::size_t n,
    int x,
    int y,
    std::size_t idx) {
    constexpr int dir_out = kOpp[kDir];
    const Scalar q = q_row[dir_out - 1];
    if (q > 0.0f) {
        constexpr bool kPeriodic = (kBC == BoundaryCondition::Periodic);
        return bouzidi_incoming_pop_2d<kMovingWall>(
            f_curr, mask, wall_ux, wall_uy, kPeriodic, rho0, nx, ny, n, idx, x, y, dir_out, q);
    }
    return pull_dir_2d<kBC, kMovingWall, kDir>(
        f_curr, mask, wall_ux, wall_uy, rho0, u_inlet, nx, ny, n, x, y, idx);
}

template <BoundaryCondition kBC, bool kMovingWall>
__device__ inline void pull_and_bc_curved_2d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ q_row,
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
    f2 = pull_dir_curved_2d<kBC, kMovingWall, 2>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
    f4 = pull_dir_curved_2d<kBC, kMovingWall, 4>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);

    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip ||
         kBC == BoundaryCondition::ChannelNoSlip ||
         kBC == BoundaryCondition::ChannelMovingGround);
    if constexpr (kIsChannel) {
        if (x > 0) {
            f1 = pull_dir_curved_2d<kBC, kMovingWall, 1>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
            f5 = pull_dir_curved_2d<kBC, kMovingWall, 5>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
            f8 = pull_dir_curved_2d<kBC, kMovingWall, 8>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        }
        if (x < nx - 1) {
            f3 = pull_dir_curved_2d<kBC, kMovingWall, 3>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
            f6 = pull_dir_curved_2d<kBC, kMovingWall, 6>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
            f7 = pull_dir_curved_2d<kBC, kMovingWall, 7>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        }
        if (x == 0) {
            apply_west_inlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, u_inlet);
        } else if (x == nx - 1) {
            apply_east_outlet_2d(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho0);
        }
    } else {
        f1 = pull_dir_curved_2d<kBC, kMovingWall, 1>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        f3 = pull_dir_curved_2d<kBC, kMovingWall, 3>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        f5 = pull_dir_curved_2d<kBC, kMovingWall, 5>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        f6 = pull_dir_curved_2d<kBC, kMovingWall, 6>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        f7 = pull_dir_curved_2d<kBC, kMovingWall, 7>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
        f8 = pull_dir_curved_2d<kBC, kMovingWall, 8>(f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx);
    }
}

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
__global__ void curved_pull_bc_macro_collide_kernel(
    const Scalar* __restrict__ f_curr,
    Scalar* __restrict__ f_next,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const std::size_t* __restrict__ curved_cells,
    const Scalar* __restrict__ curved_q,
    std::size_t n_curved,
    int* __restrict__ d_diverged,
    int nx,
    int ny,
    Scalar rho0,
    Scalar u_inlet,
    CollideParams params) {
    const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= n_curved) {
        return;
    }
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t idx = curved_cells[m];
    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    const Scalar* q_row = curved_q + m * kCurvedStride2D;

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    pull_and_bc_curved_2d<kBC, kMovingWall>(
        f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx,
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

template <BoundaryCondition kBC, bool kMovingWall>
__global__ void curved_epilogue_pull_macro_kernel(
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
    std::size_t n_curved,
    int* __restrict__ d_diverged,
    int nx,
    int ny,
    Scalar rho0,
    Scalar u_inlet) {
    const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= n_curved) {
        return;
    }
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t idx = curved_cells[m];
    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(idx / static_cast<std::size_t>(nx));
    const std::size_t base = m * kCurvedStride2D;
    const Scalar* q_row = curved_q + base;

    #pragma unroll
    for (int i = 1; i < kQ; ++i) {
        if (q_row[i - 1] > 0.0f) {
            curved_f_star_out[base + static_cast<std::size_t>(i - 1)] =
                f_curr[static_cast<std::size_t>(i) * n + idx];
        }
    }

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    pull_and_bc_curved_2d<kBC, kMovingWall>(
        f_curr, mask, wall_ux, wall_uy, q_row, rho0, u_inlet, nx, ny, n, x, y, idx,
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

template <bool kMovingWall, bool kFromPostCollision>
__global__ void curved_force_delta_kernel(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const std::size_t* __restrict__ curved_cells,
    const Scalar* __restrict__ curved_q,
    const Scalar* __restrict__ curved_f_star_out,
    std::size_t n_curved,
    int nx,
    int ny,
    bool periodic,
    Scalar rho0,
    double* __restrict__ d_force_accum) {
    __shared__ double s_fx[kBlockSize];
    __shared__ double s_fy[kBlockSize];

    const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double lfx = 0.0;
    double lfy = 0.0;

    if (m < n_curved) {
        const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
        const std::size_t xf = curved_cells[m];
        const int x = static_cast<int>(xf % static_cast<std::size_t>(nx));
        const int y = static_cast<int>(xf / static_cast<std::size_t>(nx));
        const std::size_t base = m * kCurvedStride2D;
        const Scalar* q_row = curved_q + base;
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
                const double cu_w = cx_d * static_cast<double>(wall_ux[xs]) +
                                    cy_d * static_cast<double>(wall_uy[xs]);
                ladd = 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
            }
            double t_hw = 0.0;
            double t_bz = 0.0;
            if constexpr (kFromPostCollision) {
                const double f_out =
                    static_cast<double>(f_curr[static_cast<std::size_t>(i) * n + xf]);
                const double f_in = static_cast<double>(bouzidi_incoming_pop_2d<kMovingWall>(
                    f_curr, mask, wall_ux, wall_uy, periodic, rho0, nx, ny, n, xf, x, y, i, q));
                t_hw = 2.0 * f_out - ladd;
                t_bz = f_out + f_in;
            } else {
                const double f_in =
                    static_cast<double>(f_curr[static_cast<std::size_t>(kOpp[i]) * n + xf]);
                const double f_out = static_cast<double>(
                    curved_f_star_out[base + static_cast<std::size_t>(i - 1)]);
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

template <bool kMovingWall, bool kPerBody>
__global__ void curved_wrench_delta_kernel(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const std::size_t* __restrict__ curved_cells,
    const Scalar* __restrict__ curved_q,
    const Scalar* __restrict__ curved_f_star_out,
    std::size_t n_curved,
    int nx,
    int ny,
    bool periodic,
    Scalar rho0,
    double ref_x,
    double ref_y,
    double* __restrict__ d_out) {
    const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= n_curved) {
        return;
    }
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t xf = curved_cells[m];
    const int x = static_cast<int>(xf % static_cast<std::size_t>(nx));
    const int y = static_cast<int>(xf / static_cast<std::size_t>(nx));
    const std::size_t base = m * kCurvedStride2D;
    const Scalar* q_row = curved_q + base;
    const double rho0_d = static_cast<double>(rho0);

    double lfx = 0.0;
    double lfy = 0.0;
    double lmz = 0.0;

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
        const double f_in =
            static_cast<double>(f_curr[static_cast<std::size_t>(kOpp[i]) * n + xf]);
        const double f_out =
            static_cast<double>(curved_f_star_out[base + static_cast<std::size_t>(i - 1)]);
        double t_hw = 2.0 * f_in;
        if constexpr (kMovingWall) {
            const double cu_w = cx_d * static_cast<double>(wall_ux[xs]) +
                                cy_d * static_cast<double>(wall_uy[xs]);
            t_hw += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
        }
        const double t_bz = f_out + f_in;
        const double q_d = static_cast<double>(q);

        const double dfx_hw = cx_d * t_hw, dfy_hw = cy_d * t_hw;
        const double rx_hw = (static_cast<double>(x) + 0.5 * cx_d) - ref_x;
        const double ry_hw = (static_cast<double>(y) + 0.5 * cy_d) - ref_y;

        const double dfx_bz = cx_d * t_bz, dfy_bz = cy_d * t_bz;
        const double rx_bz = (static_cast<double>(x) + q_d * cx_d) - ref_x;
        const double ry_bz = (static_cast<double>(y) + q_d * cy_d) - ref_y;

        const double d_fx = dfx_bz - dfx_hw;
        const double d_fy = dfy_bz - dfy_hw;
        const double d_mz = (rx_bz * dfy_bz - ry_bz * dfx_bz) - (rx_hw * dfy_hw - ry_hw * dfx_hw);
        if constexpr (kPerBody) {
            double* dst = d_out + static_cast<std::size_t>(mask[xs]) * 6;
            atomicAdd(&dst[0], d_fx);
            atomicAdd(&dst[1], d_fy);
            atomicAdd(&dst[5], d_mz);
        } else {
            lfx += d_fx;
            lfy += d_fy;
            lmz += d_mz;
        }
    }

    if constexpr (!kPerBody) {
        atomicAdd(&d_out[0], lfx);
        atomicAdd(&d_out[1], lfy);
        atomicAdd(&d_out[5], lmz);
    }
}

template <CollisionMode kMode, bool kMovingWall>
void dispatch_curved_fused_bc(
    const CudaBuffers& buf, BoundaryCondition bc, Scalar rho0, Scalar u_inlet,
    const CollideParams& params) {
    const unsigned int grid = grid_dim_1d(buf.curved_cell_count, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            curved_pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.curved_cell_count,
                    buf.d_diverged, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ChannelNoSlip:
            curved_pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.curved_cell_count,
                    buf.d_diverged, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::Periodic:
            curved_pull_bc_macro_collide_kernel<kMode, BoundaryCondition::Periodic, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.curved_cell_count,
                    buf.d_diverged, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ClosedBox:
            curved_pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ClosedBox, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.curved_cell_count,
                    buf.d_diverged, nx, ny, rho0, u_inlet, params);
            break;
        case BoundaryCondition::ChannelMovingGround:
            curved_pull_bc_macro_collide_kernel<kMode, BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy,
                    buf.d_curved_cells, buf.d_curved_q, buf.curved_cell_count,
                    buf.d_diverged, nx, ny, rho0, u_inlet, params);
            break;
    }
}

template <bool kMovingWall>
void dispatch_curved_epilogue_bc(
    const CudaBuffers& buf, BoundaryCondition bc, Scalar rho0, Scalar u_inlet) {
    const unsigned int grid = grid_dim_1d(buf.curved_cell_count, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            curved_epilogue_pull_macro_kernel<BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_curved_cells, buf.d_curved_q,
                    buf.d_curved_f_star_out, buf.curved_cell_count, buf.d_diverged,
                    nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ChannelNoSlip:
            curved_epilogue_pull_macro_kernel<BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_curved_cells, buf.d_curved_q,
                    buf.d_curved_f_star_out, buf.curved_cell_count, buf.d_diverged,
                    nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::Periodic:
            curved_epilogue_pull_macro_kernel<BoundaryCondition::Periodic, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_curved_cells, buf.d_curved_q,
                    buf.d_curved_f_star_out, buf.curved_cell_count, buf.d_diverged,
                    nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ClosedBox:
            curved_epilogue_pull_macro_kernel<BoundaryCondition::ClosedBox, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_curved_cells, buf.d_curved_q,
                    buf.d_curved_f_star_out, buf.curved_cell_count, buf.d_diverged,
                    nx, ny, rho0, u_inlet);
            break;
        case BoundaryCondition::ChannelMovingGround:
            curved_epilogue_pull_macro_kernel<BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
                    buf.d_mask, wux, wuy, buf.d_curved_cells, buf.d_curved_q,
                    buf.d_curved_f_star_out, buf.curved_cell_count, buf.d_diverged,
                    nx, ny, rho0, u_inlet);
            break;
    }
}

} // namespace

void launch_curved_fused_pull_collide(
    const CudaBuffers& buf, CollisionMode mode, BoundaryCondition boundary,
    bool has_wall_velocity, Scalar rho0, Scalar u_inlet, const CollideParams& params) {
    if (buf.curved_cell_count == 0) {
        return;
    }
    if (has_wall_velocity) {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_curved_fused_bc<CollisionMode::Laminar, true>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Sponge:
                dispatch_curved_fused_bc<CollisionMode::Sponge, true>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Les:
                dispatch_curved_fused_bc<CollisionMode::Les, true>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::RR:
                dispatch_curved_fused_bc<CollisionMode::RR, true>(buf, boundary, rho0, u_inlet, params);
                break;
        }
    } else {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_curved_fused_bc<CollisionMode::Laminar, false>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Sponge:
                dispatch_curved_fused_bc<CollisionMode::Sponge, false>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::Les:
                dispatch_curved_fused_bc<CollisionMode::Les, false>(buf, boundary, rho0, u_inlet, params);
                break;
            case CollisionMode::RR:
                dispatch_curved_fused_bc<CollisionMode::RR, false>(buf, boundary, rho0, u_inlet, params);
                break;
        }
    }
}

void launch_curved_epilogue_pull_macro(
    const CudaBuffers& buf, BoundaryCondition boundary, bool has_wall_velocity,
    Scalar rho0, Scalar u_inlet) {
    if (buf.curved_cell_count == 0) {
        return;
    }
    if (has_wall_velocity) {
        dispatch_curved_epilogue_bc<true>(buf, boundary, rho0, u_inlet);
    } else {
        dispatch_curved_epilogue_bc<false>(buf, boundary, rho0, u_inlet);
    }
}

void launch_curved_force_delta(
    const CudaBuffers& buf, BoundaryCondition boundary, Scalar rho0,
    bool has_wall_velocity, bool from_post_collision) {
    if (buf.curved_cell_count == 0) {
        return;
    }
    const unsigned int grid = grid_dim_1d(buf.curved_cell_count, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    if (from_post_collision) {
        if (has_wall_velocity) {
            curved_force_delta_kernel<true, true><<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_mask, buf.d_wall_ux, buf.d_wall_uy,
                buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                buf.curved_cell_count, nx, ny, periodic, rho0, buf.d_force_accum);
        } else {
            curved_force_delta_kernel<false, true><<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_mask, nullptr, nullptr,
                buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                buf.curved_cell_count, nx, ny, periodic, rho0, buf.d_force_accum);
        }
    } else {
        if (has_wall_velocity) {
            curved_force_delta_kernel<true, false><<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_mask, buf.d_wall_ux, buf.d_wall_uy,
                buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                buf.curved_cell_count, nx, ny, periodic, rho0, buf.d_force_accum);
        } else {
            curved_force_delta_kernel<false, false><<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_mask, nullptr, nullptr,
                buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
                buf.curved_cell_count, nx, ny, periodic, rho0, buf.d_force_accum);
        }
    }
}

void launch_curved_wrench_delta(
    const CudaBuffers& buf, BoundaryCondition boundary, Scalar rho0,
    bool has_wall_velocity, double ref_x, double ref_y) {
    if (buf.curved_cell_count == 0) {
        return;
    }
    const unsigned int grid = grid_dim_1d(buf.curved_cell_count, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    if (has_wall_velocity) {
        curved_wrench_delta_kernel<true, false><<<grid, kBlockSize, 0, buf.stream>>>(
            buf.d_f_curr, buf.d_mask, buf.d_wall_ux, buf.d_wall_uy,
            buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
            buf.curved_cell_count, nx, ny, periodic, rho0, ref_x, ref_y, buf.d_wrench_accum);
    } else {
        curved_wrench_delta_kernel<false, false><<<grid, kBlockSize, 0, buf.stream>>>(
            buf.d_f_curr, buf.d_mask, nullptr, nullptr,
            buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
            buf.curved_cell_count, nx, ny, periodic, rho0, ref_x, ref_y, buf.d_wrench_accum);
    }
}

void launch_curved_body_wrenches_delta(
    const CudaBuffers& buf, BoundaryCondition boundary, Scalar rho0,
    bool has_wall_velocity, double ref_x, double ref_y) {
    if (buf.curved_cell_count == 0) {
        return;
    }
    const unsigned int grid = grid_dim_1d(buf.curved_cell_count, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    if (has_wall_velocity) {
        curved_wrench_delta_kernel<true, true><<<grid, kBlockSize, 0, buf.stream>>>(
            buf.d_f_curr, buf.d_mask, buf.d_wall_ux, buf.d_wall_uy,
            buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
            buf.curved_cell_count, nx, ny, periodic, rho0, ref_x, ref_y, buf.d_body_wrenches);
    } else {
        curved_wrench_delta_kernel<false, true><<<grid, kBlockSize, 0, buf.stream>>>(
            buf.d_f_curr, buf.d_mask, nullptr, nullptr,
            buf.d_curved_cells, buf.d_curved_q, buf.d_curved_f_star_out,
            buf.curved_cell_count, nx, ny, periodic, rho0, ref_x, ref_y, buf.d_body_wrenches);
    }
}

} // namespace aero_rl::cuda
