#include "core/cuda/d2q9/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

__device__ Scalar pull_population(
    const Scalar* f_curr,
    const std::uint8_t* mask,
    BoundaryCondition bc,
    std::ptrdiff_t nx,
    std::ptrdiff_t ny,
    std::size_t n,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::size_t dst,
    int i) {
    std::ptrdiff_t sx = x - kCx[i];
    std::ptrdiff_t sy = y - kCy[i];

    if (bc == BoundaryCondition::Periodic) {
        sx = (sx + nx) % nx;
        sy = (sy + ny) % ny;
    } else if (bc == BoundaryCondition::ClosedBox) {
        if (sx < 0 || sx >= nx || sy < 0 || sy >= ny) {
            return f_curr[static_cast<std::size_t>(kOpp[i]) * n + dst];
        }
    } else {
        if (sx < 0 || sx >= nx) {
            return f_curr[static_cast<std::size_t>(i) * n + dst];
        }
        if (sy < 0 || sy >= ny) {
            if (bc == BoundaryCondition::ChannelNoSlip) {
                return f_curr[static_cast<std::size_t>(kOpp[i]) * n + dst];
            }
            const auto slip_src = static_cast<std::size_t>(y * nx + sx);
            return (mask[slip_src] != 0)
                       ? f_curr[static_cast<std::size_t>(kOpp[i]) * n + dst]
                       : f_curr[static_cast<std::size_t>(kFlipY[i]) * n + slip_src];
        }
    }

    const auto src = static_cast<std::size_t>(sy * nx + sx);
    if (mask[src] != 0) {
        return f_curr[static_cast<std::size_t>(kOpp[i]) * n + dst];
    }
    return f_curr[static_cast<std::size_t>(i) * n + src];
}

__global__ void init_equilibrium_kernel(
    Scalar* f_curr, Scalar* rho, Scalar* ux, Scalar* uy,
    const std::uint8_t* mask, std::size_t n, Scalar rho0, Scalar u_inlet) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const Scalar ux_init = (mask[idx] != 0) ? 0.0f : u_inlet;
    write_equilibrium(f_curr, rho, ux, uy, n, idx, rho0, ux_init, 0.0f);
}

__global__ void apply_mask_kernel(
    Scalar* f_curr, Scalar* rho, Scalar* ux, Scalar* uy,
    std::uint8_t* mask, const std::uint8_t* mask_staging, std::size_t n, Scalar rho0) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const std::uint8_t new_solid = (mask_staging[idx] != 0) ? 1 : 0;
    const std::uint8_t old_solid = mask[idx];
    mask[idx] = new_solid;
    if (new_solid != 0 || old_solid != 0) {
        write_equilibrium(f_curr, rho, ux, uy, n, idx, rho0, 0.0f, 0.0f);
    }
}

__global__ void collide_kernel(
    Scalar* f_curr, const Scalar* rho_arr, const Scalar* ux_arr, const Scalar* uy_arr,
    const std::uint8_t* mask, std::size_t n, Scalar wp, Scalar wm) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n || mask[idx] != 0) {
        return;
    }

    const Scalar rho = rho_arr[idx];
    const Scalar ux = ux_arr[idx];
    const Scalar uy = uy_arr[idx];
    const Scalar u_sq_term = 1.0f - 1.5f * (ux * ux + uy * uy);

    const Scalar f0 = f_curr[idx];
    f_curr[idx] = f0 - wp * (f0 - kW[0] * rho * u_sq_term);

    // Unified TRT/BGK symmetric (+) and antisymmetric (-) opposite-pair collision.
    constexpr int kPairA[4] = {1, 2, 5, 6};
    constexpr int kPairB[4] = {3, 4, 7, 8};
    for (int p = 0; p < 4; ++p) {
        const int i = kPairA[p];
        const int opp = kPairB[p];
        const std::size_t off_i = static_cast<std::size_t>(i) * n + idx;
        const std::size_t off_o = static_cast<std::size_t>(opp) * n + idx;

        const Scalar fi = f_curr[off_i];
        const Scalar fo = f_curr[off_o];
        const Scalar cu = static_cast<Scalar>(kCx[i]) * ux + static_cast<Scalar>(kCy[i]) * uy;

        const Scalar w_rho = kW[i] * rho;
        const Scalar d_plus = wp * (0.5f * (fi + fo) - w_rho * (u_sq_term + 4.5f * cu * cu));
        const Scalar d_minus = wm * (0.5f * (fi - fo) - w_rho * (3.0f * cu));

        f_curr[off_i] = fi - d_plus - d_minus;
        f_curr[off_o] = fo - d_plus + d_minus;
    }
}

__global__ void stream_and_macro_kernel(
    const Scalar* f_curr, Scalar* f_next,
    Scalar* rho_arr, Scalar* ux_arr, Scalar* uy_arr,
    const std::uint8_t* mask, int* d_diverged,
    std::size_t nx, std::size_t ny, BoundaryCondition bc, Scalar rho0) {
    const std::size_t n = nx * ny;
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

    const auto x = static_cast<std::ptrdiff_t>(idx % nx);
    const auto y = static_cast<std::ptrdiff_t>(idx / nx);
    Scalar f_local[kQ];
    f_local[0] = f_curr[idx];
    f_next[idx] = f_local[0];
    for (int i = 1; i < kQ; ++i) {
        f_local[i] = pull_population(
            f_curr, mask, bc, static_cast<std::ptrdiff_t>(nx),
            static_cast<std::ptrdiff_t>(ny), n, x, y, idx, i);
        f_next[static_cast<std::size_t>(i) * n + idx] = f_local[i];
    }

    // Channel inlet/outlet columns update macro fields after Zou-He reconstructs incoming f_i.
    const bool is_channel_io =
        (bc == BoundaryCondition::ChannelFreeSlip || bc == BoundaryCondition::ChannelNoSlip) &&
        (x == 0 || x == static_cast<std::ptrdiff_t>(nx - 1));
    if (!is_channel_io) {
        update_cell_macro(f_local, rho_arr, ux_arr, uy_arr, d_diverged, idx);
    }
}

} // namespace

void launch_init_equilibrium(const CudaBuffers& buf, Scalar rho0, Scalar u_inlet) {
    init_equilibrium_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, buf.num_cells, rho0, u_inlet);
}

void launch_apply_mask(const CudaBuffers& buf, Scalar rho0) {
    apply_mask_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy,
        buf.d_mask, buf.d_mask_staging, buf.num_cells, rho0);
}

void launch_collide(const CudaBuffers& buf, Scalar omega_plus, Scalar omega_minus) {
    collide_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
        buf.num_cells, omega_plus, omega_minus);
}

void launch_stream_and_macro(const CudaBuffers& buf, BoundaryCondition boundary, Scalar rho0) {
    stream_and_macro_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy,
        buf.d_mask, buf.d_diverged, buf.nx, buf.ny, boundary, rho0);
}

} // namespace aero_rl::cuda
