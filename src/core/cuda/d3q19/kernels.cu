#include "core/cuda/d3q19/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d3q19/device_ops.cuh"

namespace aero_rl::cuda::d3q19 {

namespace {

template <bool kMovingWall>
__device__ inline Scalar pull_population_3d(
    const Scalar* f_curr,
    const std::uint8_t* mask,
    const Scalar* wall_ux,
    const Scalar* wall_uy,
    const Scalar* wall_uz,
    BoundaryCondition bc,
    Scalar rho0,
    std::ptrdiff_t nx,
    std::ptrdiff_t ny,
    std::ptrdiff_t nz,
    std::size_t n,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::ptrdiff_t z,
    std::size_t dst,
    int i) {
    std::ptrdiff_t sx = x - kCx[i];
    std::ptrdiff_t sy = y - kCy[i];
    std::ptrdiff_t sz = z - kCz[i];

    if (bc == BoundaryCondition::Periodic) {
        sx = (sx + nx) % nx;
        sy = (sy + ny) % ny;
        sz = (sz + nz) % nz;
    } else if (bc == BoundaryCondition::ClosedBox) {
        if (sx < 0 || sx >= nx || sy < 0 || sy >= ny || sz < 0 || sz >= nz) {
            return f_curr[static_cast<std::size_t>(kOpp[i]) * n + dst];
        }
    } else {
        // Channel modes: West/East out-of-bounds entries are overwritten by Hecht-Harting BCs.
        if (sx < 0 || sx >= nx) {
            return f_curr[static_cast<std::size_t>(i) * n + dst];
        }
        if (sy < 0 || sy >= ny || sz < 0 || sz >= nz) {
            if (bc == BoundaryCondition::ChannelNoSlip) {
                return f_curr[static_cast<std::size_t>(kOpp[i]) * n + dst];
            }
            // Half-way specular free-slip on y/z lateral faces and double reflection on y+z edges.
            int pull_dir = i;
            if (sy < 0 || sy >= ny) {
                sy = y;
                pull_dir = kFlipY[pull_dir];
            }
            if (sz < 0 || sz >= nz) {
                sz = z;
                pull_dir = kFlipZ[pull_dir];
            }
            const auto slip_src = static_cast<std::size_t>((sz * ny + sy) * nx + sx);
            return (mask[slip_src] != 0)
                       ? f_curr[static_cast<std::size_t>(kOpp[i]) * n + dst]
                       : f_curr[static_cast<std::size_t>(pull_dir) * n + slip_src];
        }
    }

    const auto src = static_cast<std::size_t>((sz * ny + sy) * nx + sx);
    if (mask[src] != 0) {
        Scalar f_val = f_curr[static_cast<std::size_t>(kOpp[i]) * n + dst];
        if constexpr (kMovingWall) {
            // Ladd (1994) moving-wall correction using fixed rho0 (exact ZNMF for symmetric jets).
            const Scalar cu_w = static_cast<Scalar>(kCx[i]) * wall_ux[src] +
                                static_cast<Scalar>(kCy[i]) * wall_uy[src] +
                                static_cast<Scalar>(kCz[i]) * wall_uz[src];
            f_val += 6.0f * kW[i] * rho0 * cu_w;
        }
        return f_val;
    }
    return f_curr[static_cast<std::size_t>(i) * n + src];
}

__global__ void init_equilibrium_3d_kernel(
    Scalar* f_curr, Scalar* rho, Scalar* ux, Scalar* uy, Scalar* uz,
    const std::uint8_t* mask, std::size_t n, Scalar rho0, Scalar u_inlet) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const Scalar ux_init = (mask[idx] != 0) ? 0.0f : u_inlet;
    write_equilibrium_3d(f_curr, rho, ux, uy, uz, n, idx, rho0, ux_init, 0.0f, 0.0f);
}

__global__ void apply_mask_3d_kernel(
    Scalar* f_curr, Scalar* rho, Scalar* ux, Scalar* uy, Scalar* uz,
    std::uint8_t* mask, const std::uint8_t* mask_staging, std::size_t n, Scalar rho0) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const std::uint8_t new_solid = (mask_staging[idx] != 0) ? 1 : 0;
    const std::uint8_t old_solid = mask[idx];
    mask[idx] = new_solid;
    if (new_solid != 0 || old_solid != 0) {
        write_equilibrium_3d(f_curr, rho, ux, uy, uz, n, idx, rho0, 0.0f, 0.0f, 0.0f);
    }
}

__global__ void collide_3d_kernel(
    Scalar* f_curr, const Scalar* rho_arr,
    const Scalar* ux_arr, const Scalar* uy_arr, const Scalar* uz_arr,
    const std::uint8_t* mask, std::size_t n, Scalar wp, Scalar wm) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n || mask[idx] != 0) {
        return;
    }

    const Scalar rho = rho_arr[idx];
    const Scalar ux = ux_arr[idx];
    const Scalar uy = uy_arr[idx];
    const Scalar uz = uz_arr[idx];
    const Scalar u_sq_term = 1.0f - 1.5f * (ux * ux + uy * uy + uz * uz);

    const Scalar f0 = f_curr[idx];
    f_curr[idx] = f0 - wp * (f0 - kW[0] * rho * u_sq_term);

    // Unified TRT/BGK collision over the 9 opposite pairs (i, i + 1).
    #pragma unroll
    for (int i = 1; i < kQ; i += 2) {
        const std::size_t off_i = static_cast<std::size_t>(i) * n + idx;
        const std::size_t off_o = static_cast<std::size_t>(i + 1) * n + idx;
        const Scalar fi = f_curr[off_i];
        const Scalar fo = f_curr[off_o];
        const Scalar cu = static_cast<Scalar>(kCx[i]) * ux +
                          static_cast<Scalar>(kCy[i]) * uy +
                          static_cast<Scalar>(kCz[i]) * uz;

        const Scalar w_rho = kW[i] * rho;
        const Scalar d_plus = wp * (0.5f * (fi + fo) - w_rho * (u_sq_term + 4.5f * cu * cu));
        const Scalar d_minus = wm * (0.5f * (fi - fo) - w_rho * (3.0f * cu));

        f_curr[off_i] = fi - d_plus - d_minus;
        f_curr[off_o] = fo - d_plus + d_minus;
    }
}

// Laminar 3D TRT/BGK collision with quadratic east-outlet sponge zone (single-pass, zero LES work).
__global__ void collide_sponge_3d_kernel(
    Scalar* f_curr, const Scalar* rho_arr,
    const Scalar* ux_arr, const Scalar* uy_arr, const Scalar* uz_arr,
    const std::uint8_t* mask, std::size_t nx, std::size_t n,
    Scalar tau0, Scalar three_nu, Scalar wp_base, Scalar wm_base, Scalar trt_magic, bool is_trt,
    std::size_t sponge_x0, Scalar sponge_inv_w, Scalar sponge_strength) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n || mask[idx] != 0) {
        return;
    }

    Scalar wp = wp_base;
    Scalar wm = wm_base;
    const std::size_t x = idx % nx;
    if (x >= sponge_x0) {
        const Scalar s = static_cast<Scalar>(x - sponge_x0) * sponge_inv_w;
        const Scalar delta_tau = sponge_strength * s * s;
        wp = 1.0f / (tau0 + delta_tau);
        wm = is_trt ? (1.0f / (trt_magic / (three_nu + delta_tau) + 0.5f)) : wp;
    }

    const Scalar rho = rho_arr[idx];
    const Scalar ux = ux_arr[idx];
    const Scalar uy = uy_arr[idx];
    const Scalar uz = uz_arr[idx];
    const Scalar u_sq_term = 1.0f - 1.5f * (ux * ux + uy * uy + uz * uz);

    const Scalar f0 = f_curr[idx];
    f_curr[idx] = f0 - wp * (f0 - kW[0] * rho * u_sq_term);

    #pragma unroll
    for (int i = 1; i < kQ; i += 2) {
        const std::size_t off_i = static_cast<std::size_t>(i) * n + idx;
        const std::size_t off_o = static_cast<std::size_t>(i + 1) * n + idx;
        const Scalar fi = f_curr[off_i];
        const Scalar fo = f_curr[off_o];
        const Scalar cu = static_cast<Scalar>(kCx[i]) * ux +
                          static_cast<Scalar>(kCy[i]) * uy +
                          static_cast<Scalar>(kCz[i]) * uz;
        const Scalar w_rho = kW[i] * rho;
        const Scalar d_plus = wp * (0.5f * (fi + fo) - w_rho * (u_sq_term + 4.5f * cu * cu));
        const Scalar d_minus = wm * (0.5f * (fi - fo) - w_rho * (3.0f * cu));
        f_curr[off_i] = fi - d_plus - d_minus;
        f_curr[off_o] = fo - d_plus + d_minus;
    }
}

// Two-pass register-only 3D Smagorinsky LES collision with optional east-outlet sponge coupling.
// Pass 1 accumulates symmetric stress Pi_ab^neq without an f_local[19] array (avoids register spill);
// Pass 2 relaxes f0 and the 9 L1-hot opposite pairs using local (wp_eff, wm_eff).
__global__ void collide_les_3d_kernel(
    Scalar* f_curr, const Scalar* rho_arr,
    const Scalar* ux_arr, const Scalar* uy_arr, const Scalar* uz_arr,
    const std::uint8_t* mask, std::size_t nx, std::size_t n,
    Scalar tau0, Scalar three_nu, Scalar smag_coeff, Scalar trt_magic, bool is_trt,
    std::size_t sponge_x0, Scalar sponge_inv_w, Scalar sponge_strength) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n || mask[idx] != 0) {
        return;
    }

    const Scalar rho = rho_arr[idx];
    const Scalar ux = ux_arr[idx];
    const Scalar uy = uy_arr[idx];
    const Scalar uz = uz_arr[idx];
    const Scalar u_sq_term = 1.0f - 1.5f * (ux * ux + uy * uy + uz * uz);

    Scalar pi_xx = 0.0f;
    Scalar pi_yy = 0.0f;
    Scalar pi_zz = 0.0f;
    Scalar pi_xy = 0.0f;
    Scalar pi_xz = 0.0f;
    Scalar pi_yz = 0.0f;
    #pragma unroll
    for (int i = 1; i < kQ; i += 2) {
        const Scalar fi = f_curr[static_cast<std::size_t>(i) * n + idx];
        const Scalar fo = f_curr[static_cast<std::size_t>(i + 1) * n + idx];
        const Scalar cx = static_cast<Scalar>(kCx[i]);
        const Scalar cy = static_cast<Scalar>(kCy[i]);
        const Scalar cz = static_cast<Scalar>(kCz[i]);
        const Scalar cu = cx * ux + cy * uy + cz * uz;
        const Scalar two_fp_neq =
            (fi + fo) - 2.0f * kW[i] * rho * (u_sq_term + 4.5f * cu * cu);
        pi_xx += (cx * cx) * two_fp_neq;
        pi_yy += (cy * cy) * two_fp_neq;
        pi_zz += (cz * cz) * two_fp_neq;
        pi_xy += (cx * cy) * two_fp_neq;
        pi_xz += (cx * cz) * two_fp_neq;
        pi_yz += (cy * cz) * two_fp_neq;
    }

    const Scalar q_neq = sqrtf(
        pi_xx * pi_xx + pi_yy * pi_yy + pi_zz * pi_zz +
        2.0f * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz));
    const Scalar inv_rho = (rho > 0.0f) ? (1.0f / rho) : 0.0f;
    // Rationalized root avoids float32 cancellation in (tau_eff - 0.5) = 3*nu + delta_tau.
    const Scalar smag_term = smag_coeff * q_neq * inv_rho;
    const Scalar root = sqrtf(tau0 * tau0 + smag_term);
    Scalar delta_tau = smag_term / (2.0f * (tau0 + root));
    if (sponge_strength > 0.0f) {
        const std::size_t x = idx % nx;
        if (x >= sponge_x0) {
            const Scalar s = static_cast<Scalar>(x - sponge_x0) * sponge_inv_w;
            delta_tau += sponge_strength * s * s;
        }
    }
    const Scalar wp_eff = 1.0f / (tau0 + delta_tau);
    const Scalar wm_eff = is_trt
        ? (1.0f / (trt_magic / (three_nu + delta_tau) + 0.5f))
        : wp_eff;

    const Scalar f0 = f_curr[idx];
    f_curr[idx] = f0 - wp_eff * (f0 - kW[0] * rho * u_sq_term);
    #pragma unroll
    for (int i = 1; i < kQ; i += 2) {
        const std::size_t off_i = static_cast<std::size_t>(i) * n + idx;
        const std::size_t off_o = static_cast<std::size_t>(i + 1) * n + idx;
        const Scalar fi = f_curr[off_i];
        const Scalar fo = f_curr[off_o];
        const Scalar cu = static_cast<Scalar>(kCx[i]) * ux +
                          static_cast<Scalar>(kCy[i]) * uy +
                          static_cast<Scalar>(kCz[i]) * uz;
        const Scalar w_rho = kW[i] * rho;
        const Scalar d_plus =
            wp_eff * (0.5f * (fi + fo) - w_rho * (u_sq_term + 4.5f * cu * cu));
        const Scalar d_minus =
            wm_eff * (0.5f * (fi - fo) - w_rho * (3.0f * cu));
        f_curr[off_i] = fi - d_plus - d_minus;
        f_curr[off_o] = fo - d_plus + d_minus;
    }
}

// Fused pull-streaming + register-level moment accumulation (avoids f_local[19] register spill).
// Groups same-magnitude face/edge sums before adding f0 to match CPU and eliminate float32 bias.
template <bool kMovingWall>
__global__ void stream_and_macro_3d_kernel(
    const Scalar* f_curr, Scalar* f_next,
    Scalar* rho_arr, Scalar* ux_arr, Scalar* uy_arr, Scalar* uz_arr,
    const std::uint8_t* mask,
    const Scalar* wall_ux, const Scalar* wall_uy, const Scalar* wall_uz,
    int* d_diverged,
    std::size_t nx, std::size_t ny, std::size_t nz, BoundaryCondition bc, Scalar rho0) {
    const std::size_t n = nx * ny * nz;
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

    const std::size_t plane = nx * ny;
    const auto z = static_cast<std::ptrdiff_t>(idx / plane);
    const std::size_t rem = idx - static_cast<std::size_t>(z) * plane;
    const auto y = static_cast<std::ptrdiff_t>(rem / nx);
    const auto x = static_cast<std::ptrdiff_t>(rem - static_cast<std::size_t>(y) * nx);
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(nz);

    const Scalar f0 = f_curr[idx];
    f_next[idx] = f0;

    Scalar rho_face = 0.0f;
    Scalar rho_edge = 0.0f;
    Scalar jx = 0.0f;
    Scalar jy = 0.0f;
    Scalar jz = 0.0f;

    #pragma unroll
    for (int i = 1; i < kQ; i += 2) {
        const Scalar fi = pull_population_3d<kMovingWall>(
            f_curr, mask, wall_ux, wall_uy, wall_uz, bc, rho0,
            nx_s, ny_s, nz_s, n, x, y, z, idx, i);
        const Scalar fo = pull_population_3d<kMovingWall>(
            f_curr, mask, wall_ux, wall_uy, wall_uz, bc, rho0,
            nx_s, ny_s, nz_s, n, x, y, z, idx, i + 1);
        f_next[static_cast<std::size_t>(i) * n + idx] = fi;
        f_next[static_cast<std::size_t>(i + 1) * n + idx] = fo;

        if (i < 7) {
            rho_face += fi + fo;
        } else {
            rho_edge += fi + fo;
        }
        const Scalar diff = fi - fo;
        jx += static_cast<Scalar>(kCx[i]) * diff;
        jy += static_cast<Scalar>(kCy[i]) * diff;
        jz += static_cast<Scalar>(kCz[i]) * diff;
    }

    // Channel inlet/outlet faces update macro fields after Hecht-Harting reconstructs incoming f_i.
    const bool is_channel_io =
        (bc == BoundaryCondition::ChannelFreeSlip || bc == BoundaryCondition::ChannelNoSlip) &&
        (x == 0 || x == nx_s - 1);
    if (!is_channel_io) {
        const Scalar rho = f0 + (rho_face + rho_edge);
        finalize_cell_macro_3d(rho, jx, jy, jz, rho_arr, ux_arr, uy_arr, uz_arr, d_diverged, idx);
    }
}

} // namespace

void launch_init_equilibrium_3d(const CudaBuffers3D& buf, Scalar rho0, Scalar u_inlet) {
    init_equilibrium_3d_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
        buf.d_mask, buf.num_cells, rho0, u_inlet);
}

void launch_apply_mask_3d(const CudaBuffers3D& buf, Scalar rho0) {
    apply_mask_3d_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
        buf.d_mask, buf.d_mask_staging, buf.num_cells, rho0);
}

void launch_collide_3d(const CudaBuffers3D& buf, Scalar omega_plus, Scalar omega_minus) {
    collide_3d_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
        buf.d_mask, buf.num_cells, omega_plus, omega_minus);
}

void launch_collide_sponge_3d(
    const CudaBuffers3D& buf,
    Scalar tau0,
    Scalar three_nu,
    Scalar omega_plus,
    Scalar omega_minus,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength) {
    collide_sponge_3d_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
        buf.d_mask, buf.nx, buf.num_cells,
        tau0, three_nu, omega_plus, omega_minus, trt_magic, is_trt,
        sponge_x0, sponge_inv_w, sponge_strength);
}

void launch_collide_les_3d(
    const CudaBuffers3D& buf,
    Scalar tau0,
    Scalar three_nu,
    Scalar smag_coeff,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength) {
    collide_les_3d_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
        buf.d_mask, buf.nx, buf.num_cells,
        tau0, three_nu, smag_coeff, trt_magic, is_trt,
        sponge_x0, sponge_inv_w, sponge_strength);
}

void launch_stream_and_macro_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    if (has_wall_velocity) {
        stream_and_macro_3d_kernel<true><<<grid, kBlockSize, 0, buf.stream>>>(
            buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
            buf.d_mask, buf.d_wall_ux, buf.d_wall_uy, buf.d_wall_uz,
            buf.d_diverged, buf.nx, buf.ny, buf.nz, boundary, rho0);
    } else {
        stream_and_macro_3d_kernel<false><<<grid, kBlockSize, 0, buf.stream>>>(
            buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
            buf.d_mask, nullptr, nullptr, nullptr,
            buf.d_diverged, buf.nx, buf.ny, buf.nz, boundary, rho0);
    }
}

} // namespace aero_rl::cuda::d3q19
