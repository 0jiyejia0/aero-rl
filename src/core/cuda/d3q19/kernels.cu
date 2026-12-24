#include "core/cuda/d3q19/kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d3q19/device_ops.cuh"

namespace aero_rl::cuda::d3q19 {

namespace {

__global__ void init_equilibrium_3d_kernel(
    Scalar* __restrict__ f_curr,
    Scalar* __restrict__ rho,
    Scalar* __restrict__ ux,
    Scalar* __restrict__ uy,
    Scalar* __restrict__ uz,
    const std::uint8_t* __restrict__ mask,
    std::size_t n,
    Scalar rho0,
    Scalar u_inlet) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const Scalar ux_init = (mask[idx] != 0) ? 0.0f : u_inlet;
    write_equilibrium_3d(f_curr, rho, ux, uy, uz, n, idx, rho0, ux_init, 0.0f, 0.0f);
}

template <int kDir>
__device__ inline Scalar refill_feq_3d(
    Scalar rho, Scalar ux, Scalar uy, Scalar uz, Scalar base) {
    const Scalar cu = compute_cu_3d<kDir>(ux, uy, uz);
    return kW[kDir] * rho * (base + 3.0f * cu + 4.5f * cu * cu);
}

__global__ void apply_mask_3d_kernel(
    Scalar* __restrict__ f_curr,
    Scalar* __restrict__ rho,
    Scalar* __restrict__ ux,
    Scalar* __restrict__ uy,
    Scalar* __restrict__ uz,
    const std::uint8_t* __restrict__ old_mask,
    const std::uint8_t* __restrict__ new_mask,
    int nx,
    int ny,
    int nz,
    std::size_t n,
    bool periodic,
    Scalar rho0) {
    constexpr Scalar kMinRho = 0.1f;
    constexpr Scalar kMaxSpeedSq = 0.35f * 0.35f;
    constexpr Scalar kSpeedCap = 0.3499f;
    constexpr Scalar kMinPop = -0.5f;

    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const std::uint8_t new_label = new_mask[idx];
    const std::uint8_t old_label = old_mask[idx];
    if (new_label != 0) {
        write_equilibrium_3d(f_curr, rho, ux, uy, uz, n, idx, rho0, 0.0f, 0.0f, 0.0f);
        return;
    }
    if (old_label == 0) {
        return;
    }

    const std::size_t plane = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const int z = static_cast<int>(idx / plane);
    const std::size_t rem = idx - static_cast<std::size_t>(z) * plane;
    const int y = static_cast<int>(rem / static_cast<std::size_t>(nx));
    const int x = static_cast<int>(rem - static_cast<std::size_t>(y) * static_cast<std::size_t>(nx));

    // Explicit scalar accumulators keep all 19 non-equilibrium sums in registers (0 local spill).
    Scalar sum_rho = 0.0f;
    Scalar sum_ux = 0.0f;
    Scalar sum_uy = 0.0f;
    Scalar sum_uz = 0.0f;
    Scalar fn0 = 0.0f, fn1 = 0.0f, fn2 = 0.0f, fn3 = 0.0f, fn4 = 0.0f;
    Scalar fn5 = 0.0f, fn6 = 0.0f, fn7 = 0.0f, fn8 = 0.0f, fn9 = 0.0f;
    Scalar fn10 = 0.0f, fn11 = 0.0f, fn12 = 0.0f, fn13 = 0.0f, fn14 = 0.0f;
    Scalar fn15 = 0.0f, fn16 = 0.0f, fn17 = 0.0f, fn18 = 0.0f;
    int count = 0;

    #pragma unroll
    for (int i = 1; i < kQ; ++i) {
        int nbx = x + kCx[i];
        int nby = y + kCy[i];
        int nbz = z + kCz[i];
        if (periodic) {
            if (nbx < 0) nbx = nx - 1;
            else if (nbx >= nx) nbx = 0;
            if (nby < 0) nby = ny - 1;
            else if (nby >= ny) nby = 0;
            if (nbz < 0) nbz = nz - 1;
            else if (nbz >= nz) nbz = 0;
        } else if (nbx < 0 || nbx >= nx || nby < 0 || nby >= ny || nbz < 0 || nbz >= nz) {
            continue;
        }
        const std::size_t nb =
            (static_cast<std::size_t>(nbz) * static_cast<std::size_t>(ny) +
             static_cast<std::size_t>(nby)) *
                static_cast<std::size_t>(nx) +
            static_cast<std::size_t>(nbx);
        if (old_mask[nb] != 0 || new_mask[nb] != 0) {
            continue;
        }
        const Scalar r = rho[nb];
        const Scalar vx = ux[nb];
        const Scalar vy = uy[nb];
        const Scalar vz = uz[nb];
        if (!isfinite(r) || !isfinite(vx) || !isfinite(vy) || !isfinite(vz) || r <= kMinRho) {
            continue;
        }
        bool pops_ok = true;
        #pragma unroll
        for (int q = 0; q < kQ; ++q) {
            if (!isfinite(f_curr[static_cast<std::size_t>(q) * n + nb])) {
                pops_ok = false;
            }
        }
        if (!pops_ok) {
            continue;
        }
        const Scalar base_nb = 1.0f - 1.5f * (vx * vx + vy * vy + vz * vz);
        fn0 += f_curr[nb] - refill_feq_3d<0>(r, vx, vy, vz, base_nb);
        fn1 += f_curr[1 * n + nb] - refill_feq_3d<1>(r, vx, vy, vz, base_nb);
        fn2 += f_curr[2 * n + nb] - refill_feq_3d<2>(r, vx, vy, vz, base_nb);
        fn3 += f_curr[3 * n + nb] - refill_feq_3d<3>(r, vx, vy, vz, base_nb);
        fn4 += f_curr[4 * n + nb] - refill_feq_3d<4>(r, vx, vy, vz, base_nb);
        fn5 += f_curr[5 * n + nb] - refill_feq_3d<5>(r, vx, vy, vz, base_nb);
        fn6 += f_curr[6 * n + nb] - refill_feq_3d<6>(r, vx, vy, vz, base_nb);
        fn7 += f_curr[7 * n + nb] - refill_feq_3d<7>(r, vx, vy, vz, base_nb);
        fn8 += f_curr[8 * n + nb] - refill_feq_3d<8>(r, vx, vy, vz, base_nb);
        fn9 += f_curr[9 * n + nb] - refill_feq_3d<9>(r, vx, vy, vz, base_nb);
        fn10 += f_curr[10 * n + nb] - refill_feq_3d<10>(r, vx, vy, vz, base_nb);
        fn11 += f_curr[11 * n + nb] - refill_feq_3d<11>(r, vx, vy, vz, base_nb);
        fn12 += f_curr[12 * n + nb] - refill_feq_3d<12>(r, vx, vy, vz, base_nb);
        fn13 += f_curr[13 * n + nb] - refill_feq_3d<13>(r, vx, vy, vz, base_nb);
        fn14 += f_curr[14 * n + nb] - refill_feq_3d<14>(r, vx, vy, vz, base_nb);
        fn15 += f_curr[15 * n + nb] - refill_feq_3d<15>(r, vx, vy, vz, base_nb);
        fn16 += f_curr[16 * n + nb] - refill_feq_3d<16>(r, vx, vy, vz, base_nb);
        fn17 += f_curr[17 * n + nb] - refill_feq_3d<17>(r, vx, vy, vz, base_nb);
        fn18 += f_curr[18 * n + nb] - refill_feq_3d<18>(r, vx, vy, vz, base_nb);
        sum_rho += r;
        sum_ux += vx;
        sum_uy += vy;
        sum_uz += vz;
        ++count;
    }
    if (count > 0) {
        const Scalar inv_cnt = 1.0f / static_cast<Scalar>(count);
        const Scalar rho_avg = sum_rho * inv_cnt;
        Scalar ux_avg = sum_ux * inv_cnt;
        Scalar uy_avg = sum_uy * inv_cnt;
        Scalar uz_avg = sum_uz * inv_cnt;
        const Scalar u_sq = ux_avg * ux_avg + uy_avg * uy_avg + uz_avg * uz_avg;
        if (u_sq >= kMaxSpeedSq) {
            const Scalar scale = kSpeedCap / sqrtf(u_sq);
            ux_avg *= scale;
            uy_avg *= scale;
            uz_avg *= scale;
        }
        const Scalar base_avg =
            1.0f - 1.5f * (ux_avg * ux_avg + uy_avg * uy_avg + uz_avg * uz_avg);
        fn0 = refill_feq_3d<0>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn0 * inv_cnt;
        fn1 = refill_feq_3d<1>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn1 * inv_cnt;
        fn2 = refill_feq_3d<2>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn2 * inv_cnt;
        fn3 = refill_feq_3d<3>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn3 * inv_cnt;
        fn4 = refill_feq_3d<4>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn4 * inv_cnt;
        fn5 = refill_feq_3d<5>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn5 * inv_cnt;
        fn6 = refill_feq_3d<6>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn6 * inv_cnt;
        fn7 = refill_feq_3d<7>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn7 * inv_cnt;
        fn8 = refill_feq_3d<8>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn8 * inv_cnt;
        fn9 = refill_feq_3d<9>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn9 * inv_cnt;
        fn10 = refill_feq_3d<10>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn10 * inv_cnt;
        fn11 = refill_feq_3d<11>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn11 * inv_cnt;
        fn12 = refill_feq_3d<12>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn12 * inv_cnt;
        fn13 = refill_feq_3d<13>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn13 * inv_cnt;
        fn14 = refill_feq_3d<14>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn14 * inv_cnt;
        fn15 = refill_feq_3d<15>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn15 * inv_cnt;
        fn16 = refill_feq_3d<16>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn16 * inv_cnt;
        fn17 = refill_feq_3d<17>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn17 * inv_cnt;
        fn18 = refill_feq_3d<18>(rho_avg, ux_avg, uy_avg, uz_avg, base_avg) + fn18 * inv_cnt;
        auto ok = [](Scalar v) -> bool { return isfinite(v) && v >= kMinPop; };
        if (ok(fn0) && ok(fn1) && ok(fn2) && ok(fn3) && ok(fn4) && ok(fn5) && ok(fn6) &&
            ok(fn7) && ok(fn8) && ok(fn9) && ok(fn10) && ok(fn11) && ok(fn12) && ok(fn13) &&
            ok(fn14) && ok(fn15) && ok(fn16) && ok(fn17) && ok(fn18)) {
            f_curr[idx] = fn0;
            f_curr[1 * n + idx] = fn1;
            f_curr[2 * n + idx] = fn2;
            f_curr[3 * n + idx] = fn3;
            f_curr[4 * n + idx] = fn4;
            f_curr[5 * n + idx] = fn5;
            f_curr[6 * n + idx] = fn6;
            f_curr[7 * n + idx] = fn7;
            f_curr[8 * n + idx] = fn8;
            f_curr[9 * n + idx] = fn9;
            f_curr[10 * n + idx] = fn10;
            f_curr[11 * n + idx] = fn11;
            f_curr[12 * n + idx] = fn12;
            f_curr[13 * n + idx] = fn13;
            f_curr[14 * n + idx] = fn14;
            f_curr[15 * n + idx] = fn15;
            f_curr[16 * n + idx] = fn16;
            f_curr[17 * n + idx] = fn17;
            f_curr[18 * n + idx] = fn18;
            rho[idx] = rho_avg;
            ux[idx] = ux_avg;
            uy[idx] = uy_avg;
            uz[idx] = uz_avg;
        } else {
            write_equilibrium_3d(f_curr, rho, ux, uy, uz, n, idx, rho_avg, ux_avg, uy_avg, uz_avg);
        }
    } else {
        write_equilibrium_3d(f_curr, rho, ux, uy, uz, n, idx, rho0, 0.0f, 0.0f, 0.0f);
    }
}

// Prologue in-place collision kernel: shares collide_scalars_3d with the fused hot-loop kernel
// so split step(a) + step(b) matches a single fused step(a + b) to 0 ULPs.
template <CollisionMode kMode>
__global__ void prologue_collide_3d_kernel(
    Scalar* __restrict__ f_curr,
    const Scalar* __restrict__ rho_arr,
    const Scalar* __restrict__ ux_arr,
    const Scalar* __restrict__ uy_arr,
    const Scalar* __restrict__ uz_arr,
    const std::uint8_t* __restrict__ mask,
    int nx,
    std::size_t n,
    CollideParams3D params) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n || mask[idx] != 0) {
        return;
    }

    const int x = static_cast<int>(idx % static_cast<std::size_t>(nx));
    Scalar f0 = f_curr[idx];
    Scalar f1 = f_curr[1 * n + idx];
    Scalar f2 = f_curr[2 * n + idx];
    Scalar f3 = f_curr[3 * n + idx];
    Scalar f4 = f_curr[4 * n + idx];
    Scalar f5 = f_curr[5 * n + idx];
    Scalar f6 = f_curr[6 * n + idx];
    Scalar f7 = f_curr[7 * n + idx];
    Scalar f8 = f_curr[8 * n + idx];
    Scalar f9 = f_curr[9 * n + idx];
    Scalar f10 = f_curr[10 * n + idx];
    Scalar f11 = f_curr[11 * n + idx];
    Scalar f12 = f_curr[12 * n + idx];
    Scalar f13 = f_curr[13 * n + idx];
    Scalar f14 = f_curr[14 * n + idx];
    Scalar f15 = f_curr[15 * n + idx];
    Scalar f16 = f_curr[16 * n + idx];
    Scalar f17 = f_curr[17 * n + idx];
    Scalar f18 = f_curr[18 * n + idx];

    collide_scalars_3d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
        f11, f12, f13, f14, f15, f16, f17, f18,
        rho_arr[idx], ux_arr[idx], uy_arr[idx], uz_arr[idx], x, params);

    f_curr[idx] = f0;
    f_curr[1 * n + idx] = f1;
    f_curr[2 * n + idx] = f2;
    f_curr[3 * n + idx] = f3;
    f_curr[4 * n + idx] = f4;
    f_curr[5 * n + idx] = f5;
    f_curr[6 * n + idx] = f6;
    f_curr[7 * n + idx] = f7;
    f_curr[8 * n + idx] = f8;
    f_curr[9 * n + idx] = f9;
    f_curr[10 * n + idx] = f10;
    f_curr[11 * n + idx] = f11;
    f_curr[12 * n + idx] = f12;
    f_curr[13 * n + idx] = f13;
    f_curr[14 * n + idx] = f14;
    f_curr[15 * n + idx] = f15;
    f_curr[16 * n + idx] = f16;
    f_curr[17 * n + idx] = f17;
    f_curr[18 * n + idx] = f18;
}

} // namespace

void launch_init_equilibrium_3d(const CudaBuffers3D& buf, Scalar rho0, Scalar u_inlet) {
    init_equilibrium_3d_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
        buf.d_mask, buf.num_cells, rho0, u_inlet);
}

void launch_apply_mask_3d(const CudaBuffers3D& buf, BoundaryCondition boundary, Scalar rho0) {
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    // Pass 1: race-free 18-neighbor persistent-fluid refill reading d_mask & d_mask_staging.
    apply_mask_3d_kernel<<<grid_dim_1d(buf.num_cells, kBlockSize), kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz, buf.d_mask, buf.d_mask_staging,
        static_cast<int>(buf.nx), static_cast<int>(buf.ny), static_cast<int>(buf.nz),
        buf.num_cells, periodic, rho0);
    // Pass 2: commit new mask into d_mask in-stream after Pass 1 finishes.
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buf.d_mask, buf.d_mask_staging, buf.num_cells * sizeof(std::uint8_t),
        cudaMemcpyDeviceToDevice, buf.stream));
}

void launch_prologue_collide_3d(
    const CudaBuffers3D& buf,
    CollisionMode mode,
    const CollideParams3D& params) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    switch (mode) {
        case CollisionMode::Laminar:
            prologue_collide_3d_kernel<CollisionMode::Laminar>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, nx, buf.num_cells, params);
            break;
        case CollisionMode::Sponge:
            prologue_collide_3d_kernel<CollisionMode::Sponge>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, nx, buf.num_cells, params);
            break;
        case CollisionMode::Les:
            prologue_collide_3d_kernel<CollisionMode::Les>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, nx, buf.num_cells, params);
            break;
        case CollisionMode::RR:
            prologue_collide_3d_kernel<CollisionMode::RR>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, nx, buf.num_cells, params);
            break;
    }
}

} // namespace aero_rl::cuda::d3q19
