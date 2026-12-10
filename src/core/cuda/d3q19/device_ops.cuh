#pragma once

#include <cmath>
#include <cstddef>

#include <cuda_runtime.h>

#include "core/cuda/d3q19/buffers.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda::d3q19 {

inline constexpr unsigned int kBlockSize = 256;

// Standard D3Q19 velocity set arranged as rest (0) + 9 opposite pairs (i, i + 1).
static __device__ constexpr int kCx[kQ] = {
    0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
static __device__ constexpr int kCy[kQ] = {
    0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
static __device__ constexpr int kCz[kQ] = {
    0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};
static __device__ constexpr int kOpp[kQ] = {
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};
static __device__ constexpr int kFlipY[kQ] = {
    0, 1, 2, 4, 3, 5, 6, 9, 10, 7, 8, 11, 12, 13, 14, 18, 17, 16, 15};
static __device__ constexpr int kFlipZ[kQ] = {
    0, 1, 2, 3, 4, 6, 5, 7, 8, 9, 10, 13, 14, 11, 12, 17, 18, 15, 16};
static __device__ constexpr Scalar kW[kQ] = {
    1.0f / 3.0f,
    1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
};

__device__ inline void write_equilibrium_3d(
    Scalar* f,
    Scalar* rho_arr,
    Scalar* ux_arr,
    Scalar* uy_arr,
    Scalar* uz_arr,
    std::size_t n,
    std::size_t idx,
    Scalar rho_val,
    Scalar ux_val,
    Scalar uy_val,
    Scalar uz_val) {
    const Scalar u_sq = ux_val * ux_val + uy_val * uy_val + uz_val * uz_val;
    const Scalar base = 1.0f - 1.5f * u_sq;
    #pragma unroll
    for (int i = 0; i < kQ; ++i) {
        const Scalar cu = static_cast<Scalar>(kCx[i]) * ux_val +
                          static_cast<Scalar>(kCy[i]) * uy_val +
                          static_cast<Scalar>(kCz[i]) * uz_val;
        f[static_cast<std::size_t>(i) * n + idx] =
            kW[i] * rho_val * (base + 3.0f * cu + 4.5f * cu * cu);
    }
    rho_arr[idx] = rho_val;
    ux_arr[idx] = ux_val;
    uy_arr[idx] = uy_val;
    uz_arr[idx] = uz_val;
}

__device__ inline void finalize_cell_macro_3d(
    Scalar rho,
    Scalar jx,
    Scalar jy,
    Scalar jz,
    Scalar* rho_arr,
    Scalar* ux_arr,
    Scalar* uy_arr,
    Scalar* uz_arr,
    int* d_diverged,
    std::size_t idx) {
    if (!isfinite(rho) || rho <= 0.0f) {
        rho_arr[idx] = rho;
        ux_arr[idx] = 0.0f;
        uy_arr[idx] = 0.0f;
        uz_arr[idx] = 0.0f;
        atomicOr(d_diverged, 1);
        return;
    }
    const Scalar inv_rho = 1.0f / rho;
    const Scalar ux = jx * inv_rho;
    const Scalar uy = jy * inv_rho;
    const Scalar uz = jz * inv_rho;
    rho_arr[idx] = rho;
    ux_arr[idx] = ux;
    uy_arr[idx] = uy;
    uz_arr[idx] = uz;
    if (!isfinite(ux) || !isfinite(uy) || !isfinite(uz)) {
        atomicOr(d_diverged, 1);
    }
}

} // namespace aero_rl::cuda::d3q19
