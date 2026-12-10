#pragma once

#include <cmath>
#include <cstddef>

#include <cuda_runtime.h>

#include "core/cuda/d2q9/buffers.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda {

inline constexpr unsigned int kBlockSize = 256;

static __device__ constexpr int kCx[kQ] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
static __device__ constexpr int kCy[kQ] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
static __device__ constexpr int kOpp[kQ] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
static __device__ constexpr int kFlipY[kQ] = {0, 1, 4, 3, 2, 8, 7, 6, 5};
static __device__ constexpr Scalar kW[kQ] = {
    4.0f / 9.0f,
    1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 9.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
};

__device__ inline void write_equilibrium(
    Scalar* f,
    Scalar* rho_arr,
    Scalar* ux_arr,
    Scalar* uy_arr,
    std::size_t n,
    std::size_t idx,
    Scalar rho_val,
    Scalar ux_val,
    Scalar uy_val) {
    const Scalar u_sq = ux_val * ux_val + uy_val * uy_val;
    const Scalar base = 1.0f - 1.5f * u_sq;
    for (int i = 0; i < kQ; ++i) {
        const Scalar cu = static_cast<Scalar>(kCx[i]) * ux_val +
                          static_cast<Scalar>(kCy[i]) * uy_val;
        f[static_cast<std::size_t>(i) * n + idx] =
            kW[i] * rho_val * (base + 3.0f * cu + 4.5f * cu * cu);
    }
    rho_arr[idx] = rho_val;
    ux_arr[idx] = ux_val;
    uy_arr[idx] = uy_val;
}

__device__ inline void update_cell_macro(
    const Scalar f[kQ],
    Scalar* rho_arr,
    Scalar* ux_arr,
    Scalar* uy_arr,
    int* d_diverged,
    std::size_t idx) {
    const Scalar rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
    if (!isfinite(rho) || rho <= 0.0f) {
        rho_arr[idx] = rho;
        ux_arr[idx] = 0.0f;
        uy_arr[idx] = 0.0f;
        atomicOr(d_diverged, 1);
        return;
    }
    const Scalar inv_rho = 1.0f / rho;
    const Scalar ux = ((f[1] + f[5] + f[8]) - (f[3] + f[6] + f[7])) * inv_rho;
    const Scalar uy = ((f[2] + f[5] + f[6]) - (f[4] + f[7] + f[8])) * inv_rho;
    rho_arr[idx] = rho;
    ux_arr[idx] = ux;
    uy_arr[idx] = uy;
    if (!isfinite(ux) || !isfinite(uy)) {
        atomicOr(d_diverged, 1);
    }
}

} // namespace aero_rl::cuda
