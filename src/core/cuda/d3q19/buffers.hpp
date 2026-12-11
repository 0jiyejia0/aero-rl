#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include <cuda_runtime_api.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda::d3q19 {

inline constexpr int kQ = 19;

// RAII owner for pre-allocated 3D GPU SoA buffers, pinned host staging buffers, and stream/event.
// Zero allocations occur in step(); flat SoA layout stores direction q at q * num_cells + idx.
struct CudaBuffers3D {
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t nz = 0;
    std::size_t num_cells = 0;

    // Device buffers
    Scalar* d_f_curr = nullptr;
    Scalar* d_f_next = nullptr;
    Scalar* d_rho = nullptr;
    Scalar* d_ux = nullptr;
    Scalar* d_uy = nullptr;
    Scalar* d_uz = nullptr;
    std::uint8_t* d_mask = nullptr;
    std::uint8_t* d_mask_staging = nullptr;
    int* d_diverged = nullptr;
    double* d_force_accum = nullptr;
    double* d_force_stats = nullptr; // [count, fx_mean, fy_mean, fz_mean, fx_m2, fy_m2, fz_m2]
    double* d_mass_accum = nullptr;

    // Pinned host staging buffers (fixed addresses for lifetime of solver -> zero-copy NumPy views)
    Scalar* h_rho = nullptr;
    Scalar* h_ux = nullptr;
    Scalar* h_uy = nullptr;
    Scalar* h_uz = nullptr;
    int* h_diverged = nullptr;
    double* h_force_accum = nullptr;
    double* h_force_stats = nullptr;
    double* h_mass_accum = nullptr;

    cudaStream_t stream = nullptr;
    cudaEvent_t sync_event = nullptr;
    int device_id = 0;

    CudaBuffers3D() = default;
    CudaBuffers3D(const CudaBuffers3D&) = delete;
    CudaBuffers3D& operator=(const CudaBuffers3D&) = delete;

    ~CudaBuffers3D() noexcept { release(); }

    void allocate(std::size_t width, std::size_t height, std::size_t depth) {
        release();
        nx = width;
        ny = height;
        nz = depth;
        num_cells = nx * ny * nz;
        const std::size_t pop_count = static_cast<std::size_t>(kQ) * num_cells;

        try {
            AERO_CUDA_CHECK(cudaGetDevice(&device_id));
            AERO_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            AERO_CUDA_CHECK(cudaEventCreateWithFlags(&sync_event, cudaEventDisableTiming));
            alloc_device(d_f_curr, pop_count);
            alloc_device(d_f_next, pop_count);
            alloc_device(d_rho, num_cells);
            alloc_device(d_ux, num_cells);
            alloc_device(d_uy, num_cells);
            alloc_device(d_uz, num_cells);
            alloc_device(d_mask, num_cells);
            alloc_device(d_mask_staging, num_cells);
            alloc_device(d_diverged, 1);
            alloc_device(d_force_accum, 3);
            alloc_device(d_force_stats, 7);
            alloc_device(d_mass_accum, 1);

            alloc_pinned(h_rho, num_cells);
            alloc_pinned(h_ux, num_cells);
            alloc_pinned(h_uy, num_cells);
            alloc_pinned(h_uz, num_cells);
            alloc_pinned(h_diverged, 1);
            alloc_pinned(h_force_accum, 3);
            alloc_pinned(h_force_stats, 7);
            alloc_pinned(h_mass_accum, 1);

            AERO_CUDA_CHECK(cudaMemsetAsync(d_mask, 0, num_cells * sizeof(std::uint8_t), stream));
            AERO_CUDA_CHECK(cudaMemsetAsync(d_diverged, 0, sizeof(int), stream));
            AERO_CUDA_CHECK(cudaStreamSynchronize(stream));
        } catch (...) {
            release();
            throw;
        }
    }

    void swap_populations() noexcept { std::swap(d_f_curr, d_f_next); }

    void release() noexcept {
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
        free_device_nothrow(d_f_curr);
        free_device_nothrow(d_f_next);
        free_device_nothrow(d_rho);
        free_device_nothrow(d_ux);
        free_device_nothrow(d_uy);
        free_device_nothrow(d_uz);
        free_device_nothrow(d_mask);
        free_device_nothrow(d_mask_staging);
        free_device_nothrow(d_diverged);
        free_device_nothrow(d_force_accum);
        free_device_nothrow(d_force_stats);
        free_device_nothrow(d_mass_accum);

        free_pinned_nothrow(h_rho);
        free_pinned_nothrow(h_ux);
        free_pinned_nothrow(h_uy);
        free_pinned_nothrow(h_uz);
        free_pinned_nothrow(h_diverged);
        free_pinned_nothrow(h_force_accum);
        free_pinned_nothrow(h_force_stats);
        free_pinned_nothrow(h_mass_accum);

        if (sync_event != nullptr) {
            (void)cudaEventDestroy(sync_event);
            sync_event = nullptr;
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
        device_id = 0;
        nx = 0;
        ny = 0;
        nz = 0;
        num_cells = 0;
    }
};

} // namespace aero_rl::cuda::d3q19
