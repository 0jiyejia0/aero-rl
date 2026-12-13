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

    // Lazy-allocated 6-DoF wrench (48 B) and per-body wrench (256 * 6 * 8 = 12 KB) buffers.
    double* d_wrench_accum = nullptr;
    double* h_wrench_accum = nullptr;
    double* d_body_wrenches = nullptr;
    double* h_body_wrenches = nullptr;

    // Lazy-allocated moving-wall / synthetic-jet device buffers (allocated on first use).
    Scalar* d_wall_ux = nullptr;
    Scalar* d_wall_uy = nullptr;
    Scalar* d_wall_uz = nullptr;
    std::size_t* d_active_wall_idx = nullptr;
    Scalar* d_sparse_wall_ux = nullptr;
    Scalar* d_sparse_wall_uy = nullptr;
    Scalar* d_sparse_wall_uz = nullptr;
    std::size_t sparse_wall_capacity = 0;

    // Lazy-allocated sparse Bouzidi (2001) curved boundary device buffers (allocated on first use).
    std::size_t* d_curved_cells = nullptr;
    Scalar* d_curved_q = nullptr;
    Scalar* d_curved_f_star_out = nullptr;
    Scalar* d_snap_curved_f_star_out = nullptr;
    std::size_t curved_cell_count = 0;
    std::size_t curved_capacity = 0;
    std::size_t snap_curved_capacity = 0;

    // Lazy-allocated single-slot VRAM snapshot buffers (sub-ms D2D copy, zero PCIe).
    Scalar* d_snap_f_curr = nullptr;
    Scalar* d_snap_rho = nullptr;
    Scalar* d_snap_ux = nullptr;
    Scalar* d_snap_uy = nullptr;
    Scalar* d_snap_uz = nullptr;
    std::uint8_t* d_snap_mask = nullptr;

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

    void ensure_wrench_allocated() {
        if (d_wrench_accum != nullptr) {
            return;
        }
        alloc_device(d_wrench_accum, 6);
        alloc_pinned(h_wrench_accum, 6);
    }

    void ensure_body_wrenches_allocated() {
        if (d_body_wrenches != nullptr) {
            return;
        }
        alloc_device(d_body_wrenches, 256 * 6);
        alloc_pinned(h_body_wrenches, 256 * 6);
    }

    void ensure_wall_velocities_allocated() {
        if (d_wall_ux != nullptr) {
            return;
        }
        alloc_device(d_wall_ux, num_cells);
        alloc_device(d_wall_uy, num_cells);
        alloc_device(d_wall_uz, num_cells);
        AERO_CUDA_CHECK(cudaMemsetAsync(d_wall_ux, 0, num_cells * sizeof(Scalar), stream));
        AERO_CUDA_CHECK(cudaMemsetAsync(d_wall_uy, 0, num_cells * sizeof(Scalar), stream));
        AERO_CUDA_CHECK(cudaMemsetAsync(d_wall_uz, 0, num_cells * sizeof(Scalar), stream));
    }

    void ensure_sparse_wall_capacity(std::size_t count) {
        if (count <= sparse_wall_capacity) {
            return;
        }
        AERO_CUDA_CHECK(cudaStreamSynchronize(stream));
        free_device_nothrow(d_active_wall_idx);
        free_device_nothrow(d_sparse_wall_ux);
        free_device_nothrow(d_sparse_wall_uy);
        free_device_nothrow(d_sparse_wall_uz);
        sparse_wall_capacity = 0;
        alloc_device(d_active_wall_idx, count);
        alloc_device(d_sparse_wall_ux, count);
        alloc_device(d_sparse_wall_uy, count);
        alloc_device(d_sparse_wall_uz, count);
        sparse_wall_capacity = count;
    }

    void ensure_curved_capacity(std::size_t m_cells) {
        if (m_cells <= curved_capacity) {
            return;
        }
        AERO_CUDA_CHECK(cudaStreamSynchronize(stream));
        free_device_nothrow(d_curved_cells);
        free_device_nothrow(d_curved_q);
        free_device_nothrow(d_curved_f_star_out);
        curved_capacity = 0;
        const std::size_t q_count = m_cells * static_cast<std::size_t>(kQ - 1);
        alloc_device(d_curved_cells, m_cells);
        alloc_device(d_curved_q, q_count);
        alloc_device(d_curved_f_star_out, q_count);
        curved_capacity = m_cells;
    }

    void ensure_snap_curved_capacity(std::size_t m_cells) {
        if (m_cells <= snap_curved_capacity) {
            return;
        }
        AERO_CUDA_CHECK(cudaStreamSynchronize(stream));
        free_device_nothrow(d_snap_curved_f_star_out);
        snap_curved_capacity = 0;
        alloc_device(d_snap_curved_f_star_out, m_cells * static_cast<std::size_t>(kQ - 1));
        snap_curved_capacity = m_cells;
    }

    void ensure_snapshot_allocated() {
        if (d_snap_f_curr != nullptr) {
            return;
        }
        const std::size_t pop_count = static_cast<std::size_t>(kQ) * num_cells;
        alloc_device(d_snap_f_curr, pop_count);
        alloc_device(d_snap_rho, num_cells);
        alloc_device(d_snap_ux, num_cells);
        alloc_device(d_snap_uy, num_cells);
        alloc_device(d_snap_uz, num_cells);
        alloc_device(d_snap_mask, num_cells);
    }

    void copy_state_to_snapshot() const {
        const std::size_t pop_bytes = static_cast<std::size_t>(kQ) * num_cells * sizeof(Scalar);
        const std::size_t field_bytes = num_cells * sizeof(Scalar);
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_snap_f_curr, d_f_curr, pop_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_snap_rho, d_rho, field_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_snap_ux, d_ux, field_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_snap_uy, d_uy, field_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_snap_uz, d_uz, field_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_snap_mask, d_mask, num_cells * sizeof(std::uint8_t),
            cudaMemcpyDeviceToDevice, stream));
    }

    void copy_snapshot_to_state() const {
        const std::size_t pop_bytes = static_cast<std::size_t>(kQ) * num_cells * sizeof(Scalar);
        const std::size_t field_bytes = num_cells * sizeof(Scalar);
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_f_curr, d_snap_f_curr, pop_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_rho, d_snap_rho, field_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_ux, d_snap_ux, field_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_uy, d_snap_uy, field_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_uz, d_snap_uz, field_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_mask, d_snap_mask, num_cells * sizeof(std::uint8_t),
            cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemsetAsync(d_diverged, 0, sizeof(int), stream));
    }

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
        free_device_nothrow(d_wrench_accum);
        free_device_nothrow(d_body_wrenches);
        free_device_nothrow(d_wall_ux);
        free_device_nothrow(d_wall_uy);
        free_device_nothrow(d_wall_uz);
        free_device_nothrow(d_active_wall_idx);
        free_device_nothrow(d_sparse_wall_ux);
        free_device_nothrow(d_sparse_wall_uy);
        free_device_nothrow(d_sparse_wall_uz);
        sparse_wall_capacity = 0;
        free_device_nothrow(d_curved_cells);
        free_device_nothrow(d_curved_q);
        free_device_nothrow(d_curved_f_star_out);
        free_device_nothrow(d_snap_curved_f_star_out);
        curved_cell_count = 0;
        curved_capacity = 0;
        snap_curved_capacity = 0;
        free_device_nothrow(d_snap_f_curr);
        free_device_nothrow(d_snap_rho);
        free_device_nothrow(d_snap_ux);
        free_device_nothrow(d_snap_uy);
        free_device_nothrow(d_snap_uz);
        free_device_nothrow(d_snap_mask);

        free_pinned_nothrow(h_rho);
        free_pinned_nothrow(h_ux);
        free_pinned_nothrow(h_uy);
        free_pinned_nothrow(h_uz);
        free_pinned_nothrow(h_diverged);
        free_pinned_nothrow(h_force_accum);
        free_pinned_nothrow(h_force_stats);
        free_pinned_nothrow(h_mass_accum);
        free_pinned_nothrow(h_wrench_accum);
        free_pinned_nothrow(h_body_wrenches);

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
