#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include <cuda_runtime_api.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/buffers.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda {

// Compact per-slot relaxation override (16 bytes/slot -> vectorized 128-bit uniform load in L1).
struct alignas(16) SlotRelaxParams {
    Scalar tau0 = Scalar{1};
    Scalar three_nu = Scalar{0};
    Scalar wp = Scalar{1};
    Scalar wm = Scalar{1};
};

// RAII owner for pre-allocated batched 2D GPU SoA buffers ([B][Q][N] populations, [B][N] fields),
// 1x single-slot VRAM snapshot, pinned host staging, and a dedicated non-blocking CUDA stream.
struct BatchedCudaBuffers {
    std::size_t batch_size = 0;
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t num_cells = 0;   // N = nx * ny
    std::size_t total_cells = 0; // B * N

    // Device buffers
    Scalar* d_f_curr = nullptr;          // [B][Q][N]
    Scalar* d_f_next = nullptr;          // [B][Q][N]
    Scalar* d_rho = nullptr;             // [B][N]
    Scalar* d_ux = nullptr;              // [B][N]
    Scalar* d_uy = nullptr;              // [B][N]
    std::uint8_t* d_mask = nullptr;      // [B][N]
    std::uint8_t* d_mask_staging = nullptr; // [B][N]
    int* d_diverged = nullptr;           // [B]
    std::uint8_t* d_active_mask = nullptr; // [B]
    double* d_force_accum = nullptr;     // [2 * B] -> [fx_b, fy_b]
    double* d_force_stats = nullptr;     // [5 * B] -> [count, fx_mean, fy_mean, fx_m2, fy_m2]
    double* d_mass_accum = nullptr;      // [B]

    // Lazy-allocated moving-wall / synthetic-jet buffers.
    Scalar* d_wall_ux = nullptr;         // [B][N]
    Scalar* d_wall_uy = nullptr;         // [B][N]
    std::size_t* d_wall_idx = nullptr;   // [K_cap]
    Scalar* d_sparse_wall_ux = nullptr;  // [B * K_cap]
    Scalar* d_sparse_wall_uy = nullptr;  // [B * K_cap]
    std::size_t sparse_wall_capacity = 0;

    // Lazy-allocated 1x shared Bouzidi curved boundary buffers + per-slot f* cache + 1x snapshot.
    std::size_t* d_curved_cells = nullptr;        // [M_cap]
    Scalar* d_curved_q = nullptr;                 // [M_cap * 8]
    Scalar* d_curved_f_star_out = nullptr;        // [B * M_cap * 8]
    std::uint8_t* d_curved_f_star_valid = nullptr; // [B]
    Scalar* d_snap_curved_f_star_out = nullptr;   // [snap_M_cap * 8]
    std::size_t curved_cell_count = 0;
    std::size_t curved_capacity = 0;
    std::size_t snap_curved_capacity = 0;

    // Lazy-allocated O(B) per-slot flow parameter tables (active flags control nullptr fast path).
    Scalar* d_slot_u_inlet = nullptr;        // [B]
    SlotRelaxParams* d_slot_relax = nullptr; // [B]
    bool slot_u_inlet_active = false;
    bool slot_relax_active = false;

    // Lazy-allocated 1x single-slot shared VRAM snapshot (single env size, NOT B x size).
    Scalar* d_snap_f_curr = nullptr;     // [Q][N]
    Scalar* d_snap_rho = nullptr;        // [N]
    Scalar* d_snap_ux = nullptr;         // [N]
    Scalar* d_snap_uy = nullptr;         // [N]
    std::uint8_t* d_snap_mask = nullptr; // [N]
    Scalar* d_snap_wall_ux = nullptr;    // [N] (lazy if snapshot has active walls)
    Scalar* d_snap_wall_uy = nullptr;    // [N]

    // Fixed-address pinned host staging buffers -> zero-copy (B, ny, nx) NumPy views.
    Scalar* h_rho = nullptr;             // [B][N]
    Scalar* h_ux = nullptr;              // [B][N]
    Scalar* h_uy = nullptr;              // [B][N]
    int* h_diverged = nullptr;           // [B]
    std::uint8_t* h_env_mask = nullptr;  // [B]
    double* h_force_accum = nullptr;     // [2 * B]
    double* h_force_stats = nullptr;     // [5 * B]
    double* h_mass_accum = nullptr;      // [B]

    cudaStream_t stream = nullptr;
    cudaEvent_t sync_event = nullptr;
    int device_id = 0;
    int l2_cache_bytes = 0;

    BatchedCudaBuffers() = default;
    BatchedCudaBuffers(const BatchedCudaBuffers&) = delete;
    BatchedCudaBuffers& operator=(const BatchedCudaBuffers&) = delete;

    ~BatchedCudaBuffers() noexcept { release(); }

    void allocate(std::size_t width, std::size_t height, std::size_t batch) {
        if (batch == 0 || batch > 65535) {
            throw std::invalid_argument("CUDA batch_size must be in [1, 65535].");
        }
        release();
        batch_size = batch;
        nx = width;
        ny = height;
        num_cells = nx * ny;
        total_cells = batch_size * num_cells;
        const std::size_t pop_count = batch_size * static_cast<std::size_t>(kQ) * num_cells;

        try {
            AERO_CUDA_CHECK(cudaGetDevice(&device_id));
            (void)cudaDeviceGetAttribute(&l2_cache_bytes, cudaDevAttrL2CacheSize, device_id);
            AERO_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            AERO_CUDA_CHECK(cudaEventCreateWithFlags(&sync_event, cudaEventDisableTiming));

            alloc_device(d_f_curr, pop_count);
            alloc_device(d_f_next, pop_count);
            alloc_device(d_rho, total_cells);
            alloc_device(d_ux, total_cells);
            alloc_device(d_uy, total_cells);
            alloc_device(d_mask, total_cells);
            alloc_device(d_mask_staging, total_cells);
            alloc_device(d_diverged, batch_size);
            alloc_device(d_active_mask, batch_size);
            alloc_device(d_force_accum, 2 * batch_size);
            alloc_device(d_force_stats, 5 * batch_size);
            alloc_device(d_mass_accum, batch_size);

            alloc_pinned(h_rho, total_cells);
            alloc_pinned(h_ux, total_cells);
            alloc_pinned(h_uy, total_cells);
            alloc_pinned(h_diverged, batch_size);
            alloc_pinned(h_env_mask, batch_size);
            alloc_pinned(h_force_accum, 2 * batch_size);
            alloc_pinned(h_force_stats, 5 * batch_size);
            alloc_pinned(h_mass_accum, batch_size);

            AERO_CUDA_CHECK(
                cudaMemsetAsync(d_mask, 0, total_cells * sizeof(std::uint8_t), stream));
            AERO_CUDA_CHECK(
                cudaMemsetAsync(d_diverged, 0, batch_size * sizeof(int), stream));
            AERO_CUDA_CHECK(cudaStreamSynchronize(stream));
        } catch (...) {
            release();
            throw;
        }
    }

    void swap_populations() noexcept { std::swap(d_f_curr, d_f_next); }

    void upload_env_mask(const std::uint8_t* env_mask) const {
        for (std::size_t b = 0; b < batch_size; ++b) {
            h_env_mask[b] = (env_mask[b] != 0) ? std::uint8_t{1} : std::uint8_t{0};
        }
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_active_mask, h_env_mask, batch_size * sizeof(std::uint8_t),
            cudaMemcpyHostToDevice, stream));
    }

    void ensure_wall_velocities_allocated() {
        if (d_wall_ux != nullptr) {
            return;
        }
        alloc_device(d_wall_ux, total_cells);
        alloc_device(d_wall_uy, total_cells);
        AERO_CUDA_CHECK(cudaMemsetAsync(d_wall_ux, 0, total_cells * sizeof(Scalar), stream));
        AERO_CUDA_CHECK(cudaMemsetAsync(d_wall_uy, 0, total_cells * sizeof(Scalar), stream));
    }

    void ensure_sparse_wall_capacity(std::size_t count_per_env) {
        if (count_per_env <= sparse_wall_capacity) {
            return;
        }
        AERO_CUDA_CHECK(cudaStreamSynchronize(stream));
        free_device_nothrow(d_wall_idx);
        free_device_nothrow(d_sparse_wall_ux);
        free_device_nothrow(d_sparse_wall_uy);
        sparse_wall_capacity = 0;
        alloc_device(d_wall_idx, count_per_env);
        alloc_device(d_sparse_wall_ux, batch_size * count_per_env);
        alloc_device(d_sparse_wall_uy, batch_size * count_per_env);
        sparse_wall_capacity = count_per_env;
    }

    void ensure_curved_capacity(std::size_t m_cells) {
        if (d_curved_f_star_valid == nullptr) {
            alloc_device(d_curved_f_star_valid, batch_size);
            AERO_CUDA_CHECK(cudaMemsetAsync(
                d_curved_f_star_valid, 0, batch_size * sizeof(std::uint8_t), stream));
        }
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
        alloc_device(d_curved_f_star_out, batch_size * q_count);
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

    void ensure_slot_u_inlet_allocated() {
        if (d_slot_u_inlet == nullptr) {
            alloc_device(d_slot_u_inlet, batch_size);
        }
    }

    void ensure_slot_relax_allocated() {
        if (d_slot_relax == nullptr) {
            alloc_device(d_slot_relax, batch_size);
        }
    }

    void ensure_snapshot_allocated(bool need_wall_buffers) {
        if (d_snap_f_curr == nullptr) {
            const std::size_t pop_count = static_cast<std::size_t>(kQ) * num_cells;
            alloc_device(d_snap_f_curr, pop_count);
            alloc_device(d_snap_rho, num_cells);
            alloc_device(d_snap_ux, num_cells);
            alloc_device(d_snap_uy, num_cells);
            alloc_device(d_snap_mask, num_cells);
        }
        if (need_wall_buffers && d_snap_wall_ux == nullptr) {
            alloc_device(d_snap_wall_ux, num_cells);
            alloc_device(d_snap_wall_uy, num_cells);
        }
    }

    void copy_env_to_snapshot(std::size_t src_env, bool copy_walls) const {
        const std::size_t pop_elems = static_cast<std::size_t>(kQ) * num_cells;
        const std::size_t pop_bytes = pop_elems * sizeof(Scalar);
        const std::size_t field_bytes = num_cells * sizeof(Scalar);
        const std::size_t env_off = src_env * num_cells;
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_snap_f_curr, d_f_curr + src_env * pop_elems, pop_bytes,
            cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_snap_rho, d_rho + env_off, field_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_snap_ux, d_ux + env_off, field_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_snap_uy, d_uy + env_off, field_bytes, cudaMemcpyDeviceToDevice, stream));
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            d_snap_mask, d_mask + env_off, num_cells * sizeof(std::uint8_t),
            cudaMemcpyDeviceToDevice, stream));
        if (copy_walls) {
            AERO_CUDA_CHECK(cudaMemcpyAsync(
                d_snap_wall_ux, d_wall_ux + env_off, field_bytes,
                cudaMemcpyDeviceToDevice, stream));
            AERO_CUDA_CHECK(cudaMemcpyAsync(
                d_snap_wall_uy, d_wall_uy + env_off, field_bytes,
                cudaMemcpyDeviceToDevice, stream));
        }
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
        free_device_nothrow(d_mask);
        free_device_nothrow(d_mask_staging);
        free_device_nothrow(d_diverged);
        free_device_nothrow(d_active_mask);
        free_device_nothrow(d_force_accum);
        free_device_nothrow(d_force_stats);
        free_device_nothrow(d_mass_accum);
        free_device_nothrow(d_wall_ux);
        free_device_nothrow(d_wall_uy);
        free_device_nothrow(d_wall_idx);
        free_device_nothrow(d_sparse_wall_ux);
        free_device_nothrow(d_sparse_wall_uy);
        sparse_wall_capacity = 0;
        free_device_nothrow(d_curved_cells);
        free_device_nothrow(d_curved_q);
        free_device_nothrow(d_curved_f_star_out);
        free_device_nothrow(d_curved_f_star_valid);
        free_device_nothrow(d_snap_curved_f_star_out);
        curved_cell_count = 0;
        curved_capacity = 0;
        snap_curved_capacity = 0;
        free_device_nothrow(d_snap_f_curr);
        free_device_nothrow(d_snap_rho);
        free_device_nothrow(d_snap_ux);
        free_device_nothrow(d_snap_uy);
        free_device_nothrow(d_snap_mask);
        free_device_nothrow(d_snap_wall_ux);
        free_device_nothrow(d_snap_wall_uy);
        free_device_nothrow(d_slot_u_inlet);
        free_device_nothrow(d_slot_relax);
        slot_u_inlet_active = false;
        slot_relax_active = false;

        free_pinned_nothrow(h_rho);
        free_pinned_nothrow(h_ux);
        free_pinned_nothrow(h_uy);
        free_pinned_nothrow(h_diverged);
        free_pinned_nothrow(h_env_mask);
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
        l2_cache_bytes = 0;
        batch_size = 0;
        nx = 0;
        ny = 0;
        num_cells = 0;
        total_cells = 0;
    }
};

} // namespace aero_rl::cuda
