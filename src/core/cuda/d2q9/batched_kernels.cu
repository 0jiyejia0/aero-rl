#include "core/cuda/d2q9/batched_kernels.cuh"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d2q9/device_ops.cuh"

namespace aero_rl::cuda {

namespace {

__global__ void batched_init_equilibrium_kernel(
    Scalar* __restrict__ f_curr,
    Scalar* __restrict__ rho,
    Scalar* __restrict__ ux,
    Scalar* __restrict__ uy,
    const std::uint8_t* __restrict__ mask,
    Scalar* __restrict__ wall_ux,
    Scalar* __restrict__ wall_uy,
    int* __restrict__ d_diverged,
    const std::uint8_t* __restrict__ d_active,
    const Scalar* __restrict__ d_slot_u_inlet,
    std::size_t n,
    Scalar rho0,
    Scalar u_inlet) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.y);
    if (d_active != nullptr && d_active[b] == 0) {
        return;
    }
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const std::size_t env_off = b * n;
    Scalar* f_b = f_curr + b * static_cast<std::size_t>(kQ) * n;
    const Scalar eff_u_inlet = (d_slot_u_inlet != nullptr) ? d_slot_u_inlet[b] : u_inlet;
    const Scalar ux_init = (mask[env_off + idx] != 0) ? 0.0f : eff_u_inlet;
    write_equilibrium(
        f_b, rho + env_off, ux + env_off, uy + env_off, n, idx, rho0, ux_init, 0.0f);
    if (wall_ux != nullptr) {
        wall_ux[env_off + idx] = 0.0f;
        wall_uy[env_off + idx] = 0.0f;
    }
    if (idx == 0) {
        d_diverged[b] = 0;
    }
}

template <bool kBroadcast>
__global__ void batched_apply_mask_kernel(
    Scalar* __restrict__ f_curr,
    Scalar* __restrict__ rho,
    Scalar* __restrict__ ux,
    Scalar* __restrict__ uy,
    const std::uint8_t* __restrict__ old_mask,
    const std::uint8_t* __restrict__ mask_staging,
    Scalar* __restrict__ wall_ux,
    Scalar* __restrict__ wall_uy,
    int nx,
    int ny,
    std::size_t n,
    bool periodic,
    Scalar rho0) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.y);
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const std::size_t env_off = b * n;
    const std::uint8_t* old_b = old_mask + env_off;
    const std::uint8_t* new_b = kBroadcast ? mask_staging : (mask_staging + env_off);
    const std::uint8_t new_label = new_b[idx];
    const std::uint8_t old_label = old_b[idx];
    if (new_label != 0) {
        Scalar* f_b = f_curr + b * static_cast<std::size_t>(kQ) * n;
        write_equilibrium(
            f_b, rho + env_off, ux + env_off, uy + env_off, n, idx, rho0, 0.0f, 0.0f);
    } else if (old_label != 0) {
        Scalar* f_b = f_curr + b * static_cast<std::size_t>(kQ) * n;
        refill_exposed_fluid_cell_2d(
            f_b, rho + env_off, ux + env_off, uy + env_off,
            old_b, new_b, nx, ny, n, idx, periodic, rho0);
    }
    if (wall_ux != nullptr) {
        wall_ux[env_off + idx] = 0.0f;
        wall_uy[env_off + idx] = 0.0f;
    }
}

__global__ void batched_copy_broadcast_mask_kernel(
    std::uint8_t* __restrict__ mask,
    const std::uint8_t* __restrict__ mask_staging,
    std::size_t n) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.y);
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    mask[b * n + idx] = mask_staging[idx];
}

__global__ void apply_mask_single_env_kernel(
    Scalar* __restrict__ f_curr_b,
    Scalar* __restrict__ rho_b,
    Scalar* __restrict__ ux_b,
    Scalar* __restrict__ uy_b,
    const std::uint8_t* __restrict__ old_mask_b,
    const std::uint8_t* __restrict__ new_mask,
    Scalar* __restrict__ wall_ux_b,
    Scalar* __restrict__ wall_uy_b,
    int nx,
    int ny,
    std::size_t n,
    bool periodic,
    Scalar rho0) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const std::uint8_t new_label = new_mask[idx];
    const std::uint8_t old_label = old_mask_b[idx];
    if (new_label != 0) {
        write_equilibrium(f_curr_b, rho_b, ux_b, uy_b, n, idx, rho0, 0.0f, 0.0f);
    } else if (old_label != 0) {
        refill_exposed_fluid_cell_2d(
            f_curr_b, rho_b, ux_b, uy_b, old_mask_b, new_mask, nx, ny, n, idx, periodic, rho0);
    }
    if (wall_ux_b != nullptr) {
        wall_ux_b[idx] = 0.0f;
        wall_uy_b[idx] = 0.0f;
    }
}

__global__ void batched_restore_snapshot_masked_kernel(
    Scalar* __restrict__ f_curr,
    Scalar* __restrict__ rho,
    Scalar* __restrict__ ux,
    Scalar* __restrict__ uy,
    std::uint8_t* __restrict__ mask,
    Scalar* __restrict__ wall_ux,
    Scalar* __restrict__ wall_uy,
    int* __restrict__ d_diverged,
    const std::uint8_t* __restrict__ d_active,
    const Scalar* __restrict__ snap_f_curr,
    const Scalar* __restrict__ snap_rho,
    const Scalar* __restrict__ snap_ux,
    const Scalar* __restrict__ snap_uy,
    const std::uint8_t* __restrict__ snap_mask,
    const Scalar* __restrict__ snap_wall_ux,
    const Scalar* __restrict__ snap_wall_uy,
    std::size_t n) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.y);
    if (d_active[b] == 0) {
        return;
    }
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    Scalar* f_b = f_curr + b * static_cast<std::size_t>(kQ) * n;
    #pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const std::size_t q_off = static_cast<std::size_t>(q) * n + idx;
        f_b[q_off] = snap_f_curr[q_off];
    }
    const std::size_t env_off = b * n + idx;
    rho[env_off] = snap_rho[idx];
    ux[env_off] = snap_ux[idx];
    uy[env_off] = snap_uy[idx];
    mask[env_off] = snap_mask[idx];
    if (wall_ux != nullptr) {
        if (snap_wall_ux != nullptr) {
            wall_ux[env_off] = snap_wall_ux[idx];
            wall_uy[env_off] = snap_wall_uy[idx];
        } else {
            wall_ux[env_off] = 0.0f;
            wall_uy[env_off] = 0.0f;
        }
    }
    if (idx == 0) {
        d_diverged[b] = 0;
    }
}

__global__ void batched_clear_wall_velocity_kernel(
    Scalar* __restrict__ wall_ux,
    Scalar* __restrict__ wall_uy,
    const std::uint8_t* __restrict__ d_active,
    std::size_t n) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.y);
    if (d_active != nullptr && d_active[b] == 0) {
        return;
    }
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const std::size_t env_off = b * n + idx;
    wall_ux[env_off] = 0.0f;
    wall_uy[env_off] = 0.0f;
}

__global__ void batched_scatter_wall_velocity_kernel(
    Scalar* __restrict__ wall_ux,
    Scalar* __restrict__ wall_uy,
    const std::size_t* __restrict__ shared_indices,
    const Scalar* __restrict__ sparse_ux,
    const Scalar* __restrict__ sparse_uy,
    std::size_t n,
    std::size_t count_per_env) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.y);
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= count_per_env) {
        return;
    }
    const std::size_t dst = b * n + shared_indices[k];
    const std::size_t src = b * count_per_env + k;
    wall_ux[dst] = sparse_ux[src];
    wall_uy[dst] = sparse_uy[src];
}

} // namespace

void launch_batched_init_equilibrium(
    const BatchedCudaBuffers& buf, Scalar rho0, Scalar u_inlet, bool use_active_mask) {
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize),
                    static_cast<unsigned int>(buf.batch_size));
    const Scalar* slot_u = buf.slot_u_inlet_active ? buf.d_slot_u_inlet : nullptr;
    batched_init_equilibrium_kernel<<<grid, kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
        buf.d_wall_ux, buf.d_wall_uy, buf.d_diverged,
        use_active_mask ? buf.d_active_mask : nullptr,
        slot_u, buf.num_cells, rho0, u_inlet);
}

void launch_batched_apply_mask_broadcast(
    const BatchedCudaBuffers& buf, BoundaryCondition boundary, Scalar rho0) {
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize),
                    static_cast<unsigned int>(buf.batch_size));
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    batched_apply_mask_kernel<true><<<grid, kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, buf.d_mask_staging,
        buf.d_wall_ux, buf.d_wall_uy,
        static_cast<int>(buf.nx), static_cast<int>(buf.ny), buf.num_cells, periodic, rho0);
    batched_copy_broadcast_mask_kernel<<<grid, kBlockSize, 0, buf.stream>>>(
        buf.d_mask, buf.d_mask_staging, buf.num_cells);
}

void launch_batched_apply_masks_all(
    const BatchedCudaBuffers& buf, BoundaryCondition boundary, Scalar rho0) {
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize),
                    static_cast<unsigned int>(buf.batch_size));
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    batched_apply_mask_kernel<false><<<grid, kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask, buf.d_mask_staging,
        buf.d_wall_ux, buf.d_wall_uy,
        static_cast<int>(buf.nx), static_cast<int>(buf.ny), buf.num_cells, periodic, rho0);
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buf.d_mask, buf.d_mask_staging, buf.total_cells * sizeof(std::uint8_t),
        cudaMemcpyDeviceToDevice, buf.stream));
}

void launch_batched_apply_mask_single_env(
    const BatchedCudaBuffers& buf, std::size_t env_id, BoundaryCondition boundary, Scalar rho0) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const std::size_t env_off = env_id * buf.num_cells;
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    Scalar* f_b = buf.d_f_curr + env_id * static_cast<std::size_t>(kQ) * buf.num_cells;
    apply_mask_single_env_kernel<<<grid, kBlockSize, 0, buf.stream>>>(
        f_b, buf.d_rho + env_off, buf.d_ux + env_off, buf.d_uy + env_off,
        buf.d_mask + env_off, buf.d_mask_staging,
        buf.d_wall_ux != nullptr ? (buf.d_wall_ux + env_off) : nullptr,
        buf.d_wall_uy != nullptr ? (buf.d_wall_uy + env_off) : nullptr,
        static_cast<int>(buf.nx), static_cast<int>(buf.ny), buf.num_cells, periodic, rho0);
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buf.d_mask + env_off, buf.d_mask_staging, buf.num_cells * sizeof(std::uint8_t),
        cudaMemcpyDeviceToDevice, buf.stream));
}

void launch_batched_restore_snapshot_masked(
    const BatchedCudaBuffers& buf, std::size_t snapshot_id, bool snap_has_wall) {
    const CudaSnapshotSlot& slot = buf.snap_slots[snapshot_id];
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize),
                    static_cast<unsigned int>(buf.batch_size));
    batched_restore_snapshot_masked_kernel<<<grid, kBlockSize, 0, buf.stream>>>(
        buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_mask,
        buf.d_wall_ux, buf.d_wall_uy, buf.d_diverged, buf.d_active_mask,
        slot.d_f_curr, slot.d_rho, slot.d_ux, slot.d_uy, slot.d_mask,
        snap_has_wall ? slot.d_wall_ux : nullptr,
        snap_has_wall ? slot.d_wall_uy : nullptr,
        buf.num_cells);
}

void launch_batched_clear_wall_velocities(
    const BatchedCudaBuffers& buf, bool use_active_mask) {
    if (buf.d_wall_ux == nullptr) {
        return;
    }
    const dim3 grid(grid_dim_1d(buf.num_cells, kBlockSize),
                    static_cast<unsigned int>(buf.batch_size));
    batched_clear_wall_velocity_kernel<<<grid, kBlockSize, 0, buf.stream>>>(
        buf.d_wall_ux, buf.d_wall_uy,
        use_active_mask ? buf.d_active_mask : nullptr, buf.num_cells);
}

void launch_batched_scatter_wall_velocities(
    const BatchedCudaBuffers& buf, std::size_t count_per_env) {
    if (count_per_env == 0) {
        return;
    }
    const dim3 grid(grid_dim_1d(count_per_env, kBlockSize),
                    static_cast<unsigned int>(buf.batch_size));
    batched_scatter_wall_velocity_kernel<<<grid, kBlockSize, 0, buf.stream>>>(
        buf.d_wall_ux, buf.d_wall_uy, buf.d_wall_idx,
        buf.d_sparse_wall_ux, buf.d_sparse_wall_uy, buf.num_cells, count_per_env);
}

} // namespace aero_rl::cuda
