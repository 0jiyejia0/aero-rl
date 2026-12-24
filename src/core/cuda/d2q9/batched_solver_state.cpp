#include "core/cuda/d2q9/batched_solver.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/validation.hpp"

namespace aero_rl::cuda {

void BatchedCudaSolver::refresh_any_diverged() const noexcept {
    any_diverged_ = false;
    for (const std::uint8_t f : diverged_) {
        if (f != 0) {
            any_diverged_ = true;
            return;
        }
    }
}

void BatchedCudaSolver::refresh_any_wall_velocity() noexcept {
    any_wall_velocity_ = false;
    for (const std::uint8_t f : env_has_wall_) {
        if (f != 0) {
            any_wall_velocity_ = true;
            return;
        }
    }
    if (!any_wall_velocity_) {
        last_shared_wall_indices_.clear();
        wall_indices_uniform_ = false;
    }
}

void BatchedCudaSolver::mark_slot_diverged_on_device(std::size_t b) {
    diverged_[b] = 1;
    any_diverged_ = true;
    buffers_.h_diverged[b] = 1;
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_diverged + b, buffers_.h_diverged + b, sizeof(int),
        cudaMemcpyHostToDevice, buffers_.stream));
}

void BatchedCudaSolver::reset_all() {
    launch_batched_init_equilibrium(
        buffers_, config_.rho0, config_.u_inlet, /*use_active_mask=*/false);
    if (buffers_.curved_cell_count > 0 && buffers_.d_curved_f_star_valid != nullptr) {
        AERO_CUDA_CHECK(cudaMemsetAsync(
            buffers_.d_curved_f_star_valid, 0, batch_size_ * sizeof(std::uint8_t),
            buffers_.stream));
    }
    AERO_CUDA_CHECK(cudaGetLastError());

    std::fill(step_counts_.begin(), step_counts_.end(), std::size_t{0});
    std::fill(diverged_.begin(), diverged_.end(), std::uint8_t{0});
    std::fill(env_has_wall_.begin(), env_has_wall_.end(), std::uint8_t{0});
    std::fill(curved_f_star_valid_.begin(), curved_f_star_valid_.end(), std::uint8_t{0});
    any_diverged_ = false;
    any_wall_velocity_ = false;
    last_shared_wall_indices_.clear();
    wall_indices_uniform_ = false;
    host_fields_dirty_ = true;
}

void BatchedCudaSolver::reset_masked(const std::uint8_t* env_mask, std::size_t batch_size) {
    detail::validate_env_mask(env_mask, batch_size, batch_size_);
    bool any_set = false;
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (env_mask[b] != 0) {
            any_set = true;
            break;
        }
    }
    if (!any_set) {
        return;
    }
    buffers_.upload_env_mask(env_mask);
    launch_batched_init_equilibrium(
        buffers_, config_.rho0, config_.u_inlet, /*use_active_mask=*/true);
    if (buffers_.curved_cell_count > 0) {
        launch_batched_clear_curved_valid_masked(buffers_);
    }
    AERO_CUDA_CHECK(cudaGetLastError());

    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (env_mask[b] != 0) {
            step_counts_[b] = 0;
            diverged_[b] = 0;
            env_has_wall_[b] = 0;
            curved_f_star_valid_[b] = 0;
        }
    }
    refresh_any_diverged();
    refresh_any_wall_velocity();
    host_fields_dirty_ = true;
}

void BatchedCudaSolver::set_obstacle_mask_all(const std::uint8_t* mask, std::size_t cell_count) {
    detail::validate_obstacle_mask(mask, cell_count, buffers_.num_cells, /*is_3d=*/false);
    clear_curved_boundaries();
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_mask_staging, mask, cell_count * sizeof(std::uint8_t),
        cudaMemcpyHostToDevice, buffers_.stream));
    launch_batched_apply_mask_broadcast(buffers_, config_.boundary, config_.rho0);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));

    for (std::size_t b = 0; b < batch_size_; ++b) {
        const std::size_t off = b * buffers_.num_cells;
        std::copy(mask, mask + buffers_.num_cells, h_mask_.begin() + static_cast<std::ptrdiff_t>(off));
    }
    std::fill(env_has_wall_.begin(), env_has_wall_.end(), std::uint8_t{0});
    any_wall_velocity_ = false;
    last_shared_wall_indices_.clear();
    wall_indices_uniform_ = false;
    host_fields_dirty_ = true;
}

void BatchedCudaSolver::set_obstacle_masks(const std::uint8_t* masks, std::size_t total_size) {
    if (masks == nullptr) {
        throw std::invalid_argument("Batched obstacle masks pointer must not be null.");
    }
    if (total_size != buffers_.total_cells) {
        throw std::invalid_argument("Batched obstacle masks size must equal batch_size * nx * ny.");
    }
    clear_curved_boundaries();
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_mask_staging, masks, total_size * sizeof(std::uint8_t),
        cudaMemcpyHostToDevice, buffers_.stream));
    launch_batched_apply_masks_all(buffers_, config_.boundary, config_.rho0);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));

    std::copy(masks, masks + total_size, h_mask_.begin());
    std::fill(env_has_wall_.begin(), env_has_wall_.end(), std::uint8_t{0});
    any_wall_velocity_ = false;
    last_shared_wall_indices_.clear();
    wall_indices_uniform_ = false;
    host_fields_dirty_ = true;
}

void BatchedCudaSolver::set_obstacle_mask_env(
    std::size_t env_id, const std::uint8_t* mask, std::size_t cell_count) {
    detail::validate_env_index(env_id, batch_size_);
    detail::validate_obstacle_mask(mask, cell_count, buffers_.num_cells, /*is_3d=*/false);
    clear_curved_boundaries();
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_mask_staging, mask, cell_count * sizeof(std::uint8_t),
        cudaMemcpyHostToDevice, buffers_.stream));
    launch_batched_apply_mask_single_env(buffers_, env_id, config_.boundary, config_.rho0);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));

    const std::size_t off = env_id * buffers_.num_cells;
    std::copy(mask, mask + buffers_.num_cells, h_mask_.begin() + static_cast<std::ptrdiff_t>(off));
    env_has_wall_[env_id] = 0;
    refresh_any_wall_velocity();
    host_fields_dirty_ = true;
}

void BatchedCudaSolver::clear_wall_velocities() {
    if (!any_wall_velocity_) {
        return;
    }
    launch_batched_clear_wall_velocities(buffers_, /*use_active_mask=*/false);
    AERO_CUDA_CHECK(cudaGetLastError());
    std::fill(env_has_wall_.begin(), env_has_wall_.end(), std::uint8_t{0});
    any_wall_velocity_ = false;
    last_shared_wall_indices_.clear();
    wall_indices_uniform_ = false;
}

void BatchedCudaSolver::clear_wall_velocities_masked(
    const std::uint8_t* env_mask, std::size_t batch_size) {
    detail::validate_env_mask(env_mask, batch_size, batch_size_);
    if (!any_wall_velocity_) {
        return;
    }
    bool any_clear = false;
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (env_mask[b] != 0 && env_has_wall_[b] != 0) {
            any_clear = true;
            break;
        }
    }
    if (!any_clear) {
        return;
    }
    buffers_.upload_env_mask(env_mask);
    launch_batched_clear_wall_velocities(buffers_, /*use_active_mask=*/true);
    AERO_CUDA_CHECK(cudaGetLastError());

    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (env_mask[b] != 0) {
            env_has_wall_[b] = 0;
        }
    }
    refresh_any_wall_velocity();
}

void BatchedCudaSolver::set_wall_velocity_cells_batched(
    const std::size_t* shared_indices,
    const Scalar* ux,
    const Scalar* uy,
    const Scalar* uz,
    std::size_t count_per_env) {
    if (count_per_env == 0) {
        clear_wall_velocities();
        return;
    }
    const auto env_nonzero = detail::validate_batched_wall_velocity_cells(
        h_mask_.data(), batch_size_, buffers_.num_cells, shared_indices, ux, uy, uz,
        count_per_env, /*is_3d=*/false);

    const bool any_nonzero = std::any_of(
        env_nonzero.begin(), env_nonzero.end(), [](std::uint8_t v) { return v != 0; });
    if (!any_nonzero) {
        clear_wall_velocities();
        return;
    }

    buffers_.ensure_wall_velocities_allocated();
    buffers_.ensure_sparse_wall_capacity(count_per_env);

    const bool same_indices =
        wall_indices_uniform_ &&
        last_shared_wall_indices_.size() == count_per_env &&
        std::equal(last_shared_wall_indices_.begin(), last_shared_wall_indices_.end(),
                   shared_indices);
    if (any_wall_velocity_ && !same_indices) {
        launch_batched_clear_wall_velocities(buffers_, /*use_active_mask=*/false);
    }

    const std::size_t total_entries = batch_size_ * count_per_env;
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_wall_idx, shared_indices, count_per_env * sizeof(std::size_t),
        cudaMemcpyHostToDevice, buffers_.stream));
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_sparse_wall_ux, ux, total_entries * sizeof(Scalar),
        cudaMemcpyHostToDevice, buffers_.stream));
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_sparse_wall_uy, uy, total_entries * sizeof(Scalar),
        cudaMemcpyHostToDevice, buffers_.stream));
    launch_batched_scatter_wall_velocities(buffers_, count_per_env);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));

    last_shared_wall_indices_.assign(shared_indices, shared_indices + count_per_env);
    wall_indices_uniform_ = true;
    env_has_wall_ = env_nonzero;
    any_wall_velocity_ = true;
}

void BatchedCudaSolver::clear_curved_boundaries() {
    buffers_.curved_cell_count = 0;
    active_curved_cells_.clear();
    active_curved_q_.clear();
    std::fill(curved_f_star_valid_.begin(), curved_f_star_valid_.end(), std::uint8_t{0});
    if (buffers_.d_curved_f_star_valid != nullptr) {
        AERO_CUDA_CHECK(cudaMemsetAsync(
            buffers_.d_curved_f_star_valid, 0, batch_size_ * sizeof(std::uint8_t),
            buffers_.stream));
    }
}

void BatchedCudaSolver::upload_curved_links(
    const std::vector<std::size_t>& cells, const std::vector<Scalar>& q_packed) {
    const std::size_t m = cells.size();
    if (m == 0) {
        clear_curved_boundaries();
        return;
    }
    buffers_.ensure_curved_capacity(m);
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_curved_cells, cells.data(), m * sizeof(std::size_t),
        cudaMemcpyHostToDevice, buffers_.stream));
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_curved_q, q_packed.data(), q_packed.size() * sizeof(Scalar),
        cudaMemcpyHostToDevice, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    buffers_.curved_cell_count = m;
    active_curved_cells_ = cells;
    active_curved_q_ = q_packed;
}

void BatchedCudaSolver::set_curved_boundary_links_all(
    const std::size_t* fluid_cells,
    const std::uint8_t* dirs,
    const Scalar* q_values,
    std::size_t count) {
    if (count == 0) {
        clear_curved_boundaries();
        return;
    }
    auto packed = detail::pack_and_validate_curved_links_2d_batched(
        h_mask_.data(), batch_size_, buffers_.nx, buffers_.ny, config_.boundary,
        fluid_cells, dirs, q_values, count);
    upload_curved_links(packed.cells, packed.q);
    AERO_CUDA_CHECK(cudaMemsetAsync(
        buffers_.d_curved_f_star_valid, 0, batch_size_ * sizeof(std::uint8_t),
        buffers_.stream));
    std::fill(curved_f_star_valid_.begin(), curved_f_star_valid_.end(), std::uint8_t{0});
}

void BatchedCudaSolver::set_slot_flow_params(
    const Scalar* nu_per_env,
    const Scalar* u_inlet_per_env,
    std::size_t batch_size) {
    detail::validate_slot_flow_params(nu_per_env, u_inlet_per_env, batch_size, batch_size_);

    bool need_sync = false;
    bool relax_active = false;
    std::vector<Scalar> new_nu(batch_size_, config_.nu);
    std::vector<SlotRelaxParams> h_relax;
    if (nu_per_env != nullptr) {
        for (std::size_t b = 0; b < batch_size_; ++b) {
            new_nu[b] = nu_per_env[b];
            if (nu_per_env[b] != config_.nu) {
                relax_active = true;
            }
        }
        if (relax_active) {
            h_relax.resize(batch_size_);
            for (std::size_t b = 0; b < batch_size_; ++b) {
                SolverConfig cfg_b = config_;
                cfg_b.nu = new_nu[b];
                const auto rp_b = detail::compute_relaxation_params(cfg_b);
                h_relax[b] = SlotRelaxParams{
                    rp_b.tau0, rp_b.three_nu, rp_b.omega_plus, rp_b.omega_minus};
            }
            buffers_.ensure_slot_relax_allocated();
            AERO_CUDA_CHECK(cudaMemcpyAsync(
                buffers_.d_slot_relax, h_relax.data(), batch_size_ * sizeof(SlotRelaxParams),
                cudaMemcpyHostToDevice, buffers_.stream));
            need_sync = true;
        }
    }

    bool u_active = false;
    std::vector<Scalar> new_u(batch_size_, config_.u_inlet);
    if (u_inlet_per_env != nullptr) {
        for (std::size_t b = 0; b < batch_size_; ++b) {
            new_u[b] = u_inlet_per_env[b];
            if (u_inlet_per_env[b] != config_.u_inlet) {
                u_active = true;
            }
        }
        if (u_active) {
            buffers_.ensure_slot_u_inlet_allocated();
            AERO_CUDA_CHECK(cudaMemcpyAsync(
                buffers_.d_slot_u_inlet, new_u.data(), batch_size_ * sizeof(Scalar),
                cudaMemcpyHostToDevice, buffers_.stream));
            need_sync = true;
        }
    }

    if (need_sync) {
        AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    }
    slot_nu_ = std::move(new_nu);
    slot_u_inlet_ = std::move(new_u);
    buffers_.slot_relax_active = relax_active;
    buffers_.slot_u_inlet_active = u_active;
}

void BatchedCudaSolver::save_snapshot_slot(std::size_t snapshot_id, std::size_t src_env) {
    detail::validate_snapshot_slot(snapshot_id);
    detail::validate_env_index(src_env, batch_size_);
    if (diverged_[src_env] != 0) {
        throw std::runtime_error("Cannot save snapshot from a diverged environment slot.");
    }
    const bool copy_walls = (env_has_wall_[src_env] != 0);
    buffers_.ensure_snapshot_slot_allocated(snapshot_id, copy_walls);
    buffers_.copy_env_to_snapshot_slot(snapshot_id, src_env, copy_walls);

    const bool save_curved_cache =
        (buffers_.curved_cell_count > 0 && curved_f_star_valid_[src_env] != 0);
    if (save_curved_cache) {
        buffers_.ensure_snap_slot_curved_capacity(snapshot_id, buffers_.curved_cell_count);
        const std::size_t stride =
            buffers_.curved_cell_count * static_cast<std::size_t>(kQ - 1);
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            buffers_.snap_slots[snapshot_id].d_curved_f_star_out,
            buffers_.d_curved_f_star_out + src_env * stride,
            stride * sizeof(Scalar), cudaMemcpyDeviceToDevice, buffers_.stream));
    }
    AERO_CUDA_CHECK(cudaGetLastError());

    if (snapshot_id >= snap_metas_.size()) {
        snap_metas_.resize(snapshot_id + 1);
    }
    CudaSnapshotMeta& meta = snap_metas_[snapshot_id];
    const std::size_t off = src_env * buffers_.num_cells;
    meta.h_mask.assign(
        h_mask_.begin() + static_cast<std::ptrdiff_t>(off),
        h_mask_.begin() + static_cast<std::ptrdiff_t>(off + buffers_.num_cells));
    meta.step_count = step_counts_[src_env];
    meta.has_wall = copy_walls;
    meta.curved_cells = active_curved_cells_;
    meta.curved_q = active_curved_q_;
    meta.curved_f_star_valid = save_curved_cache;
    meta.valid = true;
}

void BatchedCudaSolver::restore_snapshot_slot_masked(
    std::size_t snapshot_id, const std::uint8_t* env_mask, std::size_t batch_size) {
    detail::validate_snapshot_slot(snapshot_id);
    detail::validate_env_mask(env_mask, batch_size, batch_size_);
    if (!has_snapshot_slot(snapshot_id)) {
        throw std::runtime_error("No snapshot has been saved in the requested slot.");
    }
    std::size_t restore_count = 0;
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (env_mask[b] != 0) {
            ++restore_count;
        }
    }
    if (restore_count == 0) {
        return;
    }
    const CudaSnapshotMeta& meta = snap_metas_[snapshot_id];
    const bool all_restore = (restore_count == batch_size_);
    const bool same_topology =
        (meta.curved_cells == active_curved_cells_ && meta.curved_q == active_curved_q_);
    if (!same_topology && !all_restore) {
        throw std::runtime_error(
            "Cannot partially restore a snapshot whose shared curved boundary topology differs "
            "from the active solver; restore all slots or align curved boundaries first.");
    }

    if (meta.has_wall) {
        buffers_.ensure_wall_velocities_allocated();
    }
    buffers_.upload_env_mask(env_mask);
    launch_batched_restore_snapshot_masked(buffers_, snapshot_id, meta.has_wall);

    if (!same_topology) {
        if (meta.curved_cells.empty()) {
            clear_curved_boundaries();
        } else {
            upload_curved_links(meta.curved_cells, meta.curved_q);
            launch_batched_restore_curved_snapshot_masked(
                buffers_, snapshot_id, meta.curved_f_star_valid);
        }
    } else if (buffers_.curved_cell_count > 0) {
        launch_batched_restore_curved_snapshot_masked(
            buffers_, snapshot_id, meta.curved_f_star_valid);
    }
    AERO_CUDA_CHECK(cudaGetLastError());

    const bool active_has_curved = (buffers_.curved_cell_count > 0);
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (env_mask[b] == 0) {
            continue;
        }
        const std::size_t off = b * buffers_.num_cells;
        std::copy(meta.h_mask.begin(), meta.h_mask.end(), h_mask_.data() + off);
        step_counts_[b] = meta.step_count;
        diverged_[b] = 0;
        env_has_wall_[b] = meta.has_wall ? std::uint8_t{1} : std::uint8_t{0};
        if (active_has_curved) {
            curved_f_star_valid_[b] = meta.curved_f_star_valid ? std::uint8_t{1} : std::uint8_t{0};
        }
    }
    wall_indices_uniform_ = false;
    refresh_any_diverged();
    refresh_any_wall_velocity();
    host_fields_dirty_ = true;
}

} // namespace aero_rl::cuda
