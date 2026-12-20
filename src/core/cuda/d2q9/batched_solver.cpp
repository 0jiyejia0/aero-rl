#include "core/cuda/d2q9/batched_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <cuda_runtime_api.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/validation.hpp"

namespace aero_rl::cuda {

namespace {

constexpr std::size_t kDivergeCheckInterval = 64;

} // namespace

BatchedCudaSolver::BatchedCudaSolver(const SolverConfig& config, std::size_t batch_size)
    : config_(config), batch_size_(batch_size) {
    detail::validate_batch_size(batch_size_);
    detail::validate_solver_config(config_, /*is_3d=*/false);
    const auto rp = detail::compute_relaxation_params(config_);

    collide_params_.tau0 = rp.tau0;
    collide_params_.three_nu = rp.three_nu;
    collide_params_.wp = rp.omega_plus;
    collide_params_.wm = rp.omega_minus;
    collide_params_.smag_coeff = rp.smag_coeff;
    collide_params_.trt_magic = config_.trt_magic;
    collide_params_.sponge_x0 = static_cast<int>(rp.sponge_x0);
    collide_params_.sponge_inv_w = rp.sponge_inv_w;
    collide_params_.sponge_strength = rp.sponge_strength;
    collide_params_.is_trt = rp.is_trt;

    if (rp.is_rr) {
        collision_mode_ = CollisionMode::RR;
    } else if (rp.use_les) {
        collision_mode_ = CollisionMode::Les;
    } else if (rp.use_sponge) {
        collision_mode_ = CollisionMode::Sponge;
    } else {
        collision_mode_ = CollisionMode::Laminar;
    }

    buffers_.allocate(config_.nx, config_.ny, batch_size_);
    h_mask_.assign(buffers_.total_cells, std::uint8_t{0});
    step_counts_.assign(batch_size_, std::size_t{0});
    env_has_wall_.assign(batch_size_, std::uint8_t{0});
    curved_f_star_valid_.assign(batch_size_, std::uint8_t{0});
    slot_nu_.assign(batch_size_, config_.nu);
    slot_u_inlet_.assign(batch_size_, config_.u_inlet);
    diverged_.assign(batch_size_, std::uint8_t{0});

    reset_all();
}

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
    // Sync before returning because caller buffers (shared_indices/ux/uy) may be pageable.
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
        // Sync before returning because host staging vectors (h_relax / new_u) are pageable locals.
        AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    }
    slot_nu_ = std::move(new_nu);
    slot_u_inlet_ = std::move(new_u);
    buffers_.slot_relax_active = relax_active;
    buffers_.slot_u_inlet_active = u_active;
}

void BatchedCudaSolver::save_snapshot_from_env(std::size_t src_env) {
    detail::validate_env_index(src_env, batch_size_);
    if (diverged_[src_env] != 0) {
        throw std::runtime_error("Cannot save snapshot from a diverged environment slot.");
    }
    const bool copy_walls = (env_has_wall_[src_env] != 0);
    buffers_.ensure_snapshot_allocated(copy_walls);
    buffers_.copy_env_to_snapshot(src_env, copy_walls);

    const bool save_curved_cache =
        (buffers_.curved_cell_count > 0 && curved_f_star_valid_[src_env] != 0);
    if (save_curved_cache) {
        buffers_.ensure_snap_curved_capacity(buffers_.curved_cell_count);
        const std::size_t stride =
            buffers_.curved_cell_count * static_cast<std::size_t>(kQ - 1);
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            buffers_.d_snap_curved_f_star_out,
            buffers_.d_curved_f_star_out + src_env * stride,
            stride * sizeof(Scalar), cudaMemcpyDeviceToDevice, buffers_.stream));
    }
    AERO_CUDA_CHECK(cudaGetLastError());

    const std::size_t off = src_env * buffers_.num_cells;
    snap_h_mask_.assign(
        h_mask_.begin() + static_cast<std::ptrdiff_t>(off),
        h_mask_.begin() + static_cast<std::ptrdiff_t>(off + buffers_.num_cells));
    snap_step_count_ = step_counts_[src_env];
    snap_has_wall_ = copy_walls;
    snap_curved_cells_ = active_curved_cells_;
    snap_curved_q_ = active_curved_q_;
    snap_curved_f_star_valid_ = save_curved_cache;
    has_snapshot_ = true;
}

void BatchedCudaSolver::restore_snapshot_masked(
    const std::uint8_t* env_mask, std::size_t batch_size) {
    detail::validate_env_mask(env_mask, batch_size, batch_size_);
    if (!has_snapshot_) {
        throw std::runtime_error("No snapshot has been saved yet.");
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
    const bool all_restore = (restore_count == batch_size_);
    const bool same_topology =
        (snap_curved_cells_ == active_curved_cells_ && snap_curved_q_ == active_curved_q_);
    if (!same_topology && !all_restore) {
        throw std::runtime_error(
            "Cannot partially restore a snapshot whose shared curved boundary topology differs "
            "from the active solver; restore all slots or align curved boundaries first.");
    }

    if (snap_has_wall_) {
        buffers_.ensure_wall_velocities_allocated();
    }
    buffers_.upload_env_mask(env_mask);
    launch_batched_restore_snapshot_masked(buffers_, snap_has_wall_);

    if (!same_topology) {
        if (snap_curved_cells_.empty()) {
            clear_curved_boundaries();
        } else {
            upload_curved_links(snap_curved_cells_, snap_curved_q_);
            launch_batched_restore_curved_snapshot_masked(buffers_, snap_curved_f_star_valid_);
        }
    } else if (buffers_.curved_cell_count > 0) {
        // Same-topology fast path: single VRAM D2D kernel restoring masked slots' curved f* cache.
        launch_batched_restore_curved_snapshot_masked(buffers_, snap_curved_f_star_valid_);
    }
    AERO_CUDA_CHECK(cudaGetLastError());

    const bool active_has_curved = (buffers_.curved_cell_count > 0);
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (env_mask[b] == 0) {
            continue;
        }
        const std::size_t off = b * buffers_.num_cells;
        std::copy(snap_h_mask_.begin(), snap_h_mask_.end(), h_mask_.data() + off);
        step_counts_[b] = snap_step_count_;
        diverged_[b] = 0;
        env_has_wall_[b] = snap_has_wall_ ? std::uint8_t{1} : std::uint8_t{0};
        if (active_has_curved) {
            curved_f_star_valid_[b] = snap_curved_f_star_valid_ ? std::uint8_t{1} : std::uint8_t{0};
        }
    }
    wall_indices_uniform_ = false;
    refresh_any_diverged();
    refresh_any_wall_velocity();
    host_fields_dirty_ = true;
}

void BatchedCudaSolver::sync_diverged_flags() {
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_diverged, buffers_.d_diverged, batch_size_ * sizeof(int),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (buffers_.h_diverged[b] != 0) {
            diverged_[b] = 1;
        }
    }
    refresh_any_diverged();
}

std::size_t BatchedCudaSolver::choose_l2_batch_chunk(std::size_t n_steps) const noexcept {
    // Only tile along B when multi-step temporal reuse benefits from keeping each chunk's
    // working set (f_curr + f_next + mask) resident inside the GPU L2 cache across steps.
    if (n_steps < 4 || batch_size_ <= 1 || buffers_.l2_cache_bytes <= 0) {
        return batch_size_;
    }
    const std::size_t bytes_per_cell = any_wall_velocity_ ? 82 : 74;
    const std::size_t env_bytes = buffers_.num_cells * bytes_per_cell;
    const std::size_t l2_budget =
        (static_cast<std::size_t>(buffers_.l2_cache_bytes) * 3) / 4;
    const std::size_t max_chunk =
        std::max<std::size_t>(1, l2_budget / std::max<std::size_t>(1, env_bytes));
    if (batch_size_ <= max_chunk) {
        return batch_size_;
    }
    const std::size_t num_chunks = (batch_size_ + max_chunk - 1) / max_chunk;
    return (batch_size_ + num_chunks - 1) / num_chunks;
}

void BatchedCudaSolver::step_impl(const std::uint8_t* active_mask, std::size_t n_steps) {
    if (n_steps == 0) {
        return;
    }
    auto range_has_healthy_active = [&](std::size_t b0, std::size_t b1) {
        for (std::size_t b = b0; b < b1; ++b) {
            if (diverged_[b] == 0 && (active_mask == nullptr || active_mask[b] != 0)) {
                return true;
            }
        }
        return false;
    };
    if (!range_has_healthy_active(0, batch_size_)) {
        return;
    }

    const bool use_mask = (active_mask != nullptr);
    if (use_mask) {
        buffers_.upload_env_mask(active_mask);
    }

    const bool odd_steps = (n_steps & 1U) != 0U;
    const bool copy_inactive = use_mask && odd_steps;
    const std::size_t chunk_size = choose_l2_batch_chunk(n_steps);

    for (std::size_t b0 = 0; b0 < batch_size_; b0 += chunk_size) {
        const std::size_t bc = std::min(chunk_size, batch_size_ - b0);
        const std::size_t b1 = b0 + bc;
        if (!range_has_healthy_active(b0, b1)) {
            if (copy_inactive) {
                launch_batched_epilogue_pull_macro(
                    buffers_, buffers_.d_f_curr, buffers_.d_f_next, config_.boundary,
                    any_wall_velocity_, config_.rho0, config_.u_inlet,
                    /*use_active_mask=*/true, /*copy_inactive=*/true, b0, bc);
            }
            continue;
        }

        Scalar* cur = buffers_.d_f_curr;
        Scalar* nxt = buffers_.d_f_next;
        launch_batched_prologue_collide(
            buffers_, cur, collision_mode_, collide_params_, use_mask, b0, bc);

        bool chunk_aborted = false;
        std::size_t since_check = 0;
        for (std::size_t s = 0; s + 1 < n_steps; ++s) {
            launch_batched_fused_pull_collide(
                buffers_, cur, nxt, collision_mode_, config_.boundary, any_wall_velocity_,
                config_.rho0, config_.u_inlet, collide_params_, use_mask, b0, bc);
            if (buffers_.curved_cell_count > 0) {
                launch_batched_curved_fused_pull_collide(
                    buffers_, cur, nxt, collision_mode_, config_.boundary, any_wall_velocity_,
                    config_.rho0, config_.u_inlet, collide_params_, use_mask, b0, bc);
            }
            std::swap(cur, nxt);
            for (std::size_t b = b0; b < b1; ++b) {
                if (diverged_[b] == 0 && (!use_mask || active_mask[b] != 0)) {
                    ++step_counts_[b];
                }
            }
            ++since_check;
            if (since_check >= kDivergeCheckInterval) {
                sync_diverged_flags();
                since_check = 0;
                if (!range_has_healthy_active(b0, b1)) {
                    if (copy_inactive) {
                        // Preserve untouched inactive healthy slots across the final odd swap.
                        launch_batched_epilogue_pull_macro(
                            buffers_, buffers_.d_f_curr, buffers_.d_f_next, config_.boundary,
                            any_wall_velocity_, config_.rho0, config_.u_inlet,
                            /*use_active_mask=*/true, /*copy_inactive=*/true, b0, bc);
                    }
                    chunk_aborted = true;
                    break;
                }
            }
        }
        if (chunk_aborted) {
            continue;
        }

        launch_batched_epilogue_pull_macro(
            buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
            config_.rho0, config_.u_inlet, use_mask, copy_inactive, b0, bc);
        if (buffers_.curved_cell_count > 0) {
            launch_batched_curved_epilogue_pull_macro(
                buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                config_.rho0, config_.u_inlet, use_mask, b0, bc);
        }
        for (std::size_t b = b0; b < b1; ++b) {
            if (diverged_[b] == 0 && (!use_mask || active_mask[b] != 0)) {
                ++step_counts_[b];
            }
        }
    }

    if (odd_steps) {
        buffers_.swap_populations();
    }
    sync_diverged_flags();
    if (buffers_.curved_cell_count > 0) {
        for (std::size_t b = 0; b < batch_size_; ++b) {
            if (diverged_[b] == 0 && (!use_mask || active_mask[b] != 0)) {
                curved_f_star_valid_[b] = 1;
            }
        }
    }
    host_fields_dirty_ = true;
}

void BatchedCudaSolver::step(std::size_t n_steps) {
    step_impl(nullptr, n_steps);
}

void BatchedCudaSolver::step_masked(
    const std::uint8_t* active_mask, std::size_t batch_size, std::size_t n_steps) {
    detail::validate_env_mask(active_mask, batch_size, batch_size_);
    step_impl(active_mask, n_steps);
}

bool BatchedCudaSolver::sync_host_fields_if_needed() const noexcept {
    if (!host_fields_dirty_) {
        return true;
    }
    const std::size_t bytes = buffers_.total_cells * sizeof(Scalar);
    cudaError_t err = cudaMemcpyAsync(
        buffers_.h_rho, buffers_.d_rho, bytes, cudaMemcpyDeviceToHost, buffers_.stream);
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(
            buffers_.h_ux, buffers_.d_ux, bytes, cudaMemcpyDeviceToHost, buffers_.stream);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(
            buffers_.h_uy, buffers_.d_uy, bytes, cudaMemcpyDeviceToHost, buffers_.stream);
    }
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(buffers_.stream);
    }
    if (err != cudaSuccess) {
        std::fprintf(stderr, "aero_rl batched CUDA lazy field sync failed: %s\n",
                     cudaGetErrorString(err));
        std::fill(diverged_.begin(), diverged_.end(), std::uint8_t{1});
        any_diverged_ = true;
        return false;
    }
    host_fields_dirty_ = false;
    return true;
}

BatchedFieldView BatchedCudaSolver::density() const noexcept {
    if (!sync_host_fields_if_needed()) {
        return BatchedFieldView{nullptr, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
    }
    return BatchedFieldView{
        buffers_.h_rho, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
}

BatchedFieldView BatchedCudaSolver::velocity_x() const noexcept {
    if (!sync_host_fields_if_needed()) {
        return BatchedFieldView{nullptr, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
    }
    return BatchedFieldView{
        buffers_.h_ux, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
}

BatchedFieldView BatchedCudaSolver::velocity_y() const noexcept {
    if (!sync_host_fields_if_needed()) {
        return BatchedFieldView{nullptr, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
    }
    return BatchedFieldView{
        buffers_.h_uy, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
}

BatchedFieldView BatchedCudaSolver::density_device() const noexcept {
    return BatchedFieldView{
        buffers_.d_rho, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CUDA};
}

BatchedFieldView BatchedCudaSolver::velocity_x_device() const noexcept {
    return BatchedFieldView{
        buffers_.d_ux, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CUDA};
}

BatchedFieldView BatchedCudaSolver::velocity_y_device() const noexcept {
    return BatchedFieldView{
        buffers_.d_uy, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CUDA};
}

void BatchedCudaSolver::sync_for_external_stream(std::uintptr_t consumer_stream) const {
    if (consumer_stream == 0) {
        AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
        return;
    }
    cudaStream_t target = nullptr;
    if (consumer_stream == 1) {
        target = cudaStreamLegacy;
    } else if (consumer_stream == 2) {
        target = cudaStreamPerThread;
    } else {
        target = reinterpret_cast<cudaStream_t>(consumer_stream);
    }
    if (target == buffers_.stream) {
        return;
    }
    AERO_CUDA_CHECK(cudaEventRecord(buffers_.sync_event, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamWaitEvent(target, buffers_.sync_event, 0));
}

std::vector<ForceResult> BatchedCudaSolver::compute_forces() {
    std::vector<ForceResult> results(batch_size_, ForceResult{0.0, 0.0, 0.0});
    bool any_ready = false;
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (diverged_[b] == 0 && step_counts_[b] > 0) {
            any_ready = true;
            break;
        }
    }
    if (!any_ready) {
        return results;
    }

    AERO_CUDA_CHECK(cudaMemsetAsync(
        buffers_.d_force_accum, 0, 2 * batch_size_ * sizeof(double), buffers_.stream));
    launch_batched_momentum_exchange_forces(
        buffers_, buffers_.d_f_curr, config_.boundary, config_.rho0, any_wall_velocity_,
        /*from_post_collision=*/false, 0, batch_size_);
    if (buffers_.curved_cell_count > 0) {
        launch_batched_curved_force_delta(
            buffers_, buffers_.d_f_curr, config_.boundary, config_.rho0, any_wall_velocity_,
            /*from_post_collision=*/false, 0, batch_size_);
    }
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_force_accum, buffers_.d_force_accum, 2 * batch_size_ * sizeof(double),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));

    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (diverged_[b] != 0 || step_counts_[b] == 0) {
            continue;
        }
        const double fx = buffers_.h_force_accum[2 * b + 0];
        const double fy = buffers_.h_force_accum[2 * b + 1];
        if (!std::isfinite(fx) || !std::isfinite(fy)) {
            mark_slot_diverged_on_device(b);
            continue;
        }
        results[b] = ForceResult{fx, fy, 0.0};
    }
    return results;
}

std::vector<ForceStats> BatchedCudaSolver::step_and_sample_forces(
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride) {
    detail::validate_sampling_args(total_steps, sample_window, sample_stride);
    std::vector<ForceStats> results(
        batch_size_, ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true});

    auto range_has_healthy = [&](std::size_t b0, std::size_t b1) {
        for (std::size_t b = b0; b < b1; ++b) {
            if (diverged_[b] == 0) {
                return true;
            }
        }
        return false;
    };
    if (!range_has_healthy(0, batch_size_)) {
        return results;
    }

    const std::size_t n_samples = sample_window / sample_stride;
    const std::size_t settling = total_steps - n_samples * sample_stride;
    const bool odd_steps = (total_steps & 1U) != 0U;
    const std::size_t chunk_size = choose_l2_batch_chunk(total_steps);

    AERO_CUDA_CHECK(cudaMemsetAsync(
        buffers_.d_force_stats, 0, 5 * batch_size_ * sizeof(double), buffers_.stream));

    for (std::size_t b0 = 0; b0 < batch_size_; b0 += chunk_size) {
        const std::size_t bc = std::min(chunk_size, batch_size_ - b0);
        const std::size_t b1 = b0 + bc;
        if (!range_has_healthy(b0, b1)) {
            continue;
        }

        Scalar* cur = buffers_.d_f_curr;
        Scalar* nxt = buffers_.d_f_next;
        std::size_t next_sample = settling + sample_stride;

        // Unbroken single-pass fused loop per L2-resident batch chunk.
        launch_batched_prologue_collide(
            buffers_, cur, collision_mode_, collide_params_, /*use_active_mask=*/false, b0, bc);

        bool chunk_aborted = false;
        std::size_t since_check = 0;
        for (std::size_t s = 1; s < total_steps; ++s) {
            if (s == next_sample) {
                AERO_CUDA_CHECK(cudaMemsetAsync(
                    buffers_.d_force_accum + 2 * b0, 0, 2 * bc * sizeof(double), buffers_.stream));
                launch_batched_momentum_exchange_forces(
                    buffers_, cur, config_.boundary, config_.rho0, any_wall_velocity_,
                    /*from_post_collision=*/true, b0, bc);
                if (buffers_.curved_cell_count > 0) {
                    launch_batched_curved_force_delta(
                        buffers_, cur, config_.boundary, config_.rho0, any_wall_velocity_,
                        /*from_post_collision=*/true, b0, bc);
                }
                launch_batched_accumulate_force_welford(buffers_, b0, bc);
                next_sample += sample_stride;
            }
            launch_batched_fused_pull_collide(
                buffers_, cur, nxt, collision_mode_, config_.boundary, any_wall_velocity_,
                config_.rho0, config_.u_inlet, collide_params_, /*use_active_mask=*/false, b0, bc);
            if (buffers_.curved_cell_count > 0) {
                launch_batched_curved_fused_pull_collide(
                    buffers_, cur, nxt, collision_mode_, config_.boundary, any_wall_velocity_,
                    config_.rho0, config_.u_inlet, collide_params_,
                    /*use_active_mask=*/false, b0, bc);
            }
            std::swap(cur, nxt);
            for (std::size_t b = b0; b < b1; ++b) {
                if (diverged_[b] == 0) {
                    ++step_counts_[b];
                }
            }
            ++since_check;
            if (since_check >= kDivergeCheckInterval) {
                sync_diverged_flags();
                since_check = 0;
                if (!range_has_healthy(b0, b1)) {
                    chunk_aborted = true;
                    break;
                }
            }
        }
        if (chunk_aborted) {
            continue;
        }

        launch_batched_epilogue_pull_macro(
            buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
            config_.rho0, config_.u_inlet, /*use_active_mask=*/false, /*copy_inactive=*/false,
            b0, bc);
        if (buffers_.curved_cell_count > 0) {
            launch_batched_curved_epilogue_pull_macro(
                buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                config_.rho0, config_.u_inlet, /*use_active_mask=*/false, b0, bc);
        }
        std::swap(cur, nxt);
        for (std::size_t b = b0; b < b1; ++b) {
            if (diverged_[b] == 0) {
                ++step_counts_[b];
            }
        }

        AERO_CUDA_CHECK(cudaMemsetAsync(
            buffers_.d_force_accum + 2 * b0, 0, 2 * bc * sizeof(double), buffers_.stream));
        launch_batched_momentum_exchange_forces(
            buffers_, cur, config_.boundary, config_.rho0, any_wall_velocity_,
            /*from_post_collision=*/false, b0, bc);
        if (buffers_.curved_cell_count > 0) {
            launch_batched_curved_force_delta(
                buffers_, cur, config_.boundary, config_.rho0, any_wall_velocity_,
                /*from_post_collision=*/false, b0, bc);
        }
        launch_batched_accumulate_force_welford(buffers_, b0, bc);
    }

    if (odd_steps) {
        buffers_.swap_populations();
    }

    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_diverged, buffers_.d_diverged, batch_size_ * sizeof(int),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_force_stats, buffers_.d_force_stats, 5 * batch_size_ * sizeof(double),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    host_fields_dirty_ = true;

    const double inv_n = 1.0 / static_cast<double>(n_samples);
    const bool has_curved = (buffers_.curved_cell_count > 0);
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (buffers_.h_diverged[b] != 0) {
            diverged_[b] = 1;
            continue;
        }
        const double* st = buffers_.h_force_stats + 5 * b;
        const double fx_mean = st[1];
        const double fy_mean = st[2];
        const double fx_rms = std::sqrt(std::max(0.0, st[3] * inv_n));
        const double fy_rms = std::sqrt(std::max(0.0, st[4] * inv_n));
        if (!std::isfinite(fx_mean) || !std::isfinite(fy_mean) ||
            !std::isfinite(fx_rms) || !std::isfinite(fy_rms)) {
            mark_slot_diverged_on_device(b);
            continue;
        }
        if (has_curved) {
            curved_f_star_valid_[b] = 1;
        }
        results[b] = ForceStats{fx_mean, fy_mean, 0.0, fx_rms, fy_rms, 0.0, n_samples, false};
    }
    refresh_any_diverged();
    return results;
}

std::vector<double> BatchedCudaSolver::total_masses() const {
    AERO_CUDA_CHECK(cudaMemsetAsync(
        buffers_.d_mass_accum, 0, batch_size_ * sizeof(double), buffers_.stream));
    launch_batched_total_mass(buffers_);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_mass_accum, buffers_.d_mass_accum, batch_size_ * sizeof(double),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    return std::vector<double>(buffers_.h_mass_accum, buffers_.h_mass_accum + batch_size_);
}

std::unique_ptr<IBatchedSolver> create_batched_cuda_solver(
    const SolverConfig& config, std::size_t batch_size) {
    return std::make_unique<BatchedCudaSolver>(config, batch_size);
}

} // namespace aero_rl::cuda
