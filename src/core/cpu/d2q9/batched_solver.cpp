#include "core/cpu/d2q9/batched_solver.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "core/cpu/d2q9/forces.hpp"
#include "core/cpu/d2q9/step_fused.hpp"
#include "core/cpu/omp_utils.hpp"
#include "core/validation.hpp"

namespace aero_rl::cpu {

BatchedCpuSolver::BatchedCpuSolver(const SolverConfig& config, std::size_t batch_size)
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
    collide_params_.sponge_x0 = rp.sponge_x0;
    collide_params_.sponge_inv_w = rp.sponge_inv_w;
    collide_params_.sponge_strength = rp.sponge_strength;
    collide_params_.is_trt = rp.is_trt;

    grad_params_.tau0 = rp.tau0;
    grad_params_.three_nu = rp.three_nu;
    grad_params_.wp = rp.omega_plus;
    grad_params_.wm = rp.omega_minus;
    grad_params_.smag_coeff = rp.smag_coeff;
    grad_params_.vreman_cv = rp.vreman_cv;
    grad_params_.hrr_sigma = rp.hrr_sigma;
    grad_params_.trt_magic = config_.trt_magic;
    grad_params_.sponge_x0 = rp.sponge_x0;
    grad_params_.sponge_inv_w = rp.sponge_inv_w;
    grad_params_.sponge_strength = rp.sponge_strength;
    grad_params_.collision = config_.collision;
    grad_params_.use_vreman = rp.use_vreman;
    use_grad_step_ = rp.use_grad_step;

    if (rp.is_rr) {
        collision_mode_ = CollisionMode::RR;
    } else if (rp.use_les) {
        collision_mode_ = CollisionMode::Les;
    } else if (rp.use_sponge) {
        collision_mode_ = CollisionMode::Sponge;
    } else {
        collision_mode_ = CollisionMode::Laminar;
    }

    num_cells_ = config_.nx * config_.ny;
    const std::size_t total_cells = batch_size_ * num_cells_;

    f_curr_.resize(batch_size_);
    f_next_.resize(batch_size_);
    for (std::size_t b = 0; b < batch_size_; ++b) {
        for (int q = 0; q < kQ; ++q) {
            f_curr_[b][q].assign(num_cells_, Scalar{0});
            f_next_[b][q].assign(num_cells_, Scalar{0});
        }
    }

    rho_.assign(total_cells, Scalar{1});
    ux_.assign(total_cells, Scalar{0});
    uy_.assign(total_cells, Scalar{0});
    mask_.assign(total_cells, std::uint8_t{0});
    row_near_solid_.assign(batch_size_ * config_.ny, std::uint8_t{0});
    env_wall_indices_.resize(batch_size_);
    env_has_wall_.assign(batch_size_, std::uint8_t{0});
    curved_f_star_valid_.assign(batch_size_, std::uint8_t{0});
    slot_nu_.assign(batch_size_, config_.nu);
    slot_u_inlet_.assign(batch_size_, config_.u_inlet);
    slot_collide_params_.assign(batch_size_, collide_params_);
    slot_grad_params_.assign(batch_size_, grad_params_);
    step_counts_.assign(batch_size_, std::size_t{0});
    diverged_.assign(batch_size_, std::uint8_t{0});

    reset_all();
}

CpuGridSlice BatchedCpuSolver::slice_env(
    std::size_t b, bool include_curved_f_star) noexcept {
    const std::size_t off = b * num_cells_;
    const bool wall_alloc = !wall_ux_.empty();
    const std::size_t m = curved_cells_.size();
    const std::size_t curved_stride = curved_q_.size();
    return CpuGridSlice{
        config_.nx,
        config_.ny,
        num_cells_,
        &f_curr_[b],
        &f_next_[b],
        rho_.data() + off,
        ux_.data() + off,
        uy_.data() + off,
        mask_.data() + off,
        row_near_solid_.data() + b * config_.ny,
        wall_alloc ? (wall_ux_.data() + off) : nullptr,
        wall_alloc ? (wall_uy_.data() + off) : nullptr,
        (m > 0) ? curved_cells_.data() : nullptr,
        (m > 0) ? curved_q_.data() : nullptr,
        (m > 0 && include_curved_f_star) ? (curved_f_star_out_.data() + b * curved_stride) : nullptr,
        m,
    };
}

void BatchedCpuSolver::ensure_wall_velocities_allocated() {
    const std::size_t total_cells = batch_size_ * num_cells_;
    if (wall_ux_.size() != total_cells) {
        wall_ux_.assign(total_cells, Scalar{0});
        wall_uy_.assign(total_cells, Scalar{0});
    }
}

void BatchedCpuSolver::clear_wall_velocities_env(std::size_t b) noexcept {
    if (env_has_wall_[b] == 0) {
        return;
    }
    const std::size_t off = b * num_cells_;
    for (const std::size_t idx : env_wall_indices_[b]) {
        wall_ux_[off + idx] = Scalar{0};
        wall_uy_[off + idx] = Scalar{0};
    }
    env_wall_indices_[b].clear();
    env_has_wall_[b] = 0;
}

void BatchedCpuSolver::reset_env(std::size_t b) noexcept {
    clear_wall_velocities_env(b);
    CpuGridSlice grid = slice_env(b);
    const Scalar u_init = slot_u_inlet_[b];
    for (std::size_t idx = 0; idx < num_cells_; ++idx) {
        const Scalar ux_init = (grid.mask[idx] != 0) ? Scalar{0} : u_init;
        set_cell_equilibrium(grid, idx, config_.rho0, ux_init, Scalar{0});
    }
    step_counts_[b] = 0;
    diverged_[b] = 0;
    curved_f_star_valid_[b] = 0;
}

void BatchedCpuSolver::apply_mask_env(std::size_t b, const std::uint8_t* mask_src) {
    clear_wall_velocities_env(b);
    CpuGridSlice grid = slice_env(b);
    apply_obstacle_mask_refill_2d(grid, mask_src, config_.boundary, config_.rho0);
    compute_row_solid_flags(
        grid.mask, config_.nx, config_.ny, row_near_solid_.data() + b * config_.ny);
}

void BatchedCpuSolver::refresh_any_diverged() noexcept {
    any_diverged_ = false;
    for (const std::uint8_t flag : diverged_) {
        if (flag != 0) {
            any_diverged_ = true;
            return;
        }
    }
}

void BatchedCpuSolver::reset_all() {
    for (std::size_t b = 0; b < batch_size_; ++b) {
        reset_env(b);
    }
    any_diverged_ = false;
}

void BatchedCpuSolver::reset_masked(const std::uint8_t* env_mask, std::size_t batch_size) {
    detail::validate_env_mask(env_mask, batch_size, batch_size_);
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (env_mask[b] != 0) {
            reset_env(b);
        }
    }
    refresh_any_diverged();
}

void BatchedCpuSolver::set_obstacle_mask_all(const std::uint8_t* mask, std::size_t cell_count) {
    detail::validate_obstacle_mask(mask, cell_count, num_cells_, /*is_3d=*/false);
    clear_curved_boundaries();
    for (std::size_t b = 0; b < batch_size_; ++b) {
        apply_mask_env(b, mask);
    }
}

void BatchedCpuSolver::set_obstacle_masks(const std::uint8_t* masks, std::size_t total_size) {
    if (masks == nullptr) {
        throw std::invalid_argument("Batched obstacle masks pointer must not be null.");
    }
    if (total_size != batch_size_ * num_cells_) {
        throw std::invalid_argument("Batched obstacle masks size must equal batch_size * nx * ny.");
    }
    clear_curved_boundaries();
    for (std::size_t b = 0; b < batch_size_; ++b) {
        apply_mask_env(b, masks + b * num_cells_);
    }
}

void BatchedCpuSolver::set_obstacle_mask_env(
    std::size_t env_id, const std::uint8_t* mask, std::size_t cell_count) {
    detail::validate_env_index(env_id, batch_size_);
    detail::validate_obstacle_mask(mask, cell_count, num_cells_, /*is_3d=*/false);
    clear_curved_boundaries();
    apply_mask_env(env_id, mask);
}

void BatchedCpuSolver::clear_wall_velocities() {
    for (std::size_t b = 0; b < batch_size_; ++b) {
        clear_wall_velocities_env(b);
    }
}

void BatchedCpuSolver::clear_wall_velocities_masked(
    const std::uint8_t* env_mask, std::size_t batch_size) {
    detail::validate_env_mask(env_mask, batch_size, batch_size_);
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (env_mask[b] != 0) {
            clear_wall_velocities_env(b);
        }
    }
}

void BatchedCpuSolver::set_wall_velocity_cells_batched(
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
        mask_.data(), batch_size_, num_cells_, shared_indices, ux, uy, uz,
        count_per_env, /*is_3d=*/false);

    clear_wall_velocities();
    const bool any_nonzero = std::any_of(
        env_nonzero.begin(), env_nonzero.end(), [](std::uint8_t v) { return v != 0; });
    if (!any_nonzero) {
        return;
    }

    ensure_wall_velocities_allocated();
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (env_nonzero[b] == 0) {
            continue;
        }
        const std::size_t off = b * num_cells_;
        const std::size_t row = b * count_per_env;
        env_wall_indices_[b].assign(shared_indices, shared_indices + count_per_env);
        for (std::size_t k = 0; k < count_per_env; ++k) {
            const std::size_t idx = shared_indices[k];
            wall_ux_[off + idx] = ux[row + k];
            wall_uy_[off + idx] = uy[row + k];
        }
        env_has_wall_[b] = 1;
    }
}

void BatchedCpuSolver::clear_curved_boundaries() {
    curved_cells_.clear();
    curved_q_.clear();
    curved_f_star_out_.clear();
    std::fill(curved_f_star_valid_.begin(), curved_f_star_valid_.end(), std::uint8_t{0});
}

void BatchedCpuSolver::set_curved_boundary_links_all(
    const std::size_t* fluid_cells,
    const std::uint8_t* dirs,
    const Scalar* q_values,
    std::size_t count) {
    if (count == 0) {
        clear_curved_boundaries();
        return;
    }
    auto packed = detail::pack_and_validate_curved_links_2d_batched(
        mask_.data(), batch_size_, config_.nx, config_.ny, config_.boundary,
        fluid_cells, dirs, q_values, count);
    curved_cells_ = std::move(packed.cells);
    curved_q_ = std::move(packed.q);
    curved_f_star_out_.assign(batch_size_ * curved_q_.size(), Scalar{0});
    std::fill(curved_f_star_valid_.begin(), curved_f_star_valid_.end(), std::uint8_t{0});
}

void BatchedCpuSolver::set_slot_flow_params(
    const Scalar* nu_per_env,
    const Scalar* u_inlet_per_env,
    std::size_t batch_size) {
    detail::validate_slot_flow_params(nu_per_env, u_inlet_per_env, batch_size, batch_size_);
    for (std::size_t b = 0; b < batch_size_; ++b) {
        const Scalar nu_b = (nu_per_env != nullptr) ? nu_per_env[b] : config_.nu;
        slot_nu_[b] = nu_b;
        SolverConfig cfg_b = config_;
        cfg_b.nu = nu_b;
        const auto rp_b = detail::compute_relaxation_params(cfg_b);
        CollideParams cp = collide_params_;
        cp.tau0 = rp_b.tau0;
        cp.three_nu = rp_b.three_nu;
        cp.wp = rp_b.omega_plus;
        cp.wm = rp_b.omega_minus;
        slot_collide_params_[b] = cp;
        GradCollideParams2D gp = grad_params_;
        gp.tau0 = rp_b.tau0;
        gp.three_nu = rp_b.three_nu;
        gp.wp = rp_b.omega_plus;
        gp.wm = rp_b.omega_minus;
        slot_grad_params_[b] = gp;
        slot_u_inlet_[b] = (u_inlet_per_env != nullptr) ? u_inlet_per_env[b] : config_.u_inlet;
    }
}

void BatchedCpuSolver::save_snapshot_slot(std::size_t snapshot_id, std::size_t src_env) {
    detail::validate_snapshot_slot(snapshot_id);
    detail::validate_env_index(src_env, batch_size_);
    if (diverged_[src_env] != 0) {
        throw std::runtime_error("Cannot save snapshot from a diverged environment slot.");
    }
    if (snapshot_id >= snapshots_.size()) {
        snapshots_.resize(snapshot_id + 1);
    }
    CpuSnapshot& snap = snapshots_[snapshot_id];
    const std::size_t off = src_env * num_cells_;
    for (int q = 0; q < kQ; ++q) {
        snap.f_curr[q] = f_curr_[src_env][q];
    }
    snap.rho.assign(rho_.begin() + static_cast<std::ptrdiff_t>(off),
                    rho_.begin() + static_cast<std::ptrdiff_t>(off + num_cells_));
    snap.ux.assign(ux_.begin() + static_cast<std::ptrdiff_t>(off),
                   ux_.begin() + static_cast<std::ptrdiff_t>(off + num_cells_));
    snap.uy.assign(uy_.begin() + static_cast<std::ptrdiff_t>(off),
                   uy_.begin() + static_cast<std::ptrdiff_t>(off + num_cells_));
    snap.mask.assign(mask_.begin() + static_cast<std::ptrdiff_t>(off),
                     mask_.begin() + static_cast<std::ptrdiff_t>(off + num_cells_));
    snap.step_count = step_counts_[src_env];

    snap.wall_indices = env_wall_indices_[src_env];
    snap.wall_ux.resize(snap.wall_indices.size());
    snap.wall_uy.resize(snap.wall_indices.size());
    for (std::size_t k = 0; k < snap.wall_indices.size(); ++k) {
        const std::size_t idx = snap.wall_indices[k];
        snap.wall_ux[k] = wall_ux_[off + idx];
        snap.wall_uy[k] = wall_uy_[off + idx];
    }
    snap.curved_cells = curved_cells_;
    snap.curved_q = curved_q_;
    const std::size_t curved_stride = curved_q_.size();
    if (curved_stride > 0) {
        const std::size_t c_off = src_env * curved_stride;
        snap.curved_f_star_out.assign(
            curved_f_star_out_.begin() + static_cast<std::ptrdiff_t>(c_off),
            curved_f_star_out_.begin() + static_cast<std::ptrdiff_t>(c_off + curved_stride));
        snap.curved_f_star_valid = (curved_f_star_valid_[src_env] != 0);
    } else {
        snap.curved_f_star_out.clear();
        snap.curved_f_star_valid = false;
    }
    snap.valid = true;
}

void BatchedCpuSolver::restore_snapshot_slot_masked(
    std::size_t snapshot_id, const std::uint8_t* env_mask, std::size_t batch_size) {
    detail::validate_snapshot_slot(snapshot_id);
    detail::validate_env_mask(env_mask, batch_size, batch_size_);
    if (!has_snapshot_slot(snapshot_id)) {
        throw std::runtime_error("No snapshot has been saved in the requested snapshot slot.");
    }
    const CpuSnapshot& snap = snapshots_[snapshot_id];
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
        (snap.curved_cells == curved_cells_ && snap.curved_q == curved_q_);
    if (!same_topology && !all_restore) {
        throw std::runtime_error(
            "Cannot partially restore a snapshot whose shared curved boundary topology differs "
            "from the active solver; restore all slots or align curved boundaries first.");
    }

    if (!same_topology) {
        if (snap.curved_cells.empty()) {
            clear_curved_boundaries();
        } else {
            curved_cells_ = snap.curved_cells;
            curved_q_ = snap.curved_q;
            curved_f_star_out_.assign(batch_size_ * curved_q_.size(), Scalar{0});
            std::fill(curved_f_star_valid_.begin(), curved_f_star_valid_.end(), std::uint8_t{0});
        }
    }

    const bool snap_has_wall = !snap.wall_indices.empty();
    if (snap_has_wall) {
        ensure_wall_velocities_allocated();
    }
    const std::size_t curved_stride = curved_q_.size();

    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (env_mask[b] == 0) {
            continue;
        }
        const std::size_t off = b * num_cells_;
        for (int q = 0; q < kQ; ++q) {
            std::copy(snap.f_curr[q].begin(), snap.f_curr[q].end(), f_curr_[b][q].begin());
        }
        std::copy(snap.rho.begin(), snap.rho.end(), rho_.data() + off);
        std::copy(snap.ux.begin(), snap.ux.end(), ux_.data() + off);
        std::copy(snap.uy.begin(), snap.uy.end(), uy_.data() + off);
        std::copy(snap.mask.begin(), snap.mask.end(), mask_.data() + off);
        compute_row_solid_flags(
            mask_.data() + off, config_.nx, config_.ny, row_near_solid_.data() + b * config_.ny);
        step_counts_[b] = snap.step_count;
        diverged_[b] = 0;

        clear_wall_velocities_env(b);
        if (snap_has_wall) {
            env_wall_indices_[b] = snap.wall_indices;
            for (std::size_t k = 0; k < snap.wall_indices.size(); ++k) {
                const std::size_t idx = snap.wall_indices[k];
                wall_ux_[off + idx] = snap.wall_ux[k];
                wall_uy_[off + idx] = snap.wall_uy[k];
            }
            env_has_wall_[b] = 1;
        }
        if (curved_stride > 0) {
            curved_f_star_valid_[b] = snap.curved_f_star_valid ? std::uint8_t{1} : std::uint8_t{0};
            if (snap.curved_f_star_valid) {
                std::copy(
                    snap.curved_f_star_out.begin(), snap.curved_f_star_out.end(),
                    curved_f_star_out_.data() + b * curved_stride);
            }
        }
    }
    refresh_any_diverged();
}

void BatchedCpuSolver::step_impl(
    const std::uint8_t* active_mask, std::size_t n_steps) noexcept {
    if (n_steps == 0) {
        return;
    }
    std::size_t active_count = 0;
    std::size_t single_env = 0;
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (diverged_[b] == 0 && (active_mask == nullptr || active_mask[b] != 0)) {
            ++active_count;
            single_env = b;
        }
    }
    if (active_count == 0) {
        return;
    }

    if (active_count == 1) {
        bool slot_div = false;
        if (use_grad_step_) {
            run_grad_steps_2d(
                slice_env(single_env), config_.boundary, env_has_wall_[single_env] != 0,
                config_.rho0, slot_u_inlet_[single_env], config_.outlet, config_.outlet_sigma,
                slot_grad_params_[single_env], n_steps, step_counts_[single_env], slot_div,
                /*use_omp=*/true);
        } else {
            run_fused_steps_2d(
                slice_env(single_env), collision_mode_, config_.boundary,
                env_has_wall_[single_env] != 0, config_.rho0, slot_u_inlet_[single_env],
                config_.outlet, config_.outlet_sigma, slot_collide_params_[single_env],
                n_steps, step_counts_[single_env], slot_div, /*use_omp=*/true);
        }
        if (slot_div) {
            diverged_[single_env] = 1;
            any_diverged_ = true;
        } else if (!curved_cells_.empty()) {
            curved_f_star_valid_[single_env] = 1;
        }
        return;
    }

    // Parallelize across independent environment slots (zero inter-step barriers, L2 cache local).
    [[maybe_unused]] const int n_threads = choose_batch_omp_threads(active_count);
    const auto batch_s = static_cast<std::ptrdiff_t>(batch_size_);
    const bool has_curved = !curved_cells_.empty();
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) if (n_threads > 1) schedule(dynamic, 1)
#endif
    for (std::ptrdiff_t bi = 0; bi < batch_s; ++bi) {
        const auto b = static_cast<std::size_t>(bi);
        if (diverged_[b] != 0 || (active_mask != nullptr && active_mask[b] == 0)) {
            continue;
        }
        bool slot_div = false;
        if (use_grad_step_) {
            run_grad_steps_2d(
                slice_env(b), config_.boundary, env_has_wall_[b] != 0,
                config_.rho0, slot_u_inlet_[b], config_.outlet, config_.outlet_sigma,
                slot_grad_params_[b], n_steps, step_counts_[b], slot_div, /*use_omp=*/false);
        } else {
            run_fused_steps_2d(
                slice_env(b), collision_mode_, config_.boundary,
                env_has_wall_[b] != 0, config_.rho0, slot_u_inlet_[b],
                config_.outlet, config_.outlet_sigma, slot_collide_params_[b],
                n_steps, step_counts_[b], slot_div, /*use_omp=*/false);
        }
        if (slot_div) {
            diverged_[b] = 1;
        } else if (has_curved) {
            curved_f_star_valid_[b] = 1;
        }
    }
    refresh_any_diverged();
}

void BatchedCpuSolver::step(std::size_t n_steps) {
    step_impl(nullptr, n_steps);
}

void BatchedCpuSolver::step_masked(
    const std::uint8_t* active_mask, std::size_t batch_size, std::size_t n_steps) {
    detail::validate_env_mask(active_mask, batch_size, batch_size_);
    step_impl(active_mask, n_steps);
}

BatchedFieldView BatchedCpuSolver::density() const noexcept {
    return BatchedFieldView{rho_.data(), batch_size_, config_.nx, config_.ny, 1, DeviceType::CPU};
}

BatchedFieldView BatchedCpuSolver::velocity_x() const noexcept {
    return BatchedFieldView{ux_.data(), batch_size_, config_.nx, config_.ny, 1, DeviceType::CPU};
}

BatchedFieldView BatchedCpuSolver::velocity_y() const noexcept {
    return BatchedFieldView{uy_.data(), batch_size_, config_.nx, config_.ny, 1, DeviceType::CPU};
}

std::vector<ForceResult> BatchedCpuSolver::compute_forces() {
    std::vector<ForceResult> results(batch_size_, ForceResult{0.0, 0.0, 0.0});
    [[maybe_unused]] const int n_threads = choose_batch_omp_threads(batch_size_);
    const bool inner_omp = (batch_size_ == 1);
    const auto batch_s = static_cast<std::ptrdiff_t>(batch_size_);
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) if (n_threads > 1) schedule(static)
#endif
    for (std::ptrdiff_t bi = 0; bi < batch_s; ++bi) {
        const auto b = static_cast<std::size_t>(bi);
        if (diverged_[b] != 0 || step_counts_[b] == 0) {
            continue;
        }
        bool slot_div = false;
        results[b] = compute_obstacle_forces(
            slice_env(b, /*include_curved_f_star=*/curved_f_star_valid_[b] != 0),
            config_.boundary, config_.rho0,
            env_has_wall_[b] != 0, slot_div, /*from_post_collision=*/false, inner_omp);
        if (slot_div) {
            diverged_[b] = 1;
        }
    }
    refresh_any_diverged();
    return results;
}

std::vector<ForceStats> BatchedCpuSolver::step_and_sample_forces(
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride) {
    detail::validate_sampling_args(total_steps, sample_window, sample_stride);
    std::vector<ForceStats> results(
        batch_size_, ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true});

    std::size_t healthy_count = 0;
    std::size_t single_env = 0;
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (diverged_[b] == 0) {
            ++healthy_count;
            single_env = b;
        }
    }
    if (healthy_count == 0) {
        return results;
    }

    if (healthy_count == 1) {
        bool slot_div = false;
        results[single_env] = use_grad_step_
            ? run_grad_step_and_sample_2d(
                  slice_env(single_env), config_.boundary, env_has_wall_[single_env] != 0,
                  config_.rho0, slot_u_inlet_[single_env], config_.outlet, config_.outlet_sigma,
                  slot_grad_params_[single_env], total_steps, sample_window, sample_stride,
                  step_counts_[single_env], slot_div, /*use_omp=*/true)
            : run_fused_step_and_sample_2d(
                  slice_env(single_env), collision_mode_, config_.boundary,
                  env_has_wall_[single_env] != 0, config_.rho0, slot_u_inlet_[single_env],
                  config_.outlet, config_.outlet_sigma, slot_collide_params_[single_env],
                  total_steps, sample_window, sample_stride,
                  step_counts_[single_env], slot_div, /*use_omp=*/true);
        if (slot_div) {
            diverged_[single_env] = 1;
            any_diverged_ = true;
        } else if (!curved_cells_.empty()) {
            curved_f_star_valid_[single_env] = 1;
        }
        return results;
    }

    [[maybe_unused]] const int n_threads = choose_batch_omp_threads(healthy_count);
    const auto batch_s = static_cast<std::ptrdiff_t>(batch_size_);
    const bool has_curved = !curved_cells_.empty();
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) if (n_threads > 1) schedule(dynamic, 1)
#endif
    for (std::ptrdiff_t bi = 0; bi < batch_s; ++bi) {
        const auto b = static_cast<std::size_t>(bi);
        if (diverged_[b] != 0) {
            continue;
        }
        bool slot_div = false;
        results[b] = use_grad_step_
            ? run_grad_step_and_sample_2d(
                  slice_env(b), config_.boundary, env_has_wall_[b] != 0,
                  config_.rho0, slot_u_inlet_[b], config_.outlet, config_.outlet_sigma,
                  slot_grad_params_[b], total_steps, sample_window, sample_stride,
                  step_counts_[b], slot_div, /*use_omp=*/false)
            : run_fused_step_and_sample_2d(
                  slice_env(b), collision_mode_, config_.boundary,
                  env_has_wall_[b] != 0, config_.rho0, slot_u_inlet_[b],
                  config_.outlet, config_.outlet_sigma, slot_collide_params_[b],
                  total_steps, sample_window, sample_stride,
                  step_counts_[b], slot_div, /*use_omp=*/false);
        if (slot_div) {
            diverged_[b] = 1;
        } else if (has_curved) {
            curved_f_star_valid_[b] = 1;
        }
    }
    refresh_any_diverged();
    return results;
}

std::vector<double> BatchedCpuSolver::total_masses() const {
    std::vector<double> masses(batch_size_, 0.0);
    for (std::size_t b = 0; b < batch_size_; ++b) {
        const std::size_t off = b * num_cells_;
        double mass = 0.0;
        for (std::size_t idx = 0; idx < num_cells_; ++idx) {
            if (mask_[off + idx] == 0) {
                mass += static_cast<double>(rho_[off + idx]);
            }
        }
        masses[b] = mass;
    }
    return masses;
}

std::unique_ptr<IBatchedSolver> create_batched_cpu_solver(
    const SolverConfig& config, std::size_t batch_size) {
    return std::make_unique<BatchedCpuSolver>(config, batch_size);
}

} // namespace aero_rl::cpu
