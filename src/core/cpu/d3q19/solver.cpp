#include "core/cpu/d3q19/solver.hpp"

#include <cstddef>
#include <stdexcept>

#include "core/cpu/d3q19/forces.hpp"
#include "core/cpu/d3q19/step_fused.hpp"
#include "core/cpu/omp_utils.hpp"
#include "core/validation.hpp"

namespace aero_rl::cpu::d3q19 {

CpuSolver3D::CpuSolver3D(const SolverConfig& config) : config_(config) {
    detail::validate_solver_config(config_, /*is_3d=*/true);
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

    grid_.allocate(config_.nx, config_.ny, config_.nz);
    reset();
}

void CpuSolver3D::reset() {
    clear_wall_velocities();
    for (std::size_t idx = 0; idx < grid_.num_cells; ++idx) {
        const Scalar ux_init = (grid_.mask[idx] != 0) ? Scalar{0} : config_.u_inlet;
        set_cell_equilibrium(grid_, idx, config_.rho0, ux_init, Scalar{0}, Scalar{0});
    }
    step_count_ = 0;
    diverged_ = false;
    grid_.curved_f_star_valid = false;
}

void CpuSolver3D::set_obstacle_mask(const std::uint8_t* mask, std::size_t size) {
    detail::validate_obstacle_mask(mask, size, grid_.num_cells, /*is_3d=*/true);
    clear_wall_velocities();
    clear_curved_boundaries();

    apply_obstacle_mask_refill_3d(grid_, mask, config_.boundary, config_.rho0);
    detail::collect_active_body_ids(grid_.mask.data(), grid_.num_cells, present_body_ids_);
    grid_.update_row_solid_flags();
}

void CpuSolver3D::clear_wall_velocities() {
    if (!has_wall_velocity_) {
        return;
    }
    for (const std::size_t idx : active_wall_indices_) {
        grid_.wall_ux[idx] = Scalar{0};
        grid_.wall_uy[idx] = Scalar{0};
        grid_.wall_uz[idx] = Scalar{0};
    }
    active_wall_indices_.clear();
    has_wall_velocity_ = false;
}

void CpuSolver3D::set_wall_velocity_cells(
    const std::size_t* indices,
    const Scalar* ux,
    const Scalar* uy,
    const Scalar* uz,
    std::size_t count) {
    if (count == 0) {
        clear_wall_velocities();
        return;
    }
    const bool any_nonzero = detail::validate_wall_velocity_cells(
        grid_.mask.data(), grid_.num_cells, indices, ux, uy, uz, count, /*is_3d=*/true);

    clear_wall_velocities();
    if (!any_nonzero) {
        return;
    }
    grid_.ensure_wall_velocities_allocated();
    active_wall_indices_.assign(indices, indices + count);
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t idx = indices[k];
        grid_.wall_ux[idx] = ux[k];
        grid_.wall_uy[idx] = uy[k];
        grid_.wall_uz[idx] = uz[k];
    }
    has_wall_velocity_ = true;
}

void CpuSolver3D::clear_curved_boundaries() {
    grid_.curved_cells.clear();
    grid_.curved_q.clear();
    grid_.curved_f_star_out.clear();
    grid_.curved_f_star_valid = false;
}

void CpuSolver3D::set_curved_boundary_links(
    const std::size_t* fluid_cells,
    const std::uint8_t* dirs,
    const Scalar* q_values,
    std::size_t count) {
    if (count == 0) {
        clear_curved_boundaries();
        return;
    }
    auto packed = detail::pack_and_validate_curved_links_3d(
        grid_.mask.data(), grid_.nx, grid_.ny, grid_.nz, config_.boundary,
        fluid_cells, dirs, q_values, count);
    grid_.curved_cells = std::move(packed.cells);
    grid_.curved_q = std::move(packed.q);
    grid_.curved_f_star_out.assign(grid_.curved_q.size(), Scalar{0});
    grid_.curved_f_star_valid = false;
}

void CpuSolver3D::save_snapshot() {
    if (diverged_) {
        throw std::runtime_error("Cannot save snapshot from a diverged solver state.");
    }
    for (int i = 0; i < kQ; ++i) {
        snapshot_.f_curr[i] = grid_.f_curr[i];
    }
    snapshot_.rho = grid_.rho;
    snapshot_.ux = grid_.ux;
    snapshot_.uy = grid_.uy;
    snapshot_.uz = grid_.uz;
    snapshot_.mask = grid_.mask;
    snapshot_.step_count = step_count_;

    snapshot_.wall_indices = active_wall_indices_;
    snapshot_.wall_ux.resize(active_wall_indices_.size());
    snapshot_.wall_uy.resize(active_wall_indices_.size());
    snapshot_.wall_uz.resize(active_wall_indices_.size());
    for (std::size_t k = 0; k < active_wall_indices_.size(); ++k) {
        const std::size_t idx = active_wall_indices_[k];
        snapshot_.wall_ux[k] = grid_.wall_ux[idx];
        snapshot_.wall_uy[k] = grid_.wall_uy[idx];
        snapshot_.wall_uz[k] = grid_.wall_uz[idx];
    }
    snapshot_.curved_cells = grid_.curved_cells;
    snapshot_.curved_q = grid_.curved_q;
    snapshot_.curved_f_star_out = grid_.curved_f_star_out;
    snapshot_.curved_f_star_valid = grid_.curved_f_star_valid;
    snapshot_.valid = true;
}

void CpuSolver3D::restore_snapshot() {
    if (!snapshot_.valid) {
        throw std::runtime_error("No snapshot has been saved yet.");
    }
    for (int i = 0; i < kQ; ++i) {
        grid_.f_curr[i] = snapshot_.f_curr[i];
    }
    grid_.rho = snapshot_.rho;
    grid_.ux = snapshot_.ux;
    grid_.uy = snapshot_.uy;
    grid_.uz = snapshot_.uz;
    grid_.mask = snapshot_.mask;
    grid_.update_row_solid_flags();
    detail::collect_active_body_ids(grid_.mask.data(), grid_.num_cells, present_body_ids_);
    step_count_ = snapshot_.step_count;
    diverged_ = false;

    clear_wall_velocities();
    if (!snapshot_.wall_indices.empty()) {
        grid_.ensure_wall_velocities_allocated();
        active_wall_indices_ = snapshot_.wall_indices;
        for (std::size_t k = 0; k < active_wall_indices_.size(); ++k) {
            const std::size_t idx = active_wall_indices_[k];
            grid_.wall_ux[idx] = snapshot_.wall_ux[k];
            grid_.wall_uy[idx] = snapshot_.wall_uy[k];
            grid_.wall_uz[idx] = snapshot_.wall_uz[k];
        }
        has_wall_velocity_ = true;
    }
    grid_.curved_cells = snapshot_.curved_cells;
    grid_.curved_q = snapshot_.curved_q;
    grid_.curved_f_star_out = snapshot_.curved_f_star_out;
    grid_.curved_f_star_valid = snapshot_.curved_f_star_valid;
}

void CpuSolver3D::step(std::size_t n_steps) {
    if (diverged_ || n_steps == 0) {
        return;
    }
    if (use_grad_step_) {
        run_grad_steps_3d(
            grid_, config_.boundary, has_wall_velocity_,
            config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
            grad_params_, n_steps, step_count_, diverged_);
    } else {
        run_fused_steps_3d(
            grid_, collision_mode_, config_.boundary, has_wall_velocity_,
            config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
            collide_params_, n_steps, step_count_, diverged_);
    }
    if (!diverged_ && !grid_.curved_cells.empty()) {
        grid_.curved_f_star_valid = true;
    }
}

FieldView CpuSolver3D::density() const noexcept {
    return FieldView{grid_.rho.data(), grid_.nx, grid_.ny, grid_.nz, DeviceType::CPU};
}

FieldView CpuSolver3D::velocity_x() const noexcept {
    return FieldView{grid_.ux.data(), grid_.nx, grid_.ny, grid_.nz, DeviceType::CPU};
}

FieldView CpuSolver3D::velocity_y() const noexcept {
    return FieldView{grid_.uy.data(), grid_.nx, grid_.ny, grid_.nz, DeviceType::CPU};
}

FieldView CpuSolver3D::velocity_z() const noexcept {
    return FieldView{grid_.uz.data(), grid_.nx, grid_.ny, grid_.nz, DeviceType::CPU};
}

ForceResult CpuSolver3D::compute_forces() {
    if (diverged_ || step_count_ == 0) {
        return ForceResult{0.0, 0.0, 0.0};
    }
    return compute_obstacle_forces(
        grid_, config_.boundary, config_.rho0, has_wall_velocity_, diverged_,
        /*from_post_collision=*/false);
}

WrenchResult CpuSolver3D::compute_wrench(double ref_x, double ref_y, double ref_z) {
    detail::validate_reference_point(ref_x, ref_y, ref_z);
    if (diverged_ || step_count_ == 0 || !detail::any_active_body_id(present_body_ids_)) {
        return WrenchResult{};
    }
    return compute_obstacle_wrench(
        grid_, config_.boundary, config_.rho0, has_wall_velocity_,
        ref_x, ref_y, ref_z, diverged_);
}

std::vector<BodyWrenchResult> CpuSolver3D::compute_body_wrenches(
    double ref_x, double ref_y, double ref_z) {
    detail::validate_reference_point(ref_x, ref_y, ref_z);
    if (diverged_ || !detail::any_active_body_id(present_body_ids_)) {
        return {};
    }
    if (step_count_ == 0) {
        std::vector<BodyWrenchResult> zeros;
        for (std::size_t id = 1; id < present_body_ids_.size(); ++id) {
            if (present_body_ids_[id]) {
                zeros.push_back(BodyWrenchResult{static_cast<std::uint8_t>(id), WrenchResult{}});
            }
        }
        return zeros;
    }
    return compute_obstacle_body_wrenches(
        grid_, present_body_ids_, config_.boundary, config_.rho0, has_wall_velocity_,
        ref_x, ref_y, ref_z, diverged_);
}

ForceStats CpuSolver3D::step_and_sample_forces(
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride) {
    detail::validate_sampling_args(total_steps, sample_window, sample_stride);
    if (diverged_) {
        return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
    }
    const ForceStats stats = use_grad_step_
        ? run_grad_step_and_sample_3d(
              grid_, config_.boundary, has_wall_velocity_,
              config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
              grad_params_, total_steps, sample_window, sample_stride, step_count_, diverged_)
        : run_fused_step_and_sample_3d(
              grid_, collision_mode_, config_.boundary, has_wall_velocity_,
              config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
              collide_params_, total_steps, sample_window, sample_stride, step_count_, diverged_);
    if (!diverged_ && !grid_.curved_cells.empty()) {
        grid_.curved_f_star_valid = true;
    }
    return stats;
}

double CpuSolver3D::total_mass() const {
    const std::size_t n = grid_.num_cells;
    [[maybe_unused]] const int n_threads =
        choose_omp_threads(n, grid_.ny * grid_.nz, /*is_3d=*/true);
    double mass = 0.0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) if (n_threads > 1) reduction(+ : mass) schedule(static)
#endif
    for (std::size_t idx = 0; idx < n; ++idx) {
        if (grid_.mask[idx] == 0) {
            mass += static_cast<double>(grid_.rho[idx]);
        }
    }
    return mass;
}

std::unique_ptr<ISolver> create_cpu_solver_3d(const SolverConfig& config) {
    return std::make_unique<CpuSolver3D>(config);
}

} // namespace aero_rl::cpu::d3q19
