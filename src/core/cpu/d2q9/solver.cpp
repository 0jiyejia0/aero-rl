#include "core/cpu/d2q9/solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "core/cpu/d2q9/boundaries.hpp"
#include "core/cpu/d2q9/collide.hpp"
#include "core/cpu/d2q9/forces.hpp"

namespace aero_rl::cpu {

namespace {

// Precomputed 18 * sqrt(2) constant for LBM Smagorinsky eddy-viscosity quadratic root.
constexpr Scalar kSmagPrefactor = Scalar{25.45584412271571f};
// Maximum allowed moving-wall speed magnitude (subsonic LBM stability limit, Ma < 0.866).
constexpr Scalar kMaxWallSpeedSq = Scalar{0.25f};

void validate_config(const SolverConfig& cfg) {
    if (cfg.nx < 4 || cfg.ny < 4) {
        throw std::invalid_argument("Grid dimensions must satisfy nx >= 4 and ny >= 4.");
    }
    if (cfg.nz != 1) {
        throw std::invalid_argument("2D D2Q9 solver requires nz == 1.");
    }
    if (!std::isfinite(cfg.nu) || cfg.nu <= Scalar{0}) {
        throw std::invalid_argument("Kinematic viscosity nu must be finite and > 0.");
    }
    if (!std::isfinite(cfg.rho0) || cfg.rho0 <= Scalar{0}) {
        throw std::invalid_argument("Reference density rho0 must be finite and > 0.");
    }
    if (!std::isfinite(cfg.u_inlet) || std::abs(cfg.u_inlet) >= Scalar{1}) {
        throw std::invalid_argument("Inlet velocity u_inlet must be finite with |u_inlet| < 1.");
    }
    if (cfg.collision == CollisionModel::TRT &&
        (!std::isfinite(cfg.trt_magic) || cfg.trt_magic <= Scalar{0})) {
        throw std::invalid_argument("TRT magic parameter trt_magic must be finite and > 0.");
    }
    if (!std::isfinite(cfg.smagorinsky_cs) || cfg.smagorinsky_cs < Scalar{0}) {
        throw std::invalid_argument(
            "Smagorinsky constant smagorinsky_cs must be finite and >= 0.");
    }
    if (cfg.sponge_width >= cfg.nx) {
        throw std::invalid_argument("Sponge zone width sponge_width must be < nx.");
    }
    if (!std::isfinite(cfg.sponge_strength) || cfg.sponge_strength < Scalar{0}) {
        throw std::invalid_argument("Sponge strength sponge_strength must be finite and >= 0.");
    }
}

void validate_sampling_args(
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride) {
    if (total_steps == 0) {
        throw std::invalid_argument("total_steps must be >= 1.");
    }
    if (sample_window == 0 || sample_window > total_steps) {
        throw std::invalid_argument("sample_window must be in [1, total_steps].");
    }
    if (sample_stride == 0 || sample_stride > sample_window) {
        throw std::invalid_argument("sample_stride must be in [1, sample_window].");
    }
}

} // namespace

CpuSolver::CpuSolver(const SolverConfig& config) : config_(config) {
    validate_config(config_);

    tau0_ = Scalar{3} * config_.nu + Scalar{0.5f};
    omega_plus_ = Scalar{1} / tau0_;
    if (config_.collision == CollisionModel::TRT) {
        const Scalar tau_minus = config_.trt_magic / (Scalar{3} * config_.nu) + Scalar{0.5f};
        omega_minus_ = Scalar{1} / tau_minus;
    } else {
        omega_minus_ = omega_plus_;
    }
    smag_coeff_ = kSmagPrefactor * config_.smagorinsky_cs * config_.smagorinsky_cs;
    if (config_.sponge_width > 0 && config_.sponge_strength > Scalar{0}) {
        sponge_x0_ = config_.nx - config_.sponge_width;
        sponge_inv_w_ = Scalar{1} / static_cast<Scalar>(config_.sponge_width);
        sponge_strength_ = config_.sponge_strength;
    }

    grid_.allocate(config_.nx, config_.ny);
    reset();
}

void CpuSolver::reset() {
    clear_wall_velocities();
    for (std::size_t idx = 0; idx < grid_.num_cells; ++idx) {
        const Scalar ux_init = (grid_.mask[idx] != 0) ? Scalar{0} : config_.u_inlet;
        set_cell_equilibrium(grid_, idx, config_.rho0, ux_init, Scalar{0});
    }
    step_count_ = 0;
    diverged_ = false;
}

void CpuSolver::set_obstacle_mask(const std::uint8_t* mask, std::size_t size) {
    if (mask == nullptr) {
        throw std::invalid_argument("Obstacle mask pointer must not be null.");
    }
    if (size != grid_.num_cells) {
        throw std::invalid_argument("Obstacle mask size must equal nx * ny.");
    }
    clear_wall_velocities();

    for (std::size_t idx = 0; idx < grid_.num_cells; ++idx) {
        const std::uint8_t new_solid = (mask[idx] != 0) ? std::uint8_t{1} : std::uint8_t{0};
        const std::uint8_t old_solid = grid_.mask[idx];
        grid_.mask[idx] = new_solid;
        if (new_solid != 0 || old_solid != 0) {
            set_cell_equilibrium(grid_, idx, config_.rho0, Scalar{0}, Scalar{0});
        }
    }
}

void CpuSolver::clear_wall_velocities() {
    if (!has_wall_velocity_) {
        return;
    }
    for (const std::size_t idx : active_wall_indices_) {
        grid_.wall_ux[idx] = Scalar{0};
        grid_.wall_uy[idx] = Scalar{0};
    }
    active_wall_indices_.clear();
    has_wall_velocity_ = false;
}

void CpuSolver::set_wall_velocity_cells(
    const std::size_t* indices,
    const Scalar* ux,
    const Scalar* uy,
    const Scalar* uz,
    std::size_t count) {
    if (count == 0) {
        clear_wall_velocities();
        return;
    }
    if (indices == nullptr || ux == nullptr || uy == nullptr) {
        throw std::invalid_argument("Wall velocity indices, ux, and uy pointers must not be null.");
    }

    bool any_nonzero = false;
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t idx = indices[k];
        if (idx >= grid_.num_cells) {
            throw std::invalid_argument("Wall velocity cell index is out of bounds.");
        }
        if (grid_.mask[idx] == 0) {
            throw std::invalid_argument(
                "Wall velocity cell index must refer to a solid obstacle cell (mask != 0).");
        }
        const Scalar vx = ux[k];
        const Scalar vy = uy[k];
        if (!std::isfinite(vx) || !std::isfinite(vy)) {
            throw std::invalid_argument("Wall velocity components must be finite.");
        }
        if (uz != nullptr && (!std::isfinite(uz[k]) || uz[k] != Scalar{0})) {
            throw std::invalid_argument("2D solver requires uz to be null or all zeros.");
        }
        if (vx * vx + vy * vy >= kMaxWallSpeedSq) {
            throw std::invalid_argument("Wall velocity magnitude must satisfy |u_w| < 0.5.");
        }
        if (vx != Scalar{0} || vy != Scalar{0}) {
            any_nonzero = true;
        }
    }
    if (count > 1) {
        std::vector<std::size_t> sorted(indices, indices + count);
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            throw std::invalid_argument("Duplicate cell indices in set_wall_velocity_cells.");
        }
    }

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
    }
    has_wall_velocity_ = true;
}

void CpuSolver::save_snapshot() {
    if (diverged_) {
        throw std::runtime_error("Cannot save snapshot from a diverged solver state.");
    }
    for (int i = 0; i < kQ; ++i) {
        snapshot_.f_curr[i] = grid_.f_curr[i];
    }
    snapshot_.rho = grid_.rho;
    snapshot_.ux = grid_.ux;
    snapshot_.uy = grid_.uy;
    snapshot_.mask = grid_.mask;
    snapshot_.step_count = step_count_;

    snapshot_.wall_indices = active_wall_indices_;
    snapshot_.wall_ux.resize(active_wall_indices_.size());
    snapshot_.wall_uy.resize(active_wall_indices_.size());
    for (std::size_t k = 0; k < active_wall_indices_.size(); ++k) {
        const std::size_t idx = active_wall_indices_[k];
        snapshot_.wall_ux[k] = grid_.wall_ux[idx];
        snapshot_.wall_uy[k] = grid_.wall_uy[idx];
    }
    snapshot_.valid = true;
}

void CpuSolver::restore_snapshot() {
    if (!snapshot_.valid) {
        throw std::runtime_error("No snapshot has been saved yet.");
    }
    for (int i = 0; i < kQ; ++i) {
        grid_.f_curr[i] = snapshot_.f_curr[i];
    }
    grid_.rho = snapshot_.rho;
    grid_.ux = snapshot_.ux;
    grid_.uy = snapshot_.uy;
    grid_.mask = snapshot_.mask;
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
        }
        has_wall_velocity_ = true;
    }
}

void CpuSolver::step(std::size_t n_steps) {
    const bool is_channel = (config_.boundary == BoundaryCondition::ChannelFreeSlip ||
                             config_.boundary == BoundaryCondition::ChannelNoSlip);
    const bool use_les = (smag_coeff_ > Scalar{0});
    const bool use_sponge = (sponge_strength_ > Scalar{0});
    const bool is_trt = (config_.collision == CollisionModel::TRT);
    const Scalar three_nu = Scalar{3} * config_.nu;

    for (std::size_t s = 0; s < n_steps; ++s) {
        if (diverged_) {
            break;
        }
        if (use_les) {
            collide_les(
                grid_, tau0_, three_nu, smag_coeff_, config_.trt_magic, is_trt,
                sponge_x0_, sponge_inv_w_, sponge_strength_);
        } else if (use_sponge) {
            collide_sponge(
                grid_, tau0_, three_nu, omega_plus_, omega_minus_, config_.trt_magic, is_trt,
                sponge_x0_, sponge_inv_w_, sponge_strength_);
        } else {
            collide_laminar(grid_, omega_plus_, omega_minus_);
        }
        stream_grid(grid_, config_.boundary, config_.rho0, has_wall_velocity_);
        if (is_channel) {
            apply_west_inlet(grid_, config_.u_inlet);
            apply_east_outlet(grid_, config_.rho0);
        }
        grid_.swap_buffers();
        update_macroscopic();
        ++step_count_;
    }
}

void CpuSolver::update_macroscopic() noexcept {
    const std::size_t n = grid_.num_cells;
    int step_diverged = 0;

#ifdef _OPENMP
#pragma omp parallel for reduction(| : step_diverged) schedule(static)
#endif
    for (std::size_t idx = 0; idx < n; ++idx) {
        if (grid_.mask[idx] != 0) {
            grid_.rho[idx] = config_.rho0;
            grid_.ux[idx] = Scalar{0};
            grid_.uy[idx] = Scalar{0};
            continue;
        }
        const Scalar f0 = grid_.f_curr[0][idx];
        const Scalar f1 = grid_.f_curr[1][idx];
        const Scalar f2 = grid_.f_curr[2][idx];
        const Scalar f3 = grid_.f_curr[3][idx];
        const Scalar f4 = grid_.f_curr[4][idx];
        const Scalar f5 = grid_.f_curr[5][idx];
        const Scalar f6 = grid_.f_curr[6][idx];
        const Scalar f7 = grid_.f_curr[7][idx];
        const Scalar f8 = grid_.f_curr[8][idx];

        const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
        if (!std::isfinite(rho) || rho <= Scalar{0}) {
            grid_.rho[idx] = rho;
            grid_.ux[idx] = Scalar{0};
            grid_.uy[idx] = Scalar{0};
            step_diverged = 1;
            continue;
        }
        const Scalar inv_rho = Scalar{1} / rho;
        const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
        const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;

        grid_.rho[idx] = rho;
        grid_.ux[idx] = ux;
        grid_.uy[idx] = uy;
        if (!std::isfinite(ux) || !std::isfinite(uy)) {
            step_diverged = 1;
        }
    }

    if (step_diverged != 0) {
        diverged_ = true;
    }
}

FieldView CpuSolver::density() const noexcept {
    return FieldView{grid_.rho.data(), grid_.nx, grid_.ny, 1, DeviceType::CPU};
}

FieldView CpuSolver::velocity_x() const noexcept {
    return FieldView{grid_.ux.data(), grid_.nx, grid_.ny, 1, DeviceType::CPU};
}

FieldView CpuSolver::velocity_y() const noexcept {
    return FieldView{grid_.uy.data(), grid_.nx, grid_.ny, 1, DeviceType::CPU};
}

ForceResult CpuSolver::compute_forces() {
    if (diverged_ || step_count_ == 0) {
        return ForceResult{0.0, 0.0};
    }
    return compute_obstacle_forces(
        grid_, config_.boundary, config_.rho0, has_wall_velocity_, diverged_);
}

ForceStats CpuSolver::step_and_sample_forces(
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride) {
    validate_sampling_args(total_steps, sample_window, sample_stride);
    if (diverged_) {
        return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
    }

    const std::size_t n_samples = sample_window / sample_stride;
    const std::size_t settling = total_steps - n_samples * sample_stride;
    if (settling > 0) {
        step(settling);
        if (diverged_) {
            return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
        }
    }

    double fx_mean = 0.0;
    double fy_mean = 0.0;
    double fx_m2 = 0.0;
    double fy_m2 = 0.0;
    for (std::size_t k = 1; k <= n_samples; ++k) {
        step(sample_stride);
        if (diverged_) {
            return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
        }
        const ForceResult f = compute_forces();
        if (diverged_ || !std::isfinite(f.fx) || !std::isfinite(f.fy)) {
            diverged_ = true;
            return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
        }
        const double inv_k = 1.0 / static_cast<double>(k);
        const double dx = f.fx - fx_mean;
        fx_mean += dx * inv_k;
        fx_m2 += dx * (f.fx - fx_mean);
        const double dy = f.fy - fy_mean;
        fy_mean += dy * inv_k;
        fy_m2 += dy * (f.fy - fy_mean);
    }

    const double inv_n = 1.0 / static_cast<double>(n_samples);
    return ForceStats{
        fx_mean,
        fy_mean,
        0.0,
        std::sqrt(std::max(0.0, fx_m2 * inv_n)),
        std::sqrt(std::max(0.0, fy_m2 * inv_n)),
        0.0,
        n_samples,
        false,
    };
}

double CpuSolver::total_mass() const {
    const std::size_t n = grid_.num_cells;
    double mass = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : mass) schedule(static)
#endif
    for (std::size_t idx = 0; idx < n; ++idx) {
        if (grid_.mask[idx] == 0) {
            mass += static_cast<double>(grid_.rho[idx]);
        }
    }
    return mass;
}

std::unique_ptr<ISolver> create_cpu_solver(const SolverConfig& config) {
    return std::make_unique<CpuSolver>(config);
}

} // namespace aero_rl::cpu
