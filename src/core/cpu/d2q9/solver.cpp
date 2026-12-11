#include "core/cpu/d2q9/solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include "core/cpu/d2q9/boundaries.hpp"
#include "core/cpu/d2q9/forces.hpp"

namespace aero_rl::cpu {

namespace {

// Four opposite non-zero velocity pairs for unified TRT/BGK collision.
constexpr std::array<std::pair<int, int>, 4> kOppositePairs = {
    {{1, 3}, {2, 4}, {5, 7}, {6, 8}},
};

// Precomputed 18 * sqrt(2) constant for LBM Smagorinsky eddy-viscosity quadratic root.
constexpr Scalar kSmagPrefactor = Scalar{25.45584412271571f};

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

    // tau_plus = 3 * nu + 0.5; TRT derives tau_minus via magic parameter Lambda.
    // BGK is the exact special case omega_minus == omega_plus (branchless hot loop).
    tau0_ = Scalar{3} * config_.nu + Scalar{0.5f};
    omega_plus_ = Scalar{1} / tau0_;
    if (config_.collision == CollisionModel::TRT) {
        const Scalar tau_minus = config_.trt_magic / (Scalar{3} * config_.nu) + Scalar{0.5f};
        omega_minus_ = Scalar{1} / tau_minus;
    } else {
        omega_minus_ = omega_plus_;
    }
    smag_coeff_ = kSmagPrefactor * config_.smagorinsky_cs * config_.smagorinsky_cs;

    grid_.allocate(config_.nx, config_.ny);
    reset();
}

void CpuSolver::reset() {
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

    for (std::size_t idx = 0; idx < grid_.num_cells; ++idx) {
        const std::uint8_t new_solid = (mask[idx] != 0) ? std::uint8_t{1} : std::uint8_t{0};
        const std::uint8_t old_solid = grid_.mask[idx];
        grid_.mask[idx] = new_solid;
        if (new_solid != 0 || old_solid != 0) {
            set_cell_equilibrium(grid_, idx, config_.rho0, Scalar{0}, Scalar{0});
        }
    }
}

void CpuSolver::step(std::size_t n_steps) {
    const bool is_channel = (config_.boundary == BoundaryCondition::ChannelFreeSlip ||
                             config_.boundary == BoundaryCondition::ChannelNoSlip);
    const bool use_les = (smag_coeff_ > Scalar{0});
    for (std::size_t s = 0; s < n_steps; ++s) {
        if (diverged_) {
            break;
        }
        if (use_les) {
            collide_step_les();
        } else {
            collide_step();
        }
        stream_grid(grid_, config_.boundary);
        if (is_channel) {
            apply_west_inlet(grid_, config_.u_inlet);
            apply_east_outlet(grid_, config_.rho0);
        }
        grid_.swap_buffers();
        update_macroscopic();
        ++step_count_;
    }
}

void CpuSolver::collide_step() noexcept {
    const Scalar wp = omega_plus_;
    const Scalar wm = omega_minus_;
    const std::size_t n = grid_.num_cells;

    // Unified TRT/BGK collision using symmetric (+) and antisymmetric (-) opposite pairs:
    //   f_i*   = f_i   - wp * (f_i+ - feq_i+) - wm * (f_i- - feq_i-)
    //   f_opp* = f_opp - wp * (f_i+ - feq_i+) + wm * (f_i- - feq_i-)
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t idx = 0; idx < n; ++idx) {
        if (grid_.mask[idx] != 0) {
            continue;
        }
        const Scalar rho = grid_.rho[idx];
        const Scalar ux = grid_.ux[idx];
        const Scalar uy = grid_.uy[idx];
        const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy);

        const Scalar f0 = grid_.f_curr[0][idx];
        const Scalar feq0 = kW[0] * rho * u_sq_term;
        grid_.f_curr[0][idx] = f0 - wp * (f0 - feq0);

        for (const auto& [i, opp] : kOppositePairs) {
            const Scalar fi = grid_.f_curr[i][idx];
            const Scalar fo = grid_.f_curr[opp][idx];
            const Scalar cu =
                static_cast<Scalar>(kCx[i]) * ux + static_cast<Scalar>(kCy[i]) * uy;

            const Scalar w_rho = kW[i] * rho;
            const Scalar feq_plus = w_rho * (u_sq_term + Scalar{4.5f} * cu * cu);
            const Scalar feq_minus = w_rho * (Scalar{3} * cu);

            const Scalar f_plus = Scalar{0.5f} * (fi + fo);
            const Scalar f_minus = Scalar{0.5f} * (fi - fo);
            const Scalar d_plus = wp * (f_plus - feq_plus);
            const Scalar d_minus = wm * (f_minus - feq_minus);

            grid_.f_curr[i][idx] = fi - d_plus - d_minus;
            grid_.f_curr[opp][idx] = fo - d_plus + d_minus;
        }
    }
}

void CpuSolver::collide_step_les() noexcept {
    const Scalar tau0 = tau0_;
    const Scalar tau0_sq = tau0 * tau0;
    const Scalar three_nu = Scalar{3} * config_.nu;
    const Scalar smag_coeff = smag_coeff_;
    const Scalar trt_magic = config_.trt_magic;
    const bool is_trt = (config_.collision == CollisionModel::TRT);
    const std::size_t n = grid_.num_cells;

    // Smagorinsky LES collision in registers (zero extra field memory):
    //   Pi_ab^neq = 2 * sum_pairs c_ia * c_ib * (f_i+ - feq_i+)
    //   Q_neq     = sqrt(Pi_xx^2 + Pi_yy^2 + 2 * Pi_xy^2)
    //   tau_eff   = tau0 + delta_tau,  delta_tau = (18*sqrt(2)*Cs^2*Q_neq/rho) / (2*(tau0 + root))
    // Rationalizing delta_tau avoids float32 cancellation in (tau_eff - 0.5) = 3*nu + delta_tau.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t idx = 0; idx < n; ++idx) {
        if (grid_.mask[idx] != 0) {
            continue;
        }
        const Scalar rho = grid_.rho[idx];
        const Scalar ux = grid_.ux[idx];
        const Scalar uy = grid_.uy[idx];
        const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy);

        std::array<Scalar, 4> fi_buf{};
        std::array<Scalar, 4> fo_buf{};
        std::array<Scalar, 4> fp_neq{};
        std::array<Scalar, 4> fm_neq{};
        for (std::size_t p = 0; p < 4; ++p) {
            const auto [i, opp] = kOppositePairs[p];
            const Scalar fi = grid_.f_curr[i][idx];
            const Scalar fo = grid_.f_curr[opp][idx];
            const Scalar cu =
                static_cast<Scalar>(kCx[i]) * ux + static_cast<Scalar>(kCy[i]) * uy;
            const Scalar w_rho = kW[i] * rho;
            fi_buf[p] = fi;
            fo_buf[p] = fo;
            fp_neq[p] = Scalar{0.5f} * (fi + fo) - w_rho * (u_sq_term + Scalar{4.5f} * cu * cu);
            fm_neq[p] = Scalar{0.5f} * (fi - fo) - w_rho * (Scalar{3} * cu);
        }

        // Pair order: 0=(1,3)[1,0], 1=(2,4)[0,1], 2=(5,7)[1,1], 3=(6,8)[-1,1].
        const Scalar pi_xx = Scalar{2} * (fp_neq[0] + fp_neq[2] + fp_neq[3]);
        const Scalar pi_yy = Scalar{2} * (fp_neq[1] + fp_neq[2] + fp_neq[3]);
        const Scalar pi_xy = Scalar{2} * (fp_neq[2] - fp_neq[3]);
        const Scalar q_neq =
            std::sqrt(pi_xx * pi_xx + pi_yy * pi_yy + Scalar{2} * pi_xy * pi_xy);

        const Scalar inv_rho = (rho > Scalar{0}) ? (Scalar{1} / rho) : Scalar{0};
        const Scalar smag_term = smag_coeff * q_neq * inv_rho;
        const Scalar root = std::sqrt(tau0_sq + smag_term);
        const Scalar delta_tau = smag_term / (Scalar{2} * (tau0 + root));
        const Scalar wp_eff = Scalar{1} / (tau0 + delta_tau);
        const Scalar wm_eff = is_trt
            ? (Scalar{1} / (trt_magic / (three_nu + delta_tau) + Scalar{0.5f}))
            : wp_eff;

        // Rest population shares local wp_eff to preserve exact cell-wise mass conservation.
        const Scalar f0 = grid_.f_curr[0][idx];
        grid_.f_curr[0][idx] = f0 - wp_eff * (f0 - kW[0] * rho * u_sq_term);
        for (std::size_t p = 0; p < 4; ++p) {
            const auto [i, opp] = kOppositePairs[p];
            const Scalar d_plus = wp_eff * fp_neq[p];
            const Scalar d_minus = wm_eff * fm_neq[p];
            grid_.f_curr[i][idx] = fi_buf[p] - d_plus - d_minus;
            grid_.f_curr[opp][idx] = fo_buf[p] - d_plus + d_minus;
        }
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
    return compute_obstacle_forces(grid_, config_.boundary, diverged_);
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

    // Welford one-pass mean & variance avoids heap allocations and cancellation under large mean.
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
