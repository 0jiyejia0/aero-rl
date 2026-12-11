#include "core/cpu/d3q19/solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "core/cpu/d3q19/boundaries.hpp"
#include "core/cpu/d3q19/forces.hpp"

namespace aero_rl::cpu::d3q19 {

namespace {

// Precomputed 18 * sqrt(2) constant for LBM Smagorinsky eddy-viscosity quadratic root.
constexpr Scalar kSmagPrefactor = Scalar{25.45584412271571f};

void validate_config_3d(const SolverConfig& cfg) {
    if (cfg.nx < 4 || cfg.ny < 4 || cfg.nz < 4) {
        throw std::invalid_argument(
            "3D grid dimensions must satisfy nx >= 4, ny >= 4, and nz >= 4.");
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

// Compute macroscopic (rho, ux, uy, uz) for one fluid cell using opposite-pair differences
// (fi - fo) and weight-tier grouped sums (face + edge before rest) to avoid float32 rounding bias.
void update_cell_macro(CpuGrid3D& grid, std::size_t idx, int& step_diverged) noexcept {
    Scalar rho_face = Scalar{0};
    Scalar rho_edge = Scalar{0};
    Scalar jx = Scalar{0};
    Scalar jy = Scalar{0};
    Scalar jz = Scalar{0};

    for (int i = 1; i < kQ; i += 2) {
        const Scalar fi = grid.f_curr[i][idx];
        const Scalar fo = grid.f_curr[i + 1][idx];
        if (i < 7) {
            rho_face += fi + fo;
        } else {
            rho_edge += fi + fo;
        }
        const Scalar diff = fi - fo;
        jx += static_cast<Scalar>(kCx[i]) * diff;
        jy += static_cast<Scalar>(kCy[i]) * diff;
        jz += static_cast<Scalar>(kCz[i]) * diff;
    }

    const Scalar rho = grid.f_curr[0][idx] + (rho_face + rho_edge);

    if (!std::isfinite(rho) || rho <= Scalar{0}) {
        grid.rho[idx] = rho;
        grid.ux[idx] = Scalar{0};
        grid.uy[idx] = Scalar{0};
        grid.uz[idx] = Scalar{0};
        step_diverged = 1;
        return;
    }
    const Scalar inv_rho = Scalar{1} / rho;
    const Scalar ux = jx * inv_rho;
    const Scalar uy = jy * inv_rho;
    const Scalar uz = jz * inv_rho;
    grid.rho[idx] = rho;
    grid.ux[idx] = ux;
    grid.uy[idx] = uy;
    grid.uz[idx] = uz;
    if (!std::isfinite(ux) || !std::isfinite(uy) || !std::isfinite(uz)) {
        step_diverged = 1;
    }
}

} // namespace

CpuSolver3D::CpuSolver3D(const SolverConfig& config) : config_(config) {
    validate_config_3d(config_);

    tau0_ = Scalar{3} * config_.nu + Scalar{0.5f};
    omega_plus_ = Scalar{1} / tau0_;
    if (config_.collision == CollisionModel::TRT) {
        const Scalar tau_minus = config_.trt_magic / (Scalar{3} * config_.nu) + Scalar{0.5f};
        omega_minus_ = Scalar{1} / tau_minus;
    } else {
        omega_minus_ = omega_plus_;
    }
    smag_coeff_ = kSmagPrefactor * config_.smagorinsky_cs * config_.smagorinsky_cs;

    grid_.allocate(config_.nx, config_.ny, config_.nz);
    reset();
}

void CpuSolver3D::reset() {
    for (std::size_t idx = 0; idx < grid_.num_cells; ++idx) {
        const Scalar ux_init = (grid_.mask[idx] != 0) ? Scalar{0} : config_.u_inlet;
        set_cell_equilibrium(grid_, idx, config_.rho0, ux_init, Scalar{0}, Scalar{0});
    }
    step_count_ = 0;
    diverged_ = false;
}

void CpuSolver3D::set_obstacle_mask(const std::uint8_t* mask, std::size_t size) {
    if (mask == nullptr) {
        throw std::invalid_argument("Obstacle mask pointer must not be null.");
    }
    if (size != grid_.num_cells) {
        throw std::invalid_argument("Obstacle mask size must equal nx * ny * nz.");
    }

    for (std::size_t idx = 0; idx < grid_.num_cells; ++idx) {
        const std::uint8_t new_solid = (mask[idx] != 0) ? std::uint8_t{1} : std::uint8_t{0};
        const std::uint8_t old_solid = grid_.mask[idx];
        grid_.mask[idx] = new_solid;
        if (new_solid != 0 || old_solid != 0) {
            set_cell_equilibrium(grid_, idx, config_.rho0, Scalar{0}, Scalar{0}, Scalar{0});
        }
    }
}

void CpuSolver3D::step(std::size_t n_steps) {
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

void CpuSolver3D::collide_step() noexcept {
    const Scalar wp = omega_plus_;
    const Scalar wm = omega_minus_;
    const std::size_t n = grid_.num_cells;

    // Unified TRT/BGK collision over the 9 opposite pairs (i, i + 1):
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
        const Scalar uz = grid_.uz[idx];
        const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy + uz * uz);

        const Scalar f0 = grid_.f_curr[0][idx];
        grid_.f_curr[0][idx] = f0 - wp * (f0 - kW[0] * rho * u_sq_term);

        for (int i = 1; i < kQ; i += 2) {
            const int opp = i + 1;
            const Scalar fi = grid_.f_curr[i][idx];
            const Scalar fo = grid_.f_curr[opp][idx];
            const Scalar cu = static_cast<Scalar>(kCx[i]) * ux +
                              static_cast<Scalar>(kCy[i]) * uy +
                              static_cast<Scalar>(kCz[i]) * uz;

            const Scalar w_rho = kW[i] * rho;
            const Scalar d_plus =
                wp * (Scalar{0.5f} * (fi + fo) - w_rho * (u_sq_term + Scalar{4.5f} * cu * cu));
            const Scalar d_minus =
                wm * (Scalar{0.5f} * (fi - fo) - w_rho * (Scalar{3} * cu));

            grid_.f_curr[i][idx] = fi - d_plus - d_minus;
            grid_.f_curr[opp][idx] = fo - d_plus + d_minus;
        }
    }
}

void CpuSolver3D::collide_step_les() noexcept {
    const Scalar tau0 = tau0_;
    const Scalar tau0_sq = tau0 * tau0;
    const Scalar three_nu = Scalar{3} * config_.nu;
    const Scalar smag_coeff = smag_coeff_;
    const Scalar trt_magic = config_.trt_magic;
    const bool is_trt = (config_.collision == CollisionModel::TRT);
    const std::size_t n = grid_.num_cells;

    // Two-pass per-cell register Smagorinsky LES (avoids 19-element local array spills):
    // Pass 1 accumulates symmetric non-equilibrium stress Pi_ab^neq across the 9 pairs;
    // Pass 2 relaxes f0 and all 9 pairs with local (wp_eff, wm_eff) from L1-hot populations.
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
        const Scalar uz = grid_.uz[idx];
        const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy + uz * uz);

        Scalar pi_xx = Scalar{0};
        Scalar pi_yy = Scalar{0};
        Scalar pi_zz = Scalar{0};
        Scalar pi_xy = Scalar{0};
        Scalar pi_xz = Scalar{0};
        Scalar pi_yz = Scalar{0};
        for (int i = 1; i < kQ; i += 2) {
            const Scalar fi = grid_.f_curr[i][idx];
            const Scalar fo = grid_.f_curr[i + 1][idx];
            const Scalar cx = static_cast<Scalar>(kCx[i]);
            const Scalar cy = static_cast<Scalar>(kCy[i]);
            const Scalar cz = static_cast<Scalar>(kCz[i]);
            const Scalar cu = cx * ux + cy * uy + cz * uz;
            const Scalar two_fp_neq =
                (fi + fo) - Scalar{2} * kW[i] * rho * (u_sq_term + Scalar{4.5f} * cu * cu);
            pi_xx += (cx * cx) * two_fp_neq;
            pi_yy += (cy * cy) * two_fp_neq;
            pi_zz += (cz * cz) * two_fp_neq;
            pi_xy += (cx * cy) * two_fp_neq;
            pi_xz += (cx * cz) * two_fp_neq;
            pi_yz += (cy * cz) * two_fp_neq;
        }

        const Scalar q_neq = std::sqrt(
            pi_xx * pi_xx + pi_yy * pi_yy + pi_zz * pi_zz +
            Scalar{2} * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz));
        const Scalar inv_rho = (rho > Scalar{0}) ? (Scalar{1} / rho) : Scalar{0};
        const Scalar smag_term = smag_coeff * q_neq * inv_rho;
        const Scalar root = std::sqrt(tau0_sq + smag_term);
        const Scalar delta_tau = smag_term / (Scalar{2} * (tau0 + root));
        const Scalar wp_eff = Scalar{1} / (tau0 + delta_tau);
        const Scalar wm_eff = is_trt
            ? (Scalar{1} / (trt_magic / (three_nu + delta_tau) + Scalar{0.5f}))
            : wp_eff;

        const Scalar f0 = grid_.f_curr[0][idx];
        grid_.f_curr[0][idx] = f0 - wp_eff * (f0 - kW[0] * rho * u_sq_term);
        for (int i = 1; i < kQ; i += 2) {
            const int opp = i + 1;
            const Scalar fi = grid_.f_curr[i][idx];
            const Scalar fo = grid_.f_curr[opp][idx];
            const Scalar cu = static_cast<Scalar>(kCx[i]) * ux +
                              static_cast<Scalar>(kCy[i]) * uy +
                              static_cast<Scalar>(kCz[i]) * uz;
            const Scalar w_rho = kW[i] * rho;
            const Scalar d_plus =
                wp_eff * (Scalar{0.5f} * (fi + fo) - w_rho * (u_sq_term + Scalar{4.5f} * cu * cu));
            const Scalar d_minus =
                wm_eff * (Scalar{0.5f} * (fi - fo) - w_rho * (Scalar{3} * cu));
            grid_.f_curr[i][idx] = fi - d_plus - d_minus;
            grid_.f_curr[opp][idx] = fo - d_plus + d_minus;
        }
    }
}

void CpuSolver3D::update_macroscopic() noexcept {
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
            grid_.uz[idx] = Scalar{0};
            continue;
        }
        update_cell_macro(grid_, idx, step_diverged);
    }

    if (step_diverged != 0) {
        diverged_ = true;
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
    return compute_obstacle_forces(grid_, config_.boundary, diverged_);
}

ForceStats CpuSolver3D::step_and_sample_forces(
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
    double fz_mean = 0.0;
    double fx_m2 = 0.0;
    double fy_m2 = 0.0;
    double fz_m2 = 0.0;
    for (std::size_t k = 1; k <= n_samples; ++k) {
        step(sample_stride);
        if (diverged_) {
            return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
        }
        const ForceResult f = compute_forces();
        if (diverged_ || !std::isfinite(f.fx) || !std::isfinite(f.fy) || !std::isfinite(f.fz)) {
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
        const double dz = f.fz - fz_mean;
        fz_mean += dz * inv_k;
        fz_m2 += dz * (f.fz - fz_mean);
    }

    const double inv_n = 1.0 / static_cast<double>(n_samples);
    return ForceStats{
        fx_mean,
        fy_mean,
        fz_mean,
        std::sqrt(std::max(0.0, fx_m2 * inv_n)),
        std::sqrt(std::max(0.0, fy_m2 * inv_n)),
        std::sqrt(std::max(0.0, fz_m2 * inv_n)),
        n_samples,
        false,
    };
}

double CpuSolver3D::total_mass() const {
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

std::unique_ptr<ISolver> create_cpu_solver_3d(const SolverConfig& config) {
    return std::make_unique<CpuSolver3D>(config);
}

} // namespace aero_rl::cpu::d3q19
