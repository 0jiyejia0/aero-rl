#include "core/cpu/d2q9/step_grad.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cpu/d2q9/boundaries.hpp"
#include "core/cpu/d2q9/collide.hpp"
#include "core/cpu/d2q9/curved.hpp"
#include "core/cpu/d2q9/forces.hpp"
#include "core/cpu/d2q9/outlet.hpp"
#include "core/cpu/omp_utils.hpp"

namespace aero_rl::cpu {

namespace {

enum class NbKind : std::uint8_t { Fluid, Wall, FreeSlip, Open };

// 2nd-order half-step Lagrange derivative next to known-velocity walls (located at +-0.5):
//   Wall(-0.5) & Fluid(+1):  (1/3)*u_{+1} + u_0 - (4/3)*u_{w-}
//   Fluid(-1)  & Wall(+0.5): (4/3)*u_{w+} - u_0 - (1/3)*u_{-1}
// Exact for both linear Couette and parabolic Poiseuille profiles; reduces to mirror-ghost
// 0.5*(u_{+1} - u_0) for tangential free-slip and u_{w+} - u_{w-} in a 1-cell gap.
[[nodiscard]] inline Scalar deriv_1d_wall(
    Scalar u_c, NbKind km, Scalar um, NbKind kp, Scalar up, bool is_normal) noexcept {
    if (is_normal) {
        if (km == NbKind::FreeSlip) { km = NbKind::Wall; um = Scalar{0}; }
        if (kp == NbKind::FreeSlip) { kp = NbKind::Wall; up = Scalar{0}; }
    }
    if (km == NbKind::Fluid && kp == NbKind::Fluid) {
        return Scalar{0.5f} * (up - um);
    }
    if (km == NbKind::Wall && kp == NbKind::Fluid) {
        return (Scalar{1} / Scalar{3}) * up + u_c - (Scalar{4} / Scalar{3}) * um;
    }
    if (km == NbKind::Fluid && kp == NbKind::Wall) {
        return (Scalar{4} / Scalar{3}) * up - u_c - (Scalar{1} / Scalar{3}) * um;
    }
    if (km == NbKind::Wall && kp == NbKind::Wall) {
        return up - um;
    }
    if (km == NbKind::FreeSlip && kp == NbKind::Fluid) {
        return Scalar{0.5f} * (up - u_c);
    }
    if (km == NbKind::Fluid && kp == NbKind::FreeSlip) {
        return Scalar{0.5f} * (u_c - um);
    }
    if (km == NbKind::FreeSlip && kp == NbKind::Wall) {
        return (Scalar{4} / Scalar{3}) * (up - u_c);
    }
    if (km == NbKind::Wall && kp == NbKind::FreeSlip) {
        return (Scalar{4} / Scalar{3}) * (u_c - um);
    }
    if (km == NbKind::Open && kp == NbKind::Fluid) {
        return up - u_c;
    }
    if (km == NbKind::Fluid && kp == NbKind::Open) {
        return u_c - um;
    }
    if (km == NbKind::Wall && kp == NbKind::Open) {
        return Scalar{2} * (u_c - um);
    }
    if (km == NbKind::Open && kp == NbKind::Wall) {
        return Scalar{2} * (up - u_c);
    }
    return Scalar{0};
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void compute_vel_grad_2d(
    const Scalar* __restrict__ ux,
    const Scalar* __restrict__ uy,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    Scalar u_inlet,
    std::ptrdiff_t nx,
    std::ptrdiff_t ny,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::size_t idx,
    Scalar& a11, Scalar& a12,
    Scalar& a21, Scalar& a22) noexcept {
    constexpr bool kPeriodic = (kBC == BoundaryCondition::Periodic);
    const Scalar ux_c = ux[idx];
    const Scalar uy_c = uy[idx];
    const std::size_t row = static_cast<std::size_t>(y * nx);

    auto read_nb = [&](std::size_t nb, NbKind& kind, Scalar& vx, Scalar& vy) noexcept {
        if (mask[nb] == 0) {
            kind = NbKind::Fluid;
            vx = ux[nb];
            vy = uy[nb];
        } else {
            kind = NbKind::Wall;
            vx = kMovingWall ? wall_ux[nb] : Scalar{0};
            vy = kMovingWall ? wall_uy[nb] : Scalar{0};
        }
    };

    // Axis x
    {
        NbKind km = NbKind::Open;
        NbKind kp = NbKind::Open;
        Scalar umx = Scalar{0}, umy = Scalar{0};
        Scalar upx = Scalar{0}, upy = Scalar{0};
        if (x > 0 || kPeriodic) {
            const std::ptrdiff_t xm = (x > 0) ? (x - 1) : (nx - 1);
            read_nb(row + static_cast<std::size_t>(xm), km, umx, umy);
        } else if constexpr (kBC == BoundaryCondition::ClosedBox) {
            km = NbKind::Wall;
        }
        if (x + 1 < nx || kPeriodic) {
            const std::ptrdiff_t xp = (x + 1 < nx) ? (x + 1) : 0;
            read_nb(row + static_cast<std::size_t>(xp), kp, upx, upy);
        } else if constexpr (kBC == BoundaryCondition::ClosedBox) {
            kp = NbKind::Wall;
        }
        a11 = deriv_1d_wall(ux_c, km, umx, kp, upx, /*is_normal=*/true);
        a12 = deriv_1d_wall(uy_c, km, umy, kp, upy, /*is_normal=*/false);
    }

    // Axis y
    {
        NbKind km = NbKind::Wall;
        NbKind kp = NbKind::Wall;
        Scalar umx = Scalar{0}, umy = Scalar{0};
        Scalar upx = Scalar{0}, upy = Scalar{0};
        if (y > 0 || kPeriodic) {
            const std::ptrdiff_t ym = (y > 0) ? (y - 1) : (ny - 1);
            read_nb(static_cast<std::size_t>(ym * nx + x), km, umx, umy);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip) {
            km = NbKind::FreeSlip;
        } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround) {
            km = NbKind::Wall;
            umx = u_inlet;
        }
        if (y + 1 < ny || kPeriodic) {
            const std::ptrdiff_t yp = (y + 1 < ny) ? (y + 1) : 0;
            read_nb(static_cast<std::size_t>(yp * nx + x), kp, upx, upy);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip ||
                             kBC == BoundaryCondition::ChannelMovingGround) {
            kp = NbKind::FreeSlip;
        }
        a21 = deriv_1d_wall(ux_c, km, umx, kp, upx, /*is_normal=*/false);
        a22 = deriv_1d_wall(uy_c, km, umy, kp, upy, /*is_normal=*/true);
    }
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void grad_collide_cell_2d(
    PopArrays2D& f_curr,
    const CpuGridSlice& grid,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::size_t idx,
    Scalar u_inlet,
    const GradCollideParams2D& p) noexcept {
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const Scalar* wux = kMovingWall ? grid.wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy : nullptr;

    Scalar a11, a12, a21, a22;
    compute_vel_grad_2d<kBC, kMovingWall>(
        grid.ux, grid.uy, grid.mask, wux, wuy, u_inlet, nx_s, ny_s, x, y, idx, a11, a12, a21, a22);

    // Vreman (2004) eddy viscosity: B_beta = beta_11*beta_22 - beta_12^2 == (a11*a22 - a12*a21)^2.
    // Vanishes identically in laminar Poiseuille, Couette, and pure parallel shear flows.
    Scalar delta_tau = Scalar{0};
    if (p.use_vreman) {
        const Scalar alpha_sq = a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22;
        const Scalar det = a11 * a22 - a12 * a21;
        const Scalar b_beta = det * det;
        if (alpha_sq > Scalar{1e-20f} && b_beta > Scalar{0}) {
            const Scalar nu_t = p.vreman_cv * std::sqrt(b_beta / alpha_sq);
            delta_tau = Scalar{3} * nu_t;
        }
    }

    const Scalar rho = grid.rho[idx];
    const Scalar ux = grid.ux[idx];
    const Scalar uy = grid.uy[idx];
    const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy);
    const auto xu = static_cast<std::size_t>(x);

    Scalar f0 = f_curr[0][idx];
    Scalar f1 = f_curr[1][idx];
    Scalar f2 = f_curr[2][idx];
    Scalar f3 = f_curr[3][idx];
    Scalar f4 = f_curr[4][idx];
    Scalar f5 = f_curr[5][idx];
    Scalar f6 = f_curr[6][idx];
    Scalar f7 = f_curr[7][idx];
    Scalar f8 = f_curr[8][idx];

    if (p.collision == CollisionModel::RR || p.collision == CollisionModel::HRR) {
        const Scalar w1_rho = kW[1] * rho;
        const Scalar w5_rho = kW[5] * rho;
        const Scalar cu5 = ux + uy;
        const Scalar cu6 = -ux + uy;

        const Scalar fp0 =
            Scalar{0.5f} * (f1 + f3) - w1_rho * (u_sq_term + Scalar{4.5f} * ux * ux);
        const Scalar fp1 =
            Scalar{0.5f} * (f2 + f4) - w1_rho * (u_sq_term + Scalar{4.5f} * uy * uy);
        const Scalar fp2 =
            Scalar{0.5f} * (f5 + f7) - w5_rho * (u_sq_term + Scalar{4.5f} * cu5 * cu5);
        const Scalar fp3 =
            Scalar{0.5f} * (f6 + f8) - w5_rho * (u_sq_term + Scalar{4.5f} * cu6 * cu6);

        Scalar pi_xx = Scalar{2} * (fp0 + fp2 + fp3);
        Scalar pi_yy = Scalar{2} * (fp1 + fp2 + fp3);
        Scalar pi_xy = Scalar{2} * (fp2 - fp3);

        if (!p.use_vreman && p.smag_coeff > Scalar{0}) {
            const Scalar q_neq =
                std::sqrt(pi_xx * pi_xx + pi_yy * pi_yy + Scalar{2} * pi_xy * pi_xy);
            const Scalar inv_rho = (rho > Scalar{0}) ? (Scalar{1} / rho) : Scalar{0};
            const Scalar smag_term = p.smag_coeff * q_neq * inv_rho;
            const Scalar root = std::sqrt(p.tau0 * p.tau0 + smag_term);
            delta_tau = smag_term / (Scalar{2} * (p.tau0 + root));
        }
        if (p.sponge_strength > Scalar{0} && xu >= p.sponge_x0) {
            const Scalar s = static_cast<Scalar>(xu - p.sponge_x0) * p.sponge_inv_w;
            delta_tau += p.sponge_strength * s * s;
        }
        const Scalar tau_eff = p.tau0 + delta_tau;
        const Scalar omega_eff = (delta_tau > Scalar{0}) ? (Scalar{1} / tau_eff) : p.wp;
        const Scalar one_m_w = Scalar{1} - omega_eff;

        if (p.collision == CollisionModel::HRR) {
            // Hybrid Recursive Regularized (Jacob et al. 2018):
            // Pi_FD = -(2/3) * rho * tau_eff * S_FD, Pi_HRR = sigma * Pi_LBM + (1 - sigma) * Pi_FD.
            const Scalar fd_scale = -(Scalar{2} / Scalar{3}) * rho * tau_eff;
            const Scalar s_xy = Scalar{0.5f} * (a12 + a21);
            const Scalar sig = p.hrr_sigma;
            const Scalar one_m_sig = Scalar{1} - sig;
            pi_xx = sig * pi_xx + one_m_sig * (fd_scale * a11);
            pi_yy = sig * pi_yy + one_m_sig * (fd_scale * a22);
            pi_xy = sig * pi_xy + one_m_sig * (fd_scale * s_xy);
        }

        const Scalar a_xx = rho * ux * ux + one_m_w * pi_xx;
        const Scalar a_yy = rho * uy * uy + one_m_w * pi_yy;
        const Scalar a_xy = rho * ux * uy + one_m_w * pi_xy;
        const Scalar b_xxy =
            rho * ux * ux * uy + one_m_w * (Scalar{2} * ux * pi_xy + uy * pi_xx);
        const Scalar b_xyy =
            rho * ux * uy * uy + one_m_w * (Scalar{2} * uy * pi_xy + ux * pi_yy);

        const Scalar a_sum = a_xx + a_yy;
        const Scalar base = rho - Scalar{1.5f} * a_sum;
        f0 = kW[0] * base;

        const Scalar e1 = kW[1] * (base + Scalar{4.5f} * a_xx);
        const Scalar o1 = (Scalar{3} * kW[1]) * rho * ux - Scalar{0.5f} * b_xyy;
        f1 = e1 + o1;
        f3 = e1 - o1;

        const Scalar e2 = kW[2] * (base + Scalar{4.5f} * a_yy);
        const Scalar o2 = (Scalar{3} * kW[2]) * rho * uy - Scalar{0.5f} * b_xxy;
        f2 = e2 + o2;
        f4 = e2 - o2;

        const Scalar e5 = kW[5] * (base + Scalar{4.5f} * a_sum + Scalar{9} * a_xy);
        const Scalar o5 = (Scalar{3} * kW[5]) * rho * cu5 + Scalar{0.25f} * (b_xyy + b_xxy);
        f5 = e5 + o5;
        f7 = e5 - o5;

        const Scalar e6 = kW[6] * (base + Scalar{4.5f} * a_sum - Scalar{9} * a_xy);
        const Scalar o6 = (Scalar{3} * kW[6]) * rho * cu6 + Scalar{0.25f} * (-b_xyy + b_xxy);
        f6 = e6 + o6;
        f8 = e6 - o6;
    } else {
        if (p.sponge_strength > Scalar{0} && xu >= p.sponge_x0) {
            const Scalar s = static_cast<Scalar>(xu - p.sponge_x0) * p.sponge_inv_w;
            delta_tau += p.sponge_strength * s * s;
        }
        const Scalar wp_eff =
            (delta_tau > Scalar{0}) ? (Scalar{1} / (p.tau0 + delta_tau)) : p.wp;
        const Scalar wm_eff = (p.collision == CollisionModel::TRT)
            ? ((delta_tau > Scalar{0})
                   ? (Scalar{1} / (p.trt_magic / (p.three_nu + delta_tau) + Scalar{0.5f}))
                   : p.wm)
            : wp_eff;

        f0 = f0 - wp_eff * (f0 - kW[0] * rho * u_sq_term);
        relax_pair_2d<1>(f1, f3, rho, ux, uy, u_sq_term, wp_eff, wm_eff);
        relax_pair_2d<2>(f2, f4, rho, ux, uy, u_sq_term, wp_eff, wm_eff);
        relax_pair_2d<5>(f5, f7, rho, ux, uy, u_sq_term, wp_eff, wm_eff);
        relax_pair_2d<6>(f6, f8, rho, ux, uy, u_sq_term, wp_eff, wm_eff);
    }

    f_curr[0][idx] = f0;
    f_curr[1][idx] = f1;
    f_curr[2][idx] = f2;
    f_curr[3][idx] = f3;
    f_curr[4][idx] = f4;
    f_curr[5][idx] = f5;
    f_curr[6][idx] = f6;
    f_curr[7][idx] = f7;
    f_curr[8][idx] = f8;
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void stream_macro_row_2d(
    const PopArrays2D& src_f,
    PopArrays2D& dst_f,
    const CpuGridSlice& grid,
    Scalar rho0,
    Scalar u_inlet,
    std::ptrdiff_t y,
    int& local_div) noexcept {
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const Scalar* wux = kMovingWall ? grid.wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy : nullptr;

    for (std::ptrdiff_t x = 0; x < nx_s; ++x) {
        const auto idx = static_cast<std::size_t>(y * nx_s + x);
        if (grid.mask[idx] != 0) {
            grid.rho[idx] = rho0;
            grid.ux[idx] = Scalar{0};
            grid.uy[idx] = Scalar{0};
            continue;
        }
        Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
        pull_and_bc_2d<kBC, kMovingWall>(
            src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx,
            f0, f1, f2, f3, f4, f5, f6, f7, f8);

        dst_f[0][idx] = f0;
        dst_f[1][idx] = f1;
        dst_f[2][idx] = f2;
        dst_f[3][idx] = f3;
        dst_f[4][idx] = f4;
        dst_f[5][idx] = f5;
        dst_f[6][idx] = f6;
        dst_f[7][idx] = f7;
        dst_f[8][idx] = f8;

        const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
        if (!std::isfinite(rho) || rho <= Scalar{0}) {
            grid.rho[idx] = rho;
            grid.ux[idx] = Scalar{0};
            grid.uy[idx] = Scalar{0};
            local_div = 1;
            continue;
        }
        const Scalar inv_rho = Scalar{1} / rho;
        const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
        const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;
        grid.rho[idx] = rho;
        grid.ux[idx] = ux;
        grid.uy[idx] = uy;
        if (!std::isfinite(ux) || !std::isfinite(uy)) {
            local_div = 1;
        }
    }
}

template <bool kSampleForces, BoundaryCondition kBC, bool kMovingWall>
ForceStats run_grad_driver_2d(
    const CpuGridSlice& grid,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const GradCollideParams2D& params,
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride,
    std::size_t& step_count,
    bool& diverged,
    bool use_omp) noexcept {
    const std::size_t n_samples = kSampleForces ? (sample_window / sample_stride) : 0;
    const std::size_t settling = kSampleForces ? (total_steps - n_samples * sample_stride) : 0;
    const std::size_t nx = grid.nx;
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    [[maybe_unused]] const bool periodic = (kBC == BoundaryCondition::Periodic);
    const std::size_t n_curved = grid.curved_cell_count;
    const bool has_curved = (n_curved > 0);
    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip ||
         kBC == BoundaryCondition::ChannelNoSlip ||
         kBC == BoundaryCondition::ChannelMovingGround);
    const bool has_custom_outlet = kIsChannel && (outlet != OutletModel::ZouHePressure);
    [[maybe_unused]] const int n_threads =
        use_omp ? choose_omp_threads(grid.num_cells, grid.ny, /*is_3d=*/false) : 1;

    std::atomic<int> step_diverged{0};
    std::size_t steps_completed = total_steps;
    double sample_fx = 0.0;
    double sample_fy = 0.0;
    double fx_mean = 0.0;
    double fy_mean = 0.0;
    double fx_m2 = 0.0;
    double fy_m2 = 0.0;
    std::size_t sample_k = 0;

    auto record_welford = [&]() noexcept {
        if (!std::isfinite(sample_fx) || !std::isfinite(sample_fy)) {
            step_diverged.store(1, std::memory_order_relaxed);
            return;
        }
        ++sample_k;
        const double inv_k = 1.0 / static_cast<double>(sample_k);
        const double dx = sample_fx - fx_mean;
        fx_mean += dx * inv_k;
        fx_m2 += dx * (sample_fx - fx_mean);
        const double dy = sample_fy - fy_mean;
        fy_mean += dy * inv_k;
        fy_m2 += dy * (sample_fy - fy_mean);
    };

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
    {
        std::size_t next_sample = settling + sample_stride;
        for (std::size_t s = 1; s <= total_steps; ++s) {
            PopArrays2D& src_f = (((s - 1) & 1U) == 0U) ? *grid.f_curr : *grid.f_next;
            PopArrays2D& dst_f = (((s - 1) & 1U) == 0U) ? *grid.f_next : *grid.f_curr;

            // Stage 1: race-free gradient collision on pre-collision src_f reading time-(s-1) u.
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * nx;
                for (std::ptrdiff_t x = 0; x < nx_s; ++x) {
                    const std::size_t idx = row + static_cast<std::size_t>(x);
                    if (grid.mask[idx] == 0) {
                        grad_collide_cell_2d<kBC, kMovingWall>(
                            src_f, grid, x, y, idx, u_inlet, params);
                    }
                }
            }

            // Stage 2: stream + BCs + sparse Bouzidi + sparse east outlet -> pre-collision dst_f + macro.
            int local_div = 0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
                stream_macro_row_2d<kBC, kMovingWall>(
                    src_f, dst_f, grid, rho0, u_inlet, y, local_div);
            }
            if (has_curved) {
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static) nowait
#endif
                for (std::size_t m = 0; m < n_curved; ++m) {
                    curved_epilogue_cell_2d<kBC, kMovingWall>(
                        src_f, dst_f, grid, m, rho0, u_inlet, local_div);
                }
            }
            if (has_custom_outlet) {
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static) nowait
#endif
                for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
                    east_outlet_epilogue_cell_2d<kBC, kMovingWall>(
                        src_f, dst_f, grid, y, rho0, u_inlet, outlet, outlet_sigma, local_div);
                }
            }
            if (local_div != 0) {
                step_diverged.store(1, std::memory_order_relaxed);
            }
#ifdef _OPENMP
#pragma omp barrier
#endif
            if (step_diverged.load(std::memory_order_relaxed) != 0) {
#ifdef _OPENMP
#pragma omp single nowait
#endif
                {
                    steps_completed = s;
                }
                break;
            }

            if constexpr (kSampleForces) {
                if (s == next_sample) {
#ifdef _OPENMP
#pragma omp single
#endif
                    {
                        sample_fx = 0.0;
                        sample_fy = 0.0;
                    }
                    double lfx = 0.0;
                    double lfy = 0.0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                    for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
                        accumulate_row_force_2d<kMovingWall, /*kFromPostCollision=*/false>(
                            dst_f, grid, periodic, rho0, y, lfx, lfy);
                    }
                    if (has_curved) {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                        for (std::size_t m = 0; m < n_curved; ++m) {
                            accumulate_curved_force_delta_2d<kMovingWall, /*kFromPostCollision=*/false>(
                                dst_f, grid, m, periodic, rho0, lfx, lfy);
                        }
                    }
#ifdef _OPENMP
#pragma omp atomic
#endif
                    sample_fx += lfx;
#ifdef _OPENMP
#pragma omp atomic
#endif
                    sample_fy += lfy;
#ifdef _OPENMP
#pragma omp barrier
#pragma omp single
#endif
                    {
                        record_welford();
                    }
                    if (step_diverged.load(std::memory_order_relaxed) != 0) {
#ifdef _OPENMP
#pragma omp single nowait
#endif
                        {
                            steps_completed = s;
                        }
                        break;
                    }
                    next_sample += sample_stride;
                }
            }
        }
    }

    step_count += steps_completed;
    if ((steps_completed & 1U) != 0U) {
        grid.swap_buffers();
    }
    if (step_diverged.load(std::memory_order_relaxed) != 0) {
        diverged = true;
        return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
    }
    if constexpr (!kSampleForces) {
        return ForceStats{};
    } else {
        const double inv_n = 1.0 / static_cast<double>(n_samples);
        const double fx_rms = std::sqrt(std::max(0.0, fx_m2 * inv_n));
        const double fy_rms = std::sqrt(std::max(0.0, fy_m2 * inv_n));
        if (!std::isfinite(fx_mean) || !std::isfinite(fy_mean) ||
            !std::isfinite(fx_rms) || !std::isfinite(fy_rms)) {
            diverged = true;
            return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
        }
        return ForceStats{fx_mean, fy_mean, 0.0, fx_rms, fy_rms, 0.0, n_samples, false};
    }
}

template <bool kSampleForces, bool kMovingWall>
ForceStats dispatch_grad_bc_2d(
    const CpuGridSlice& grid, BoundaryCondition bc, Scalar rho0, Scalar u_inlet,
    OutletModel outlet, Scalar outlet_sigma, const GradCollideParams2D& params,
    std::size_t total_steps, std::size_t sample_window, std::size_t sample_stride,
    std::size_t& step_count, bool& diverged, bool use_omp) noexcept {
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            return run_grad_driver_2d<kSampleForces, BoundaryCondition::ChannelFreeSlip, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
        case BoundaryCondition::ChannelNoSlip:
            return run_grad_driver_2d<kSampleForces, BoundaryCondition::ChannelNoSlip, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
        case BoundaryCondition::Periodic:
            return run_grad_driver_2d<kSampleForces, BoundaryCondition::Periodic, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
        case BoundaryCondition::ClosedBox:
            return run_grad_driver_2d<kSampleForces, BoundaryCondition::ClosedBox, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
        case BoundaryCondition::ChannelMovingGround:
            return run_grad_driver_2d<kSampleForces, BoundaryCondition::ChannelMovingGround, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
    }
    return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
}

} // namespace

void run_grad_steps_2d(
    CpuGridSlice grid, BoundaryCondition boundary, bool has_wall_velocity,
    Scalar rho0, Scalar u_inlet, OutletModel outlet, Scalar outlet_sigma,
    const GradCollideParams2D& params, std::size_t n_steps,
    std::size_t& step_count, bool& diverged, bool use_omp) noexcept {
    if (has_wall_velocity) {
        (void)dispatch_grad_bc_2d<false, true>(
            grid, boundary, rho0, u_inlet, outlet, outlet_sigma, params, n_steps, 0, 1,
            step_count, diverged, use_omp);
    } else {
        (void)dispatch_grad_bc_2d<false, false>(
            grid, boundary, rho0, u_inlet, outlet, outlet_sigma, params, n_steps, 0, 1,
            step_count, diverged, use_omp);
    }
}

ForceStats run_grad_step_and_sample_2d(
    CpuGridSlice grid, BoundaryCondition boundary, bool has_wall_velocity,
    Scalar rho0, Scalar u_inlet, OutletModel outlet, Scalar outlet_sigma,
    const GradCollideParams2D& params, std::size_t total_steps,
    std::size_t sample_window, std::size_t sample_stride,
    std::size_t& step_count, bool& diverged, bool use_omp) noexcept {
    if (has_wall_velocity) {
        return dispatch_grad_bc_2d<true, true>(
            grid, boundary, rho0, u_inlet, outlet, outlet_sigma, params,
            total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
    }
    return dispatch_grad_bc_2d<true, false>(
        grid, boundary, rho0, u_inlet, outlet, outlet_sigma, params,
        total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
}

} // namespace aero_rl::cpu
