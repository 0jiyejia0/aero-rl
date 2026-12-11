#include "core/cpu/d2q9/collide.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <utility>

namespace aero_rl::cpu {

namespace {

// Four opposite non-zero velocity pairs for unified TRT/BGK collision.
constexpr std::array<std::pair<int, int>, 4> kOppositePairs = {
    {{1, 3}, {2, 4}, {5, 7}, {6, 8}},
};

inline void collide_cell_pairs(
    CpuGrid& grid,
    std::size_t idx,
    Scalar rho,
    Scalar ux,
    Scalar uy,
    Scalar wp,
    Scalar wm) noexcept {
    const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy);
    const Scalar f0 = grid.f_curr[0][idx];
    grid.f_curr[0][idx] = f0 - wp * (f0 - kW[0] * rho * u_sq_term);

    for (const auto& [i, opp] : kOppositePairs) {
        const Scalar fi = grid.f_curr[i][idx];
        const Scalar fo = grid.f_curr[opp][idx];
        const Scalar cu =
            static_cast<Scalar>(kCx[i]) * ux + static_cast<Scalar>(kCy[i]) * uy;
        const Scalar w_rho = kW[i] * rho;
        const Scalar d_plus =
            wp * (Scalar{0.5f} * (fi + fo) - w_rho * (u_sq_term + Scalar{4.5f} * cu * cu));
        const Scalar d_minus =
            wm * (Scalar{0.5f} * (fi - fo) - w_rho * (Scalar{3} * cu));
        grid.f_curr[i][idx] = fi - d_plus - d_minus;
        grid.f_curr[opp][idx] = fo - d_plus + d_minus;
    }
}

} // namespace

void collide_laminar(CpuGrid& grid, Scalar omega_plus, Scalar omega_minus) noexcept {
    const std::size_t n = grid.num_cells;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t idx = 0; idx < n; ++idx) {
        if (grid.mask[idx] != 0) {
            continue;
        }
        collide_cell_pairs(
            grid, idx, grid.rho[idx], grid.ux[idx], grid.uy[idx], omega_plus, omega_minus);
    }
}

void collide_sponge(
    CpuGrid& grid,
    Scalar tau0,
    Scalar three_nu,
    Scalar omega_plus,
    Scalar omega_minus,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength) noexcept {
    const std::size_t nx = grid.nx;
    const std::size_t ny = grid.ny;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t y = 0; y < ny; ++y) {
        const std::size_t row = y * nx;
        for (std::size_t x = 0; x < nx; ++x) {
            const std::size_t idx = row + x;
            if (grid.mask[idx] != 0) {
                continue;
            }
            Scalar wp = omega_plus;
            Scalar wm = omega_minus;
            if (x >= sponge_x0) {
                const Scalar s = static_cast<Scalar>(x - sponge_x0) * sponge_inv_w;
                const Scalar delta_tau = sponge_strength * s * s;
                wp = Scalar{1} / (tau0 + delta_tau);
                wm = is_trt
                    ? (Scalar{1} / (trt_magic / (three_nu + delta_tau) + Scalar{0.5f}))
                    : wp;
            }
            collide_cell_pairs(grid, idx, grid.rho[idx], grid.ux[idx], grid.uy[idx], wp, wm);
        }
    }
}

void collide_les(
    CpuGrid& grid,
    Scalar tau0,
    Scalar three_nu,
    Scalar smag_coeff,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength) noexcept {
    const Scalar tau0_sq = tau0 * tau0;
    const std::size_t nx = grid.nx;
    const std::size_t n = grid.num_cells;
    const bool use_sponge = (sponge_strength > Scalar{0});

    // Smagorinsky LES collision in registers with optional additive sponge viscosity:
    //   delta_tau = delta_tau_les + delta_tau_sponge(x)
    // Rationalizing delta_tau_les avoids float32 cancellation in (tau_eff - 0.5) = 3*nu + delta_tau.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t idx = 0; idx < n; ++idx) {
        if (grid.mask[idx] != 0) {
            continue;
        }
        const Scalar rho = grid.rho[idx];
        const Scalar ux = grid.ux[idx];
        const Scalar uy = grid.uy[idx];
        const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy);

        std::array<Scalar, 4> fi_buf{};
        std::array<Scalar, 4> fo_buf{};
        std::array<Scalar, 4> fp_neq{};
        std::array<Scalar, 4> fm_neq{};
        for (std::size_t p = 0; p < 4; ++p) {
            const auto [i, opp] = kOppositePairs[p];
            const Scalar fi = grid.f_curr[i][idx];
            const Scalar fo = grid.f_curr[opp][idx];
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
        Scalar delta_tau = smag_term / (Scalar{2} * (tau0 + root));
        if (use_sponge) {
            const std::size_t x = idx % nx;
            if (x >= sponge_x0) {
                const Scalar s = static_cast<Scalar>(x - sponge_x0) * sponge_inv_w;
                delta_tau += sponge_strength * s * s;
            }
        }

        const Scalar wp_eff = Scalar{1} / (tau0 + delta_tau);
        const Scalar wm_eff = is_trt
            ? (Scalar{1} / (trt_magic / (three_nu + delta_tau) + Scalar{0.5f}))
            : wp_eff;

        const Scalar f0 = grid.f_curr[0][idx];
        grid.f_curr[0][idx] = f0 - wp_eff * (f0 - kW[0] * rho * u_sq_term);
        for (std::size_t p = 0; p < 4; ++p) {
            const auto [i, opp] = kOppositePairs[p];
            const Scalar d_plus = wp_eff * fp_neq[p];
            const Scalar d_minus = wm_eff * fm_neq[p];
            grid.f_curr[i][idx] = fi_buf[p] - d_plus - d_minus;
            grid.f_curr[opp][idx] = fo_buf[p] - d_plus + d_minus;
        }
    }
}

} // namespace aero_rl::cpu
