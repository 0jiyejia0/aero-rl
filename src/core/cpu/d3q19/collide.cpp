#include "core/cpu/d3q19/collide.hpp"

#include <cmath>
#include <cstddef>

namespace aero_rl::cpu::d3q19 {

namespace {

inline void collide_cell_pairs(
    CpuGrid3D& grid,
    std::size_t idx,
    Scalar rho,
    Scalar ux,
    Scalar uy,
    Scalar uz,
    Scalar wp,
    Scalar wm) noexcept {
    const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy + uz * uz);
    const Scalar f0 = grid.f_curr[0][idx];
    grid.f_curr[0][idx] = f0 - wp * (f0 - kW[0] * rho * u_sq_term);

    for (int i = 1; i < kQ; i += 2) {
        const int opp = i + 1;
        const Scalar fi = grid.f_curr[i][idx];
        const Scalar fo = grid.f_curr[opp][idx];
        const Scalar cu = static_cast<Scalar>(kCx[i]) * ux +
                          static_cast<Scalar>(kCy[i]) * uy +
                          static_cast<Scalar>(kCz[i]) * uz;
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

void collide_laminar(CpuGrid3D& grid, Scalar omega_plus, Scalar omega_minus) noexcept {
    const std::size_t n = grid.num_cells;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t idx = 0; idx < n; ++idx) {
        if (grid.mask[idx] != 0) {
            continue;
        }
        collide_cell_pairs(
            grid, idx, grid.rho[idx], grid.ux[idx], grid.uy[idx], grid.uz[idx],
            omega_plus, omega_minus);
    }
}

void collide_sponge(
    CpuGrid3D& grid,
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
    const std::size_t nz = grid.nz;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            const std::size_t row = (z * ny + y) * nx;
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
                collide_cell_pairs(
                    grid, idx, grid.rho[idx], grid.ux[idx], grid.uy[idx], grid.uz[idx], wp, wm);
            }
        }
    }
}

void collide_les(
    CpuGrid3D& grid,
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

    // Two-pass per-cell register Smagorinsky LES with optional additive sponge viscosity:
    // Pass 1 accumulates symmetric non-equilibrium stress Pi_ab^neq across the 9 pairs;
    // Pass 2 relaxes f0 and all 9 pairs with local (wp_eff, wm_eff) from L1-hot populations.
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
        const Scalar uz = grid.uz[idx];
        const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy + uz * uz);

        Scalar pi_xx = Scalar{0};
        Scalar pi_yy = Scalar{0};
        Scalar pi_zz = Scalar{0};
        Scalar pi_xy = Scalar{0};
        Scalar pi_xz = Scalar{0};
        Scalar pi_yz = Scalar{0};
        for (int i = 1; i < kQ; i += 2) {
            const Scalar fi = grid.f_curr[i][idx];
            const Scalar fo = grid.f_curr[i + 1][idx];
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
        collide_cell_pairs(grid, idx, rho, ux, uy, uz, wp_eff, wm_eff);
    }
}

} // namespace aero_rl::cpu::d3q19
