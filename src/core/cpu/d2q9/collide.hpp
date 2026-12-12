#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cpu/d2q9/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

enum class CollisionMode : std::uint8_t {
    Laminar,
    Sponge,
    Les,
    RR,
};

struct CollideParams {
    Scalar tau0 = Scalar{1};
    Scalar three_nu = Scalar{0};
    Scalar wp = Scalar{1};
    Scalar wm = Scalar{1};
    Scalar smag_coeff = Scalar{0};
    Scalar trt_magic = Scalar{0.25f};
    std::size_t sponge_x0 = 0;
    Scalar sponge_inv_w = Scalar{0};
    Scalar sponge_strength = Scalar{0};
    bool is_trt = true;
};

inline void apply_pair_deltas_2d(
    Scalar& fi, Scalar& fo, Scalar d_plus, Scalar d_minus) noexcept {
    fi = fi - d_plus - d_minus;
    fo = fo - d_plus + d_minus;
}

template <int kDir>
inline void relax_pair_2d(
    Scalar& fi,
    Scalar& fo,
    Scalar rho,
    Scalar ux,
    Scalar uy,
    Scalar u_sq_term,
    Scalar wp,
    Scalar wm) noexcept {
    constexpr int cx = kCx[kDir];
    constexpr int cy = kCy[kDir];
    Scalar cu = Scalar{0};
    if constexpr (cx == 1) {
        cu += ux;
    } else if constexpr (cx == -1) {
        cu -= ux;
    }
    if constexpr (cy == 1) {
        cu += uy;
    } else if constexpr (cy == -1) {
        cu -= uy;
    }
    const Scalar w_rho = kW[kDir] * rho;
    const Scalar d_plus =
        wp * (Scalar{0.5f} * (fi + fo) - w_rho * (u_sq_term + Scalar{4.5f} * cu * cu));
    const Scalar d_minus =
        wm * (Scalar{0.5f} * (fi - fo) - w_rho * (Scalar{3} * cu));
    apply_pair_deltas_2d(fi, fo, d_plus, d_minus);
}

// Register-level 2D TRT/BGK (+ optional sponge / Smagorinsky LES) collision on scalar values.
// Shared identically between Prologue and fused Pull-BC-Macro-Collide hot loops.
template <CollisionMode kMode>
inline void collide_scalars_2d(
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4,
    Scalar& f5, Scalar& f6, Scalar& f7, Scalar& f8,
    Scalar rho, Scalar ux, Scalar uy, std::size_t x, const CollideParams& p) noexcept {
    const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy);

    if constexpr (kMode == CollisionMode::RR) {
        // Local 3rd-order Recursive Regularized (RR) collision (Latt & Chopard 2006 / Malaspinas
        // 2015 / Coreixas et al. 2017): reconstructs exact 2nd+3rd order Hermite equilibrium and
        // non-equilibrium from (rho, u, Pi_neq), filtering ghost modes each step.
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

        const Scalar pi_xx = Scalar{2} * (fp0 + fp2 + fp3);
        const Scalar pi_yy = Scalar{2} * (fp1 + fp2 + fp3);
        const Scalar pi_xy = Scalar{2} * (fp2 - fp3);

        Scalar delta_tau = Scalar{0};
        if (p.smag_coeff > Scalar{0}) {
            const Scalar q_neq =
                std::sqrt(pi_xx * pi_xx + pi_yy * pi_yy + Scalar{2} * pi_xy * pi_xy);
            const Scalar inv_rho = (rho > Scalar{0}) ? (Scalar{1} / rho) : Scalar{0};
            const Scalar smag_term = p.smag_coeff * q_neq * inv_rho;
            const Scalar root = std::sqrt(p.tau0 * p.tau0 + smag_term);
            delta_tau = smag_term / (Scalar{2} * (p.tau0 + root));
        }
        if (p.sponge_strength > Scalar{0} && x >= p.sponge_x0) {
            const Scalar s = static_cast<Scalar>(x - p.sponge_x0) * p.sponge_inv_w;
            delta_tau += p.sponge_strength * s * s;
        }
        const Scalar omega_eff =
            (delta_tau > Scalar{0}) ? (Scalar{1} / (p.tau0 + delta_tau)) : p.wp;
        const Scalar one_m_w = Scalar{1} - omega_eff;

        // Combine 2nd-order and 3rd-order Hermite moments: a^(0) + (1 - omega_eff) * a^(1).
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

        // D2Q9 3rd-order Hermite basis (27/2) * w_i * (c_a^2 - 1/3) * c_b is strictly orthogonal,
        // evaluating to -1/2 on axis pairs and +1/4 on diagonal pairs.
        const Scalar e1 = kW[1] * (base + Scalar{4.5f} * a_xx);
        const Scalar o1 = (Scalar{3} * kW[1]) * rho * ux - Scalar{0.5f} * b_xyy;
        f1 = e1 + o1;
        f3 = e1 - o1;

        const Scalar e2 = kW[2] * (base + Scalar{4.5f} * a_yy);
        const Scalar o2 = (Scalar{3} * kW[2]) * rho * uy - Scalar{0.5f} * b_xxy;
        f2 = e2 + o2;
        f4 = e2 - o2;

        const Scalar e5 = kW[5] * (base + Scalar{4.5f} * a_sum + Scalar{9} * a_xy);
        const Scalar o5 =
            (Scalar{3} * kW[5]) * rho * cu5 + Scalar{0.25f} * (b_xyy + b_xxy);
        f5 = e5 + o5;
        f7 = e5 - o5;

        const Scalar e6 = kW[6] * (base + Scalar{4.5f} * a_sum - Scalar{9} * a_xy);
        const Scalar o6 =
            (Scalar{3} * kW[6]) * rho * cu6 + Scalar{0.25f} * (-b_xyy + b_xxy);
        f6 = e6 + o6;
        f8 = e6 - o6;
    } else if constexpr (kMode == CollisionMode::Les) {
        const Scalar w1_rho = kW[1] * rho;
        const Scalar w5_rho = kW[5] * rho;

        const Scalar cu1 = ux;
        const Scalar cu2 = uy;
        const Scalar cu5 = ux + uy;
        const Scalar cu6 = -ux + uy;

        const Scalar fp0 =
            Scalar{0.5f} * (f1 + f3) - w1_rho * (u_sq_term + Scalar{4.5f} * cu1 * cu1);
        const Scalar fm0 = Scalar{0.5f} * (f1 - f3) - w1_rho * (Scalar{3} * cu1);
        const Scalar fp1 =
            Scalar{0.5f} * (f2 + f4) - w1_rho * (u_sq_term + Scalar{4.5f} * cu2 * cu2);
        const Scalar fm1 = Scalar{0.5f} * (f2 - f4) - w1_rho * (Scalar{3} * cu2);
        const Scalar fp2 =
            Scalar{0.5f} * (f5 + f7) - w5_rho * (u_sq_term + Scalar{4.5f} * cu5 * cu5);
        const Scalar fm2 = Scalar{0.5f} * (f5 - f7) - w5_rho * (Scalar{3} * cu5);
        const Scalar fp3 =
            Scalar{0.5f} * (f6 + f8) - w5_rho * (u_sq_term + Scalar{4.5f} * cu6 * cu6);
        const Scalar fm3 = Scalar{0.5f} * (f6 - f8) - w5_rho * (Scalar{3} * cu6);

        // Pi_ab^neq = 2 * sum_pairs c_ia * c_ib * (f_i+ - feq_i+); off-diagonal Pi_xy has factor 2.
        const Scalar pi_xx = Scalar{2} * (fp0 + fp2 + fp3);
        const Scalar pi_yy = Scalar{2} * (fp1 + fp2 + fp3);
        const Scalar pi_xy = Scalar{2} * (fp2 - fp3);
        const Scalar q_neq =
            std::sqrt(pi_xx * pi_xx + pi_yy * pi_yy + Scalar{2} * pi_xy * pi_xy);

        const Scalar inv_rho = (rho > Scalar{0}) ? (Scalar{1} / rho) : Scalar{0};
        const Scalar smag_term = p.smag_coeff * q_neq * inv_rho;
        const Scalar root = std::sqrt(p.tau0 * p.tau0 + smag_term);
        Scalar delta_tau = smag_term / (Scalar{2} * (p.tau0 + root));
        if (p.sponge_strength > Scalar{0} && x >= p.sponge_x0) {
            const Scalar s = static_cast<Scalar>(x - p.sponge_x0) * p.sponge_inv_w;
            delta_tau += p.sponge_strength * s * s;
        }
        const Scalar wp_eff = Scalar{1} / (p.tau0 + delta_tau);
        const Scalar wm_eff = p.is_trt
            ? (Scalar{1} / (p.trt_magic / (p.three_nu + delta_tau) + Scalar{0.5f}))
            : wp_eff;

        f0 = f0 - wp_eff * (f0 - kW[0] * rho * u_sq_term);
        apply_pair_deltas_2d(f1, f3, wp_eff * fp0, wm_eff * fm0);
        apply_pair_deltas_2d(f2, f4, wp_eff * fp1, wm_eff * fm1);
        apply_pair_deltas_2d(f5, f7, wp_eff * fp2, wm_eff * fm2);
        apply_pair_deltas_2d(f6, f8, wp_eff * fp3, wm_eff * fm3);
    } else {
        Scalar wp = p.wp;
        Scalar wm = p.wm;
        if constexpr (kMode == CollisionMode::Sponge) {
            if (x >= p.sponge_x0) {
                const Scalar s = static_cast<Scalar>(x - p.sponge_x0) * p.sponge_inv_w;
                const Scalar delta_tau = p.sponge_strength * s * s;
                wp = Scalar{1} / (p.tau0 + delta_tau);
                wm = p.is_trt
                    ? (Scalar{1} / (p.trt_magic / (p.three_nu + delta_tau) + Scalar{0.5f}))
                    : wp;
            }
        }
        f0 = f0 - wp * (f0 - kW[0] * rho * u_sq_term);
        relax_pair_2d<1>(f1, f3, rho, ux, uy, u_sq_term, wp, wm);
        relax_pair_2d<2>(f2, f4, rho, ux, uy, u_sq_term, wp, wm);
        relax_pair_2d<5>(f5, f7, rho, ux, uy, u_sq_term, wp, wm);
        relax_pair_2d<6>(f6, f8, rho, ux, uy, u_sq_term, wp, wm);
    }
}

} // namespace aero_rl::cpu
