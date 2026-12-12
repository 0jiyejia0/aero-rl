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

    if constexpr (kMode == CollisionMode::Les) {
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
