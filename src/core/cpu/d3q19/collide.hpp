#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cpu/d3q19/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu::d3q19 {

enum class CollisionMode : std::uint8_t {
    Laminar,
    Sponge,
    Les,
    RR,
};

struct CollideParams3D {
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

template <int kDir>
inline Scalar compute_cu_3d(Scalar ux, Scalar uy, Scalar uz) noexcept {
    constexpr int cx = kCx[kDir];
    constexpr int cy = kCy[kDir];
    constexpr int cz = kCz[kDir];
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
    if constexpr (cz == 1) {
        cu += uz;
    } else if constexpr (cz == -1) {
        cu -= uz;
    }
    return cu;
}

template <int kDir>
inline void accum_stress_pair_3d(
    Scalar fi, Scalar fo, Scalar rho, Scalar ux, Scalar uy, Scalar uz, Scalar u_sq_term,
    Scalar& pi_xx, Scalar& pi_yy, Scalar& pi_zz,
    Scalar& pi_xy, Scalar& pi_xz, Scalar& pi_yz) noexcept {
    constexpr int cx = kCx[kDir];
    constexpr int cy = kCy[kDir];
    constexpr int cz = kCz[kDir];
    const Scalar cu = compute_cu_3d<kDir>(ux, uy, uz);
    const Scalar two_fp_neq =
        (fi + fo) - (Scalar{2} * kW[kDir]) * rho * (u_sq_term + Scalar{4.5f} * cu * cu);

    if constexpr (cx != 0) pi_xx += two_fp_neq;
    if constexpr (cy != 0) pi_yy += two_fp_neq;
    if constexpr (cz != 0) pi_zz += two_fp_neq;
    if constexpr (cx * cy == 1) pi_xy += two_fp_neq;
    else if constexpr (cx * cy == -1) pi_xy -= two_fp_neq;
    if constexpr (cx * cz == 1) pi_xz += two_fp_neq;
    else if constexpr (cx * cz == -1) pi_xz -= two_fp_neq;
    if constexpr (cy * cz == 1) pi_yz += two_fp_neq;
    else if constexpr (cy * cz == -1) pi_yz -= two_fp_neq;
}

template <int kDir>
inline void relax_pair_3d(
    Scalar& fi, Scalar& fo, Scalar rho, Scalar ux, Scalar uy, Scalar uz,
    Scalar u_sq_term, Scalar wp, Scalar wm) noexcept {
    const Scalar cu = compute_cu_3d<kDir>(ux, uy, uz);
    const Scalar w_rho = kW[kDir] * rho;
    const Scalar d_plus =
        wp * (Scalar{0.5f} * (fi + fo) - w_rho * (u_sq_term + Scalar{4.5f} * cu * cu));
    const Scalar d_minus = wm * (Scalar{0.5f} * (fi - fo) - w_rho * (Scalar{3} * cu));
    fi = fi - d_plus - d_minus;
    fo = fo - d_plus + d_minus;
}

// Weight-tier grouped density and opposite-pair momentum sums avoid float32 upward rounding bias.
inline void compute_macro_3d(
    Scalar f0, Scalar f1, Scalar f2, Scalar f3, Scalar f4, Scalar f5, Scalar f6,
    Scalar f7, Scalar f8, Scalar f9, Scalar f10, Scalar f11, Scalar f12,
    Scalar f13, Scalar f14, Scalar f15, Scalar f16, Scalar f17, Scalar f18,
    Scalar& rho, Scalar& jx, Scalar& jy, Scalar& jz) noexcept {
    const Scalar rho_face = (f1 + f2) + (f3 + f4) + (f5 + f6);
    const Scalar rho_edge =
        (f7 + f8) + (f9 + f10) + (f11 + f12) + (f13 + f14) + (f15 + f16) + (f17 + f18);
    rho = f0 + (rho_face + rho_edge);

    const Scalar d1 = f1 - f2;
    const Scalar d3 = f3 - f4;
    const Scalar d5 = f5 - f6;
    const Scalar d7 = f7 - f8;
    const Scalar d9 = f9 - f10;
    const Scalar d11 = f11 - f12;
    const Scalar d13 = f13 - f14;
    const Scalar d15 = f15 - f16;
    const Scalar d17 = f17 - f18;

    jx = d1 + d7 + d9 + d11 + d13;
    jy = d3 + d7 - d9 + d15 + d17;
    jz = d5 + d11 - d13 + d15 - d17;
}

// Register-level 3D TRT/BGK (+ optional sponge / Smagorinsky LES) collision on scalar values.
// Shared identically between Prologue and fused Pull-BC-Macro-Collide hot loops.
template <CollisionMode kMode>
inline void collide_scalars_3d(
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4, Scalar& f5, Scalar& f6,
    Scalar& f7, Scalar& f8, Scalar& f9, Scalar& f10, Scalar& f11, Scalar& f12,
    Scalar& f13, Scalar& f14, Scalar& f15, Scalar& f16, Scalar& f17, Scalar& f18,
    Scalar rho, Scalar ux, Scalar uy, Scalar uz, std::size_t x, const CollideParams3D& p) noexcept {
    const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy + uz * uz);
    Scalar wp = p.wp;
    Scalar wm = p.wm;

    if constexpr (kMode == CollisionMode::RR) {
        // Local 3rd-order Recursive Regularized (RR) collision on D3Q19 using the Coreixas et al.
        // (2017) orthogonalized dual Hermite basis so all 6 non-aliased 3rd-order moments recover
        // without cross-axis coupling (-1/2 on faces, +1/4 on edges).
        Scalar pi_xx = Scalar{0};
        Scalar pi_yy = Scalar{0};
        Scalar pi_zz = Scalar{0};
        Scalar pi_xy = Scalar{0};
        Scalar pi_xz = Scalar{0};
        Scalar pi_yz = Scalar{0};
        accum_stress_pair_3d<1>(f1, f2, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<3>(f3, f4, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<5>(f5, f6, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<7>(f7, f8, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<9>(f9, f10, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<11>(f11, f12, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<13>(f13, f14, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<15>(f15, f16, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<17>(f17, f18, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);

        Scalar delta_tau = Scalar{0};
        if (p.smag_coeff > Scalar{0}) {
            const Scalar q_neq = std::sqrt(
                pi_xx * pi_xx + pi_yy * pi_yy + pi_zz * pi_zz +
                Scalar{2} * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz));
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

        const Scalar a_xx = rho * ux * ux + one_m_w * pi_xx;
        const Scalar a_yy = rho * uy * uy + one_m_w * pi_yy;
        const Scalar a_zz = rho * uz * uz + one_m_w * pi_zz;
        const Scalar a_xy = rho * ux * uy + one_m_w * pi_xy;
        const Scalar a_xz = rho * ux * uz + one_m_w * pi_xz;
        const Scalar a_yz = rho * uy * uz + one_m_w * pi_yz;

        const Scalar b_xxy =
            rho * ux * ux * uy + one_m_w * (Scalar{2} * ux * pi_xy + uy * pi_xx);
        const Scalar b_xyy =
            rho * ux * uy * uy + one_m_w * (Scalar{2} * uy * pi_xy + ux * pi_yy);
        const Scalar b_xxz =
            rho * ux * ux * uz + one_m_w * (Scalar{2} * ux * pi_xz + uz * pi_xx);
        const Scalar b_xzz =
            rho * ux * uz * uz + one_m_w * (Scalar{2} * uz * pi_xz + ux * pi_zz);
        const Scalar b_yyz =
            rho * uy * uy * uz + one_m_w * (Scalar{2} * uy * pi_yz + uz * pi_yy);
        const Scalar b_yzz =
            rho * uy * uz * uz + one_m_w * (Scalar{2} * uz * pi_yz + uy * pi_zz);

        const Scalar base = rho - Scalar{1.5f} * (a_xx + a_yy + a_zz);
        constexpr Scalar kWf = kW[1];
        constexpr Scalar kWe = kW[7];
        const Scalar c3f_rho = (Scalar{3} * kWf) * rho;
        const Scalar c3e_rho = (Scalar{3} * kWe) * rho;

        f0 = kW[0] * base;

        const Scalar e1 = kWf * (base + Scalar{4.5f} * a_xx);
        const Scalar o1 = c3f_rho * ux - Scalar{0.5f} * (b_xyy + b_xzz);
        f1 = e1 + o1;
        f2 = e1 - o1;

        const Scalar e3 = kWf * (base + Scalar{4.5f} * a_yy);
        const Scalar o3 = c3f_rho * uy - Scalar{0.5f} * (b_xxy + b_yzz);
        f3 = e3 + o3;
        f4 = e3 - o3;

        const Scalar e5 = kWf * (base + Scalar{4.5f} * a_zz);
        const Scalar o5 = c3f_rho * uz - Scalar{0.5f} * (b_xxz + b_yyz);
        f5 = e5 + o5;
        f6 = e5 - o5;

        const Scalar base_xy = base + Scalar{4.5f} * (a_xx + a_yy);
        const Scalar e7 = kWe * (base_xy + Scalar{9} * a_xy);
        const Scalar o7 = c3e_rho * (ux + uy) + Scalar{0.25f} * (b_xyy + b_xxy);
        f7 = e7 + o7;
        f8 = e7 - o7;

        const Scalar e9 = kWe * (base_xy - Scalar{9} * a_xy);
        const Scalar o9 = c3e_rho * (ux - uy) + Scalar{0.25f} * (b_xyy - b_xxy);
        f9 = e9 + o9;
        f10 = e9 - o9;

        const Scalar base_xz = base + Scalar{4.5f} * (a_xx + a_zz);
        const Scalar e11 = kWe * (base_xz + Scalar{9} * a_xz);
        const Scalar o11 = c3e_rho * (ux + uz) + Scalar{0.25f} * (b_xzz + b_xxz);
        f11 = e11 + o11;
        f12 = e11 - o11;

        const Scalar e13 = kWe * (base_xz - Scalar{9} * a_xz);
        const Scalar o13 = c3e_rho * (ux - uz) + Scalar{0.25f} * (b_xzz - b_xxz);
        f13 = e13 + o13;
        f14 = e13 - o13;

        const Scalar base_yz = base + Scalar{4.5f} * (a_yy + a_zz);
        const Scalar e15 = kWe * (base_yz + Scalar{9} * a_yz);
        const Scalar o15 = c3e_rho * (uy + uz) + Scalar{0.25f} * (b_yzz + b_yyz);
        f15 = e15 + o15;
        f16 = e15 - o15;

        const Scalar e17 = kWe * (base_yz - Scalar{9} * a_yz);
        const Scalar o17 = c3e_rho * (uy - uz) + Scalar{0.25f} * (b_yzz - b_yyz);
        f17 = e17 + o17;
        f18 = e17 - o17;
        return;
    }

    if constexpr (kMode == CollisionMode::Les) {
        Scalar pi_xx = Scalar{0};
        Scalar pi_yy = Scalar{0};
        Scalar pi_zz = Scalar{0};
        Scalar pi_xy = Scalar{0};
        Scalar pi_xz = Scalar{0};
        Scalar pi_yz = Scalar{0};
        accum_stress_pair_3d<1>(f1, f2, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<3>(f3, f4, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<5>(f5, f6, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<7>(f7, f8, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<9>(f9, f10, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<11>(f11, f12, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<13>(f13, f14, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<15>(f15, f16, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<17>(f17, f18, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);

        const Scalar q_neq = std::sqrt(
            pi_xx * pi_xx + pi_yy * pi_yy + pi_zz * pi_zz +
            Scalar{2} * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz));
        const Scalar inv_rho = (rho > Scalar{0}) ? (Scalar{1} / rho) : Scalar{0};
        const Scalar smag_term = p.smag_coeff * q_neq * inv_rho;
        const Scalar root = std::sqrt(p.tau0 * p.tau0 + smag_term);
        Scalar delta_tau = smag_term / (Scalar{2} * (p.tau0 + root));
        if (p.sponge_strength > Scalar{0} && x >= p.sponge_x0) {
            const Scalar s = static_cast<Scalar>(x - p.sponge_x0) * p.sponge_inv_w;
            delta_tau += p.sponge_strength * s * s;
        }
        wp = Scalar{1} / (p.tau0 + delta_tau);
        wm = p.is_trt
            ? (Scalar{1} / (p.trt_magic / (p.three_nu + delta_tau) + Scalar{0.5f}))
            : wp;
    } else if constexpr (kMode == CollisionMode::Sponge) {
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
    relax_pair_3d<1>(f1, f2, rho, ux, uy, uz, u_sq_term, wp, wm);
    relax_pair_3d<3>(f3, f4, rho, ux, uy, uz, u_sq_term, wp, wm);
    relax_pair_3d<5>(f5, f6, rho, ux, uy, uz, u_sq_term, wp, wm);
    relax_pair_3d<7>(f7, f8, rho, ux, uy, uz, u_sq_term, wp, wm);
    relax_pair_3d<9>(f9, f10, rho, ux, uy, uz, u_sq_term, wp, wm);
    relax_pair_3d<11>(f11, f12, rho, ux, uy, uz, u_sq_term, wp, wm);
    relax_pair_3d<13>(f13, f14, rho, ux, uy, uz, u_sq_term, wp, wm);
    relax_pair_3d<15>(f15, f16, rho, ux, uy, uz, u_sq_term, wp, wm);
    relax_pair_3d<17>(f17, f18, rho, ux, uy, uz, u_sq_term, wp, wm);
}

} // namespace aero_rl::cpu::d3q19
