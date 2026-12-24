#include "core/cpu/d3q19/step_grad.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cpu/d3q19/boundaries.hpp"
#include "core/cpu/d3q19/collide.hpp"
#include "core/cpu/d3q19/curved.hpp"
#include "core/cpu/d3q19/forces.hpp"
#include "core/cpu/d3q19/outlet.hpp"
#include "core/cpu/omp_utils.hpp"

namespace aero_rl::cpu::d3q19 {

namespace {

enum class NbKind : std::uint8_t { Fluid, Wall, FreeSlip, Open };

// 2nd-order half-step Lagrange derivative next to known-velocity walls (located at +-0.5).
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
inline void compute_vel_grad_3d(
    const Scalar* __restrict__ ux,
    const Scalar* __restrict__ uy,
    const Scalar* __restrict__ uz,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ wall_uz,
    Scalar u_inlet,
    std::ptrdiff_t nx,
    std::ptrdiff_t ny,
    std::ptrdiff_t nz,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::ptrdiff_t z,
    std::size_t idx,
    Scalar& a11, Scalar& a12, Scalar& a13,
    Scalar& a21, Scalar& a22, Scalar& a23,
    Scalar& a31, Scalar& a32, Scalar& a33) noexcept {
    constexpr bool kPeriodic = (kBC == BoundaryCondition::Periodic);
    const Scalar ux_c = ux[idx];
    const Scalar uy_c = uy[idx];
    const Scalar uz_c = uz[idx];
    const std::size_t plane = static_cast<std::size_t>(nx * ny);
    const std::size_t z_plane = static_cast<std::size_t>(z) * plane;
    const std::size_t row_base = z_plane + static_cast<std::size_t>(y * nx);

    auto read_nb = [&](std::size_t nb, NbKind& kind,
                       Scalar& vx, Scalar& vy, Scalar& vz) noexcept {
        if (mask[nb] == 0) {
            kind = NbKind::Fluid;
            vx = ux[nb];
            vy = uy[nb];
            vz = uz[nb];
        } else {
            kind = NbKind::Wall;
            vx = kMovingWall ? wall_ux[nb] : Scalar{0};
            vy = kMovingWall ? wall_uy[nb] : Scalar{0};
            vz = kMovingWall ? wall_uz[nb] : Scalar{0};
        }
    };

    // Axis x
    {
        NbKind km = NbKind::Open;
        NbKind kp = NbKind::Open;
        Scalar umx = Scalar{0}, umy = Scalar{0}, umz = Scalar{0};
        Scalar upx = Scalar{0}, upy = Scalar{0}, upz = Scalar{0};
        if (x > 0 || kPeriodic) {
            const std::ptrdiff_t xm = (x > 0) ? (x - 1) : (nx - 1);
            read_nb(row_base + static_cast<std::size_t>(xm), km, umx, umy, umz);
        } else if constexpr (kBC == BoundaryCondition::ClosedBox) {
            km = NbKind::Wall;
        }
        if (x + 1 < nx || kPeriodic) {
            const std::ptrdiff_t xp = (x + 1 < nx) ? (x + 1) : 0;
            read_nb(row_base + static_cast<std::size_t>(xp), kp, upx, upy, upz);
        } else if constexpr (kBC == BoundaryCondition::ClosedBox) {
            kp = NbKind::Wall;
        }
        a11 = deriv_1d_wall(ux_c, km, umx, kp, upx, /*is_normal=*/true);
        a12 = deriv_1d_wall(uy_c, km, umy, kp, upy, /*is_normal=*/false);
        a13 = deriv_1d_wall(uz_c, km, umz, kp, upz, /*is_normal=*/false);
    }

    // Axis y
    {
        NbKind km = NbKind::Wall;
        NbKind kp = NbKind::Wall;
        Scalar umx = Scalar{0}, umy = Scalar{0}, umz = Scalar{0};
        Scalar upx = Scalar{0}, upy = Scalar{0}, upz = Scalar{0};
        const std::size_t z_off = z_plane + static_cast<std::size_t>(x);
        if (y > 0 || kPeriodic) {
            const std::ptrdiff_t ym = (y > 0) ? (y - 1) : (ny - 1);
            read_nb(z_off + static_cast<std::size_t>(ym * nx), km, umx, umy, umz);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip) {
            km = NbKind::FreeSlip;
        } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround) {
            km = NbKind::Wall;
            umx = u_inlet;
        }
        if (y + 1 < ny || kPeriodic) {
            const std::ptrdiff_t yp = (y + 1 < ny) ? (y + 1) : 0;
            read_nb(z_off + static_cast<std::size_t>(yp * nx), kp, upx, upy, upz);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip ||
                             kBC == BoundaryCondition::ChannelMovingGround) {
            kp = NbKind::FreeSlip;
        }
        a21 = deriv_1d_wall(ux_c, km, umx, kp, upx, /*is_normal=*/false);
        a22 = deriv_1d_wall(uy_c, km, umy, kp, upy, /*is_normal=*/true);
        a23 = deriv_1d_wall(uz_c, km, umz, kp, upz, /*is_normal=*/false);
    }

    // Axis z
    {
        NbKind km = NbKind::Wall;
        NbKind kp = NbKind::Wall;
        Scalar umx = Scalar{0}, umy = Scalar{0}, umz = Scalar{0};
        Scalar upx = Scalar{0}, upy = Scalar{0}, upz = Scalar{0};
        const std::size_t xy_off = static_cast<std::size_t>(y * nx + x);
        if (z > 0 || kPeriodic) {
            const std::ptrdiff_t zm = (z > 0) ? (z - 1) : (nz - 1);
            read_nb(static_cast<std::size_t>(zm) * plane + xy_off, km, umx, umy, umz);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip ||
                             kBC == BoundaryCondition::ChannelMovingGround) {
            km = NbKind::FreeSlip;
        }
        if (z + 1 < nz || kPeriodic) {
            const std::ptrdiff_t zp = (z + 1 < nz) ? (z + 1) : 0;
            read_nb(static_cast<std::size_t>(zp) * plane + xy_off, kp, upx, upy, upz);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip ||
                             kBC == BoundaryCondition::ChannelMovingGround) {
            kp = NbKind::FreeSlip;
        }
        a31 = deriv_1d_wall(ux_c, km, umx, kp, upx, /*is_normal=*/false);
        a32 = deriv_1d_wall(uy_c, km, umy, kp, upy, /*is_normal=*/false);
        a33 = deriv_1d_wall(uz_c, km, umz, kp, upz, /*is_normal=*/true);
    }
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void grad_collide_cell_3d(
    PopArrays3D& f_curr,
    const CpuGrid3D& grid,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::ptrdiff_t z,
    std::size_t idx,
    Scalar u_inlet,
    const GradCollideParams3D& p) noexcept {
    const Scalar* wux = kMovingWall ? grid.wall_ux.data() : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy.data() : nullptr;
    const Scalar* wuz = kMovingWall ? grid.wall_uz.data() : nullptr;
    Scalar a11, a12, a13, a21, a22, a23, a31, a32, a33;
    compute_vel_grad_3d<kBC, kMovingWall>(
        grid.ux.data(), grid.uy.data(), grid.uz.data(), grid.mask.data(),
        wux, wuy, wuz, u_inlet,
        static_cast<std::ptrdiff_t>(grid.nx), static_cast<std::ptrdiff_t>(grid.ny),
        static_cast<std::ptrdiff_t>(grid.nz), x, y, z, idx,
        a11, a12, a13, a21, a22, a23, a31, a32, a33);

    // Vreman (2004) 3D eddy viscosity (beta_ij = sum_m alpha_mi * alpha_mj).
    // Vanishes identically in laminar plane/pipe Poiseuille, Couette, and rank-1 shear flows.
    Scalar delta_tau = Scalar{0};
    if (p.use_vreman) {
        const Scalar alpha_sq =
            a11 * a11 + a12 * a12 + a13 * a13 +
            a21 * a21 + a22 * a22 + a23 * a23 +
            a31 * a31 + a32 * a32 + a33 * a33;
        const Scalar b11 = a11 * a11 + a21 * a21 + a31 * a31;
        const Scalar b22 = a12 * a12 + a22 * a22 + a32 * a32;
        const Scalar b33 = a13 * a13 + a23 * a23 + a33 * a33;
        const Scalar b12 = a11 * a12 + a21 * a22 + a31 * a32;
        const Scalar b13 = a11 * a13 + a21 * a23 + a31 * a33;
        const Scalar b23 = a12 * a13 + a22 * a23 + a32 * a33;
        const Scalar b_beta =
            (b11 * b22 - b12 * b12) + (b11 * b33 - b13 * b13) + (b22 * b33 - b23 * b23);
        if (alpha_sq > Scalar{1e-20f} && b_beta > Scalar{0}) {
            const Scalar nu_t = p.vreman_cv * std::sqrt(b_beta / alpha_sq);
            delta_tau = Scalar{3} * nu_t;
        }
    }

    const Scalar rho = grid.rho[idx];
    const Scalar ux = grid.ux[idx];
    const Scalar uy = grid.uy[idx];
    const Scalar uz = grid.uz[idx];
    const Scalar u_sq_term = Scalar{1} - Scalar{1.5f} * (ux * ux + uy * uy + uz * uz);
    const auto xu = static_cast<std::size_t>(x);

    if (p.collision == CollisionModel::RR || p.collision == CollisionModel::HRR) {
        Scalar pi_xx = Scalar{0}, pi_yy = Scalar{0}, pi_zz = Scalar{0};
        Scalar pi_xy = Scalar{0}, pi_xz = Scalar{0}, pi_yz = Scalar{0};
        accum_stress_pair_3d<1>(f_curr[1][idx], f_curr[2][idx], rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<3>(f_curr[3][idx], f_curr[4][idx], rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<5>(f_curr[5][idx], f_curr[6][idx], rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<7>(f_curr[7][idx], f_curr[8][idx], rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<9>(f_curr[9][idx], f_curr[10][idx], rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<11>(f_curr[11][idx], f_curr[12][idx], rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<13>(f_curr[13][idx], f_curr[14][idx], rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<15>(f_curr[15][idx], f_curr[16][idx], rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_pair_3d<17>(f_curr[17][idx], f_curr[18][idx], rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);

        if (!p.use_vreman && p.smag_coeff > Scalar{0}) {
            const Scalar q_neq = std::sqrt(
                pi_xx * pi_xx + pi_yy * pi_yy + pi_zz * pi_zz +
                Scalar{2} * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz));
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
            const Scalar fd_scale = -(Scalar{2} / Scalar{3}) * rho * tau_eff;
            const Scalar sig = p.hrr_sigma;
            const Scalar one_m_sig = Scalar{1} - sig;
            pi_xx = sig * pi_xx + one_m_sig * (fd_scale * a11);
            pi_yy = sig * pi_yy + one_m_sig * (fd_scale * a22);
            pi_zz = sig * pi_zz + one_m_sig * (fd_scale * a33);
            pi_xy = sig * pi_xy + one_m_sig * (fd_scale * Scalar{0.5f} * (a12 + a21));
            pi_xz = sig * pi_xz + one_m_sig * (fd_scale * Scalar{0.5f} * (a13 + a31));
            pi_yz = sig * pi_yz + one_m_sig * (fd_scale * Scalar{0.5f} * (a23 + a32));
        }

        const Scalar a_xx = rho * ux * ux + one_m_w * pi_xx;
        const Scalar a_yy = rho * uy * uy + one_m_w * pi_yy;
        const Scalar a_zz = rho * uz * uz + one_m_w * pi_zz;
        const Scalar a_xy = rho * ux * uy + one_m_w * pi_xy;
        const Scalar a_xz = rho * ux * uz + one_m_w * pi_xz;
        const Scalar a_yz = rho * uy * uz + one_m_w * pi_yz;

        const Scalar b_xxy = rho * ux * ux * uy + one_m_w * (Scalar{2} * ux * pi_xy + uy * pi_xx);
        const Scalar b_xyy = rho * ux * uy * uy + one_m_w * (Scalar{2} * uy * pi_xy + ux * pi_yy);
        const Scalar b_xxz = rho * ux * ux * uz + one_m_w * (Scalar{2} * ux * pi_xz + uz * pi_xx);
        const Scalar b_xzz = rho * ux * uz * uz + one_m_w * (Scalar{2} * uz * pi_xz + ux * pi_zz);
        const Scalar b_yyz = rho * uy * uy * uz + one_m_w * (Scalar{2} * uy * pi_yz + uz * pi_yy);
        const Scalar b_yzz = rho * uy * uz * uz + one_m_w * (Scalar{2} * uz * pi_yz + uy * pi_zz);

        const Scalar base = rho - Scalar{1.5f} * (a_xx + a_yy + a_zz);
        constexpr Scalar kWf = kW[1];
        constexpr Scalar kWe = kW[7];
        const Scalar c3f_rho = (Scalar{3} * kWf) * rho;
        const Scalar c3e_rho = (Scalar{3} * kWe) * rho;

        f_curr[0][idx] = kW[0] * base;

        const Scalar e1 = kWf * (base + Scalar{4.5f} * a_xx);
        const Scalar o1 = c3f_rho * ux - Scalar{0.5f} * (b_xyy + b_xzz);
        f_curr[1][idx] = e1 + o1;
        f_curr[2][idx] = e1 - o1;

        const Scalar e3 = kWf * (base + Scalar{4.5f} * a_yy);
        const Scalar o3 = c3f_rho * uy - Scalar{0.5f} * (b_xxy + b_yzz);
        f_curr[3][idx] = e3 + o3;
        f_curr[4][idx] = e3 - o3;

        const Scalar e5 = kWf * (base + Scalar{4.5f} * a_zz);
        const Scalar o5 = c3f_rho * uz - Scalar{0.5f} * (b_xxz + b_yyz);
        f_curr[5][idx] = e5 + o5;
        f_curr[6][idx] = e5 - o5;

        const Scalar base_xy = base + Scalar{4.5f} * (a_xx + a_yy);
        const Scalar e7 = kWe * (base_xy + Scalar{9} * a_xy);
        const Scalar o7 = c3e_rho * (ux + uy) + Scalar{0.25f} * (b_xyy + b_xxy);
        f_curr[7][idx] = e7 + o7;
        f_curr[8][idx] = e7 - o7;

        const Scalar e9 = kWe * (base_xy - Scalar{9} * a_xy);
        const Scalar o9 = c3e_rho * (ux - uy) + Scalar{0.25f} * (b_xyy - b_xxy);
        f_curr[9][idx] = e9 + o9;
        f_curr[10][idx] = e9 - o9;

        const Scalar base_xz = base + Scalar{4.5f} * (a_xx + a_zz);
        const Scalar e11 = kWe * (base_xz + Scalar{9} * a_xz);
        const Scalar o11 = c3e_rho * (ux + uz) + Scalar{0.25f} * (b_xzz + b_xxz);
        f_curr[11][idx] = e11 + o11;
        f_curr[12][idx] = e11 - o11;

        const Scalar e13 = kWe * (base_xz - Scalar{9} * a_xz);
        const Scalar o13 = c3e_rho * (ux - uz) + Scalar{0.25f} * (b_xzz - b_xxz);
        f_curr[13][idx] = e13 + o13;
        f_curr[14][idx] = e13 - o13;

        const Scalar base_yz = base + Scalar{4.5f} * (a_yy + a_zz);
        const Scalar e15 = kWe * (base_yz + Scalar{9} * a_yz);
        const Scalar o15 = c3e_rho * (uy + uz) + Scalar{0.25f} * (b_yzz + b_yyz);
        f_curr[15][idx] = e15 + o15;
        f_curr[16][idx] = e15 - o15;

        const Scalar e17 = kWe * (base_yz - Scalar{9} * a_yz);
        const Scalar o17 = c3e_rho * (uy - uz) + Scalar{0.25f} * (b_yzz - b_yyz);
        f_curr[17][idx] = e17 + o17;
        f_curr[18][idx] = e17 - o17;
        return;
    }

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

    f_curr[0][idx] = f_curr[0][idx] - wp_eff * (f_curr[0][idx] - kW[0] * rho * u_sq_term);
    relax_pair_3d<1>(f_curr[1][idx], f_curr[2][idx], rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_3d<3>(f_curr[3][idx], f_curr[4][idx], rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_3d<5>(f_curr[5][idx], f_curr[6][idx], rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_3d<7>(f_curr[7][idx], f_curr[8][idx], rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_3d<9>(f_curr[9][idx], f_curr[10][idx], rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_3d<11>(f_curr[11][idx], f_curr[12][idx], rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_3d<13>(f_curr[13][idx], f_curr[14][idx], rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_3d<15>(f_curr[15][idx], f_curr[16][idx], rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_3d<17>(f_curr[17][idx], f_curr[18][idx], rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void stream_macro_row_3d(
    const PopArrays3D& src_f,
    PopArrays3D& dst_f,
    CpuGrid3D& grid,
    Scalar rho0,
    Scalar u_inlet,
    std::ptrdiff_t z,
    std::ptrdiff_t y,
    int& local_div) noexcept {
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(grid.nz);
    const Scalar* wux = kMovingWall ? grid.wall_ux.data() : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy.data() : nullptr;
    const Scalar* wuz = kMovingWall ? grid.wall_uz.data() : nullptr;

    for (std::ptrdiff_t x = 0; x < nx_s; ++x) {
        const auto idx = static_cast<std::size_t>((z * ny_s + y) * nx_s + x);
        if (grid.mask[idx] != 0) {
            grid.rho[idx] = rho0;
            grid.ux[idx] = Scalar{0};
            grid.uy[idx] = Scalar{0};
            grid.uz[idx] = Scalar{0};
            continue;
        }
        Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18;
        pull_and_bc_3d<kBC, kMovingWall>(
            src_f, grid.mask.data(), wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx,
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);

        dst_f[0][idx] = f0;
        dst_f[1][idx] = f1;
        dst_f[2][idx] = f2;
        dst_f[3][idx] = f3;
        dst_f[4][idx] = f4;
        dst_f[5][idx] = f5;
        dst_f[6][idx] = f6;
        dst_f[7][idx] = f7;
        dst_f[8][idx] = f8;
        dst_f[9][idx] = f9;
        dst_f[10][idx] = f10;
        dst_f[11][idx] = f11;
        dst_f[12][idx] = f12;
        dst_f[13][idx] = f13;
        dst_f[14][idx] = f14;
        dst_f[15][idx] = f15;
        dst_f[16][idx] = f16;
        dst_f[17][idx] = f17;
        dst_f[18][idx] = f18;

        Scalar rho, jx, jy, jz;
        compute_macro_3d(
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
            rho, jx, jy, jz);
        if (!std::isfinite(rho) || rho <= Scalar{0}) {
            grid.rho[idx] = rho;
            grid.ux[idx] = Scalar{0};
            grid.uy[idx] = Scalar{0};
            grid.uz[idx] = Scalar{0};
            local_div = 1;
            continue;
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
            local_div = 1;
        }
    }
}

template <bool kSampleForces, BoundaryCondition kBC, bool kMovingWall>
ForceStats run_grad_driver_3d(
    CpuGrid3D& grid,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const GradCollideParams3D& params,
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride,
    std::size_t& step_count,
    bool& diverged) noexcept {
    const std::size_t n_samples = kSampleForces ? (sample_window / sample_stride) : 0;
    const std::size_t settling = kSampleForces ? (total_steps - n_samples * sample_stride) : 0;
    const std::size_t nx = grid.nx;
    const std::size_t ny = grid.ny;
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const std::size_t n_rows = ny * grid.nz;
    [[maybe_unused]] const bool periodic = (kBC == BoundaryCondition::Periodic);
    const std::size_t n_curved = grid.curved_cells.size();
    const bool has_curved = (n_curved > 0);
    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip ||
         kBC == BoundaryCondition::ChannelNoSlip ||
         kBC == BoundaryCondition::ChannelMovingGround);
    const bool has_custom_outlet = kIsChannel && (outlet != OutletModel::ZouHePressure);
    [[maybe_unused]] const int n_threads =
        choose_omp_threads(grid.num_cells, n_rows, /*is_3d=*/true);

    std::atomic<int> step_diverged{0};
    std::size_t steps_completed = total_steps;
    double sample_fx = 0.0, sample_fy = 0.0, sample_fz = 0.0;
    double fx_mean = 0.0, fy_mean = 0.0, fz_mean = 0.0;
    double fx_m2 = 0.0, fy_m2 = 0.0, fz_m2 = 0.0;
    std::size_t sample_k = 0;

    auto record_welford = [&]() noexcept {
        if (!std::isfinite(sample_fx) || !std::isfinite(sample_fy) || !std::isfinite(sample_fz)) {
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
        const double dz = sample_fz - fz_mean;
        fz_mean += dz * inv_k;
        fz_m2 += dz * (sample_fz - fz_mean);
    };

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
    {
        std::size_t next_sample = settling + sample_stride;
        for (std::size_t s = 1; s <= total_steps; ++s) {
            PopArrays3D& src_f = (((s - 1) & 1U) == 0U) ? grid.f_curr : grid.f_next;
            PopArrays3D& dst_f = (((s - 1) & 1U) == 0U) ? grid.f_next : grid.f_curr;

            // Stage 1: race-free gradient collision reading time-(s-1) velocity field.
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::size_t r = 0; r < n_rows; ++r) {
                const auto z = static_cast<std::ptrdiff_t>(r / ny);
                const auto y = static_cast<std::ptrdiff_t>(r - static_cast<std::size_t>(z) * ny);
                const std::size_t row = r * nx;
                for (std::ptrdiff_t x = 0; x < nx_s; ++x) {
                    const std::size_t idx = row + static_cast<std::size_t>(x);
                    if (grid.mask[idx] == 0) {
                        grad_collide_cell_3d<kBC, kMovingWall>(
                            src_f, grid, x, y, z, idx, u_inlet, params);
                    }
                }
            }

            // Stage 2: stream + BCs + sparse Bouzidi + sparse east outlet -> pre-collision dst_f + macro.
            int local_div = 0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (std::size_t r = 0; r < n_rows; ++r) {
                const auto z = static_cast<std::ptrdiff_t>(r / ny);
                const auto y = static_cast<std::ptrdiff_t>(r - static_cast<std::size_t>(z) * ny);
                stream_macro_row_3d<kBC, kMovingWall>(
                    src_f, dst_f, grid, rho0, u_inlet, z, y, local_div);
            }
            if (has_curved) {
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static) nowait
#endif
                for (std::size_t m = 0; m < n_curved; ++m) {
                    curved_epilogue_cell_3d<kBC, kMovingWall>(
                        src_f, dst_f, grid, m, rho0, u_inlet, local_div);
                }
            }
            if (has_custom_outlet) {
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static) nowait
#endif
                for (std::size_t r = 0; r < n_rows; ++r) {
                    const auto z = static_cast<std::ptrdiff_t>(r / ny);
                    const auto y = static_cast<std::ptrdiff_t>(r - static_cast<std::size_t>(z) * ny);
                    east_outlet_epilogue_cell_3d<kBC, kMovingWall>(
                        src_f, dst_f, grid, z, y, rho0, u_inlet, outlet, outlet_sigma, local_div);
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
                        sample_fz = 0.0;
                    }
                    double lfx = 0.0, lfy = 0.0, lfz = 0.0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                    for (std::size_t r = 0; r < n_rows; ++r) {
                        const auto z = static_cast<std::ptrdiff_t>(r / ny);
                        const auto y = static_cast<std::ptrdiff_t>(r - static_cast<std::size_t>(z) * ny);
                        accumulate_row_force_3d<kMovingWall, /*kFromPostCollision=*/false>(
                            dst_f, grid, periodic, rho0, z, y, lfx, lfy, lfz);
                    }
                    if (has_curved) {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                        for (std::size_t m = 0; m < n_curved; ++m) {
                            accumulate_curved_force_delta_3d<kMovingWall, /*kFromPostCollision=*/false>(
                                dst_f, grid, m, periodic, rho0, lfx, lfy, lfz);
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
#pragma omp atomic
#endif
                    sample_fz += lfz;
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
        const double fz_rms = std::sqrt(std::max(0.0, fz_m2 * inv_n));
        if (!std::isfinite(fx_mean) || !std::isfinite(fy_mean) || !std::isfinite(fz_mean) ||
            !std::isfinite(fx_rms) || !std::isfinite(fy_rms) || !std::isfinite(fz_rms)) {
            diverged = true;
            return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
        }
        return ForceStats{fx_mean, fy_mean, fz_mean, fx_rms, fy_rms, fz_rms, n_samples, false};
    }
}

template <bool kSampleForces, bool kMovingWall>
ForceStats dispatch_grad_bc_3d(
    CpuGrid3D& grid, BoundaryCondition bc, Scalar rho0, Scalar u_inlet,
    OutletModel outlet, Scalar outlet_sigma, const GradCollideParams3D& params,
    std::size_t total_steps, std::size_t sample_window, std::size_t sample_stride,
    std::size_t& step_count, bool& diverged) noexcept {
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            return run_grad_driver_3d<kSampleForces, BoundaryCondition::ChannelFreeSlip, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
        case BoundaryCondition::ChannelNoSlip:
            return run_grad_driver_3d<kSampleForces, BoundaryCondition::ChannelNoSlip, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
        case BoundaryCondition::Periodic:
            return run_grad_driver_3d<kSampleForces, BoundaryCondition::Periodic, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
        case BoundaryCondition::ClosedBox:
            return run_grad_driver_3d<kSampleForces, BoundaryCondition::ClosedBox, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
        case BoundaryCondition::ChannelMovingGround:
            return run_grad_driver_3d<kSampleForces, BoundaryCondition::ChannelMovingGround, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
    }
    return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
}

} // namespace

void run_grad_steps_3d(
    CpuGrid3D& grid, BoundaryCondition boundary, bool has_wall_velocity,
    Scalar rho0, Scalar u_inlet, OutletModel outlet, Scalar outlet_sigma,
    const GradCollideParams3D& params, std::size_t n_steps,
    std::size_t& step_count, bool& diverged) noexcept {
    if (has_wall_velocity) {
        (void)dispatch_grad_bc_3d<false, true>(
            grid, boundary, rho0, u_inlet, outlet, outlet_sigma, params, n_steps, 0, 1,
            step_count, diverged);
    } else {
        (void)dispatch_grad_bc_3d<false, false>(
            grid, boundary, rho0, u_inlet, outlet, outlet_sigma, params, n_steps, 0, 1,
            step_count, diverged);
    }
}

ForceStats run_grad_step_and_sample_3d(
    CpuGrid3D& grid, BoundaryCondition boundary, bool has_wall_velocity,
    Scalar rho0, Scalar u_inlet, OutletModel outlet, Scalar outlet_sigma,
    const GradCollideParams3D& params, std::size_t total_steps,
    std::size_t sample_window, std::size_t sample_stride,
    std::size_t& step_count, bool& diverged) noexcept {
    if (has_wall_velocity) {
        return dispatch_grad_bc_3d<true, true>(
            grid, boundary, rho0, u_inlet, outlet, outlet_sigma, params,
            total_steps, sample_window, sample_stride, step_count, diverged);
    }
    return dispatch_grad_bc_3d<true, false>(
        grid, boundary, rho0, u_inlet, outlet, outlet_sigma, params,
        total_steps, sample_window, sample_stride, step_count, diverged);
}

} // namespace aero_rl::cpu::d3q19
