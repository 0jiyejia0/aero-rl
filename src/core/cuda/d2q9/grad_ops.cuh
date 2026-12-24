#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/d2q9/device_ops.cuh"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda {

enum class GradMode2D : std::uint8_t {
    TrtBgkVreman,
    RrVreman,
    Hrr,
};

enum class NbKind : std::uint8_t { Fluid, Wall, FreeSlip, Open };

// 2nd-order half-step Lagrange derivative next to known-velocity walls (located at +-0.5).
__device__ inline Scalar deriv_1d_wall_dev(
    Scalar u_c, NbKind km, Scalar um, NbKind kp, Scalar up, bool is_normal) {
    if (is_normal) {
        if (km == NbKind::FreeSlip) { km = NbKind::Wall; um = 0.0f; }
        if (kp == NbKind::FreeSlip) { kp = NbKind::Wall; up = 0.0f; }
    }
    if (km == NbKind::Fluid && kp == NbKind::Fluid) {
        return 0.5f * (up - um);
    }
    if (km == NbKind::Wall && kp == NbKind::Fluid) {
        return (1.0f / 3.0f) * up + u_c - (4.0f / 3.0f) * um;
    }
    if (km == NbKind::Fluid && kp == NbKind::Wall) {
        return (4.0f / 3.0f) * up - u_c - (1.0f / 3.0f) * um;
    }
    if (km == NbKind::Wall && kp == NbKind::Wall) {
        return up - um;
    }
    if (km == NbKind::FreeSlip && kp == NbKind::Fluid) {
        return 0.5f * (up - u_c);
    }
    if (km == NbKind::Fluid && kp == NbKind::FreeSlip) {
        return 0.5f * (u_c - um);
    }
    if (km == NbKind::FreeSlip && kp == NbKind::Wall) {
        return (4.0f / 3.0f) * (up - u_c);
    }
    if (km == NbKind::Wall && kp == NbKind::FreeSlip) {
        return (4.0f / 3.0f) * (u_c - um);
    }
    if (km == NbKind::Open && kp == NbKind::Fluid) {
        return up - u_c;
    }
    if (km == NbKind::Fluid && kp == NbKind::Open) {
        return u_c - um;
    }
    if (km == NbKind::Wall && kp == NbKind::Open) {
        return 2.0f * (u_c - um);
    }
    if (km == NbKind::Open && kp == NbKind::Wall) {
        return 2.0f * (up - u_c);
    }
    return 0.0f;
}

template <BoundaryCondition kBC>
__device__ inline void compute_vel_grad_2d_dev(
    const Scalar* __restrict__ ux,
    const Scalar* __restrict__ uy,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    Scalar u_inlet,
    int nx,
    int ny,
    int x,
    int y,
    std::size_t idx,
    Scalar& a11, Scalar& a12,
    Scalar& a21, Scalar& a22) {
    constexpr bool kPeriodic = (kBC == BoundaryCondition::Periodic);
    const Scalar ux_c = ux[idx];
    const Scalar uy_c = uy[idx];
    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(nx);

    auto read_nb = [&](std::size_t nb, NbKind& kind, Scalar& vx, Scalar& vy) {
        if (mask[nb] == 0) {
            kind = NbKind::Fluid;
            vx = ux[nb];
            vy = uy[nb];
        } else {
            kind = NbKind::Wall;
            vx = (wall_ux != nullptr) ? wall_ux[nb] : 0.0f;
            vy = (wall_uy != nullptr) ? wall_uy[nb] : 0.0f;
        }
    };

    // Axis x
    {
        NbKind km = NbKind::Open;
        NbKind kp = NbKind::Open;
        Scalar umx = 0.0f, umy = 0.0f;
        Scalar upx = 0.0f, upy = 0.0f;
        if (x > 0 || kPeriodic) {
            const int xm = (x > 0) ? (x - 1) : (nx - 1);
            read_nb(row + static_cast<std::size_t>(xm), km, umx, umy);
        } else if constexpr (kBC == BoundaryCondition::ClosedBox) {
            km = NbKind::Wall;
        }
        if (x + 1 < nx || kPeriodic) {
            const int xp = (x + 1 < nx) ? (x + 1) : 0;
            read_nb(row + static_cast<std::size_t>(xp), kp, upx, upy);
        } else if constexpr (kBC == BoundaryCondition::ClosedBox) {
            kp = NbKind::Wall;
        }
        a11 = deriv_1d_wall_dev(ux_c, km, umx, kp, upx, /*is_normal=*/true);
        a12 = deriv_1d_wall_dev(uy_c, km, umy, kp, upy, /*is_normal=*/false);
    }

    // Axis y
    {
        NbKind km = NbKind::Wall;
        NbKind kp = NbKind::Wall;
        Scalar umx = 0.0f, umy = 0.0f;
        Scalar upx = 0.0f, upy = 0.0f;
        if (y > 0 || kPeriodic) {
            const int ym = (y > 0) ? (y - 1) : (ny - 1);
            const std::size_t im =
                static_cast<std::size_t>(ym) * static_cast<std::size_t>(nx) +
                static_cast<std::size_t>(x);
            read_nb(im, km, umx, umy);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip) {
            km = NbKind::FreeSlip;
        } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround) {
            km = NbKind::Wall;
            umx = u_inlet;
        }
        if (y + 1 < ny || kPeriodic) {
            const int yp = (y + 1 < ny) ? (y + 1) : 0;
            const std::size_t ip =
                static_cast<std::size_t>(yp) * static_cast<std::size_t>(nx) +
                static_cast<std::size_t>(x);
            read_nb(ip, kp, upx, upy);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip ||
                             kBC == BoundaryCondition::ChannelMovingGround) {
            kp = NbKind::FreeSlip;
        }
        a21 = deriv_1d_wall_dev(ux_c, km, umx, kp, upx, /*is_normal=*/false);
        a22 = deriv_1d_wall_dev(uy_c, km, umy, kp, upy, /*is_normal=*/true);
    }
}

// Shared 2D in-place velocity-gradient collision (Vreman SGS and/or HRR) for single & batched CUDA.
template <BoundaryCondition kBC, GradMode2D kMode>
__device__ inline void grad_collide_cell_2d_dev(
    Scalar* __restrict__ f_curr,
    const Scalar* __restrict__ rho_arr,
    const Scalar* __restrict__ ux_arr,
    const Scalar* __restrict__ uy_arr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    Scalar u_inlet,
    int nx,
    int ny,
    std::size_t n,
    int x,
    int y,
    std::size_t idx,
    const GradCollideParams& p) {
    Scalar a11, a12, a21, a22;
    compute_vel_grad_2d_dev<kBC>(
        ux_arr, uy_arr, mask, wall_ux, wall_uy, u_inlet, nx, ny, x, y, idx, a11, a12, a21, a22);

    Scalar delta_tau = 0.0f;
    if (p.use_vreman) {
        const Scalar alpha_sq = a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22;
        const Scalar det = a11 * a22 - a12 * a21;
        const Scalar b_beta = det * det;
        if (alpha_sq > 1e-20f && b_beta > 0.0f) {
            delta_tau = 3.0f * p.vreman_cv * sqrtf(b_beta / alpha_sq);
        }
    }

    const Scalar rho = rho_arr[idx];
    const Scalar ux = ux_arr[idx];
    const Scalar uy = uy_arr[idx];
    const Scalar u_sq_term = 1.0f - 1.5f * (ux * ux + uy * uy);

    Scalar f0 = f_curr[idx];
    Scalar f1 = f_curr[1 * n + idx];
    Scalar f2 = f_curr[2 * n + idx];
    Scalar f3 = f_curr[3 * n + idx];
    Scalar f4 = f_curr[4 * n + idx];
    Scalar f5 = f_curr[5 * n + idx];
    Scalar f6 = f_curr[6 * n + idx];
    Scalar f7 = f_curr[7 * n + idx];
    Scalar f8 = f_curr[8 * n + idx];

    if constexpr (kMode == GradMode2D::RrVreman || kMode == GradMode2D::Hrr) {
        const Scalar w1_rho = kW[1] * rho;
        const Scalar w5_rho = kW[5] * rho;
        const Scalar cu5 = ux + uy;
        const Scalar cu6 = -ux + uy;

        const Scalar fp0 = 0.5f * (f1 + f3) - w1_rho * (u_sq_term + 4.5f * ux * ux);
        const Scalar fp1 = 0.5f * (f2 + f4) - w1_rho * (u_sq_term + 4.5f * uy * uy);
        const Scalar fp2 = 0.5f * (f5 + f7) - w5_rho * (u_sq_term + 4.5f * cu5 * cu5);
        const Scalar fp3 = 0.5f * (f6 + f8) - w5_rho * (u_sq_term + 4.5f * cu6 * cu6);

        Scalar pi_xx = 2.0f * (fp0 + fp2 + fp3);
        Scalar pi_yy = 2.0f * (fp1 + fp2 + fp3);
        Scalar pi_xy = 2.0f * (fp2 - fp3);

        if constexpr (kMode == GradMode2D::Hrr) {
            if (!p.use_vreman && p.smag_coeff > 0.0f) {
                const Scalar q_neq = sqrtf(pi_xx * pi_xx + pi_yy * pi_yy + 2.0f * pi_xy * pi_xy);
                const Scalar inv_rho = (rho > 0.0f) ? (1.0f / rho) : 0.0f;
                const Scalar smag_term = p.smag_coeff * q_neq * inv_rho;
                const Scalar root = sqrtf(p.tau0 * p.tau0 + smag_term);
                delta_tau = smag_term / (2.0f * (p.tau0 + root));
            }
        }
        if (p.sponge_strength > 0.0f && x >= p.sponge_x0) {
            const Scalar s = static_cast<Scalar>(x - p.sponge_x0) * p.sponge_inv_w;
            delta_tau += p.sponge_strength * s * s;
        }
        const Scalar tau_eff = p.tau0 + delta_tau;
        const Scalar omega_eff = (delta_tau > 0.0f) ? (1.0f / tau_eff) : p.wp;
        const Scalar one_m_w = 1.0f - omega_eff;

        if constexpr (kMode == GradMode2D::Hrr) {
            const Scalar fd_scale = -(2.0f / 3.0f) * rho * tau_eff;
            const Scalar s_xy = 0.5f * (a12 + a21);
            const Scalar sig = p.hrr_sigma;
            const Scalar one_m_sig = 1.0f - sig;
            pi_xx = sig * pi_xx + one_m_sig * (fd_scale * a11);
            pi_yy = sig * pi_yy + one_m_sig * (fd_scale * a22);
            pi_xy = sig * pi_xy + one_m_sig * (fd_scale * s_xy);
        }

        const Scalar a_xx = rho * ux * ux + one_m_w * pi_xx;
        const Scalar a_yy = rho * uy * uy + one_m_w * pi_yy;
        const Scalar a_xy = rho * ux * uy + one_m_w * pi_xy;
        const Scalar b_xxy = rho * ux * ux * uy + one_m_w * (2.0f * ux * pi_xy + uy * pi_xx);
        const Scalar b_xyy = rho * ux * uy * uy + one_m_w * (2.0f * uy * pi_xy + ux * pi_yy);

        const Scalar a_sum = a_xx + a_yy;
        const Scalar base = rho - 1.5f * a_sum;
        f0 = kW[0] * base;

        const Scalar e1 = kW[1] * (base + 4.5f * a_xx);
        const Scalar o1 = (3.0f * kW[1]) * rho * ux - 0.5f * b_xyy;
        f1 = e1 + o1;
        f3 = e1 - o1;

        const Scalar e2 = kW[2] * (base + 4.5f * a_yy);
        const Scalar o2 = (3.0f * kW[2]) * rho * uy - 0.5f * b_xxy;
        f2 = e2 + o2;
        f4 = e2 - o2;

        const Scalar e5 = kW[5] * (base + 4.5f * a_sum + 9.0f * a_xy);
        const Scalar o5 = (3.0f * kW[5]) * rho * cu5 + 0.25f * (b_xyy + b_xxy);
        f5 = e5 + o5;
        f7 = e5 - o5;

        const Scalar e6 = kW[6] * (base + 4.5f * a_sum - 9.0f * a_xy);
        const Scalar o6 = (3.0f * kW[6]) * rho * cu6 + 0.25f * (-b_xyy + b_xxy);
        f6 = e6 + o6;
        f8 = e6 - o6;
    } else {
        if (p.sponge_strength > 0.0f && x >= p.sponge_x0) {
            const Scalar s = static_cast<Scalar>(x - p.sponge_x0) * p.sponge_inv_w;
            delta_tau += p.sponge_strength * s * s;
        }
        const Scalar wp_eff = (delta_tau > 0.0f) ? (1.0f / (p.tau0 + delta_tau)) : p.wp;
        const Scalar wm_eff = p.is_trt
            ? ((delta_tau > 0.0f)
                   ? (1.0f / (p.trt_magic / (p.three_nu + delta_tau) + 0.5f))
                   : p.wm)
            : wp_eff;

        f0 = f0 - wp_eff * (f0 - kW[0] * rho * u_sq_term);
        relax_pair_2d<1>(f1, f3, rho, ux, uy, u_sq_term, wp_eff, wm_eff);
        relax_pair_2d<2>(f2, f4, rho, ux, uy, u_sq_term, wp_eff, wm_eff);
        relax_pair_2d<5>(f5, f7, rho, ux, uy, u_sq_term, wp_eff, wm_eff);
        relax_pair_2d<6>(f6, f8, rho, ux, uy, u_sq_term, wp_eff, wm_eff);
    }

    f_curr[idx] = f0;
    f_curr[1 * n + idx] = f1;
    f_curr[2 * n + idx] = f2;
    f_curr[3 * n + idx] = f3;
    f_curr[4 * n + idx] = f4;
    f_curr[5 * n + idx] = f5;
    f_curr[6 * n + idx] = f6;
    f_curr[7 * n + idx] = f7;
    f_curr[8 * n + idx] = f8;
}

} // namespace aero_rl::cuda
