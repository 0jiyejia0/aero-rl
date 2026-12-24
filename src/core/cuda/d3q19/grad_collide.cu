#include "core/cuda/d3q19/kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d3q19/device_ops.cuh"

namespace aero_rl::cuda::d3q19 {

namespace {

enum class GradMode3D : std::uint8_t {
    TrtBgkVreman,
    RrVreman,
    Hrr,
};

enum class NbKind : std::uint8_t { Fluid, Wall, FreeSlip, Open };

// 2nd-order half-step Lagrange derivative next to known-velocity walls (located at +-0.5).
__device__ inline Scalar deriv_1d_wall_3d_dev(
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

// Compute wall-aware 3D velocity gradients and immediately reduce them to Vreman delta_tau
// and (for HRR) symmetric strain-rate S_ab so all 9 gradient registers die before loading f_curr.
template <BoundaryCondition kBC, bool kNeedStrain>
__device__ inline void compute_vreman_and_strain_3d(
    const Scalar* __restrict__ ux,
    const Scalar* __restrict__ uy,
    const Scalar* __restrict__ uz,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ wall_uz,
    Scalar u_inlet,
    int nx,
    int ny,
    int nz,
    int x,
    int y,
    int z,
    std::size_t idx,
    bool use_vreman,
    Scalar vreman_cv,
    Scalar& delta_tau_out,
    Scalar& s_xx, Scalar& s_yy, Scalar& s_zz,
    Scalar& s_xy, Scalar& s_xz, Scalar& s_yz) {
    constexpr bool kPeriodic = (kBC == BoundaryCondition::Periodic);
    const Scalar ux_c = ux[idx];
    const Scalar uy_c = uy[idx];
    const Scalar uz_c = uz[idx];
    const std::size_t plane = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t z_plane = static_cast<std::size_t>(z) * plane;
    const std::size_t row_base = z_plane + static_cast<std::size_t>(y) * static_cast<std::size_t>(nx);

    auto read_nb = [&](std::size_t nb, NbKind& kind, Scalar& vx, Scalar& vy, Scalar& vz) {
        if (mask[nb] == 0) {
            kind = NbKind::Fluid;
            vx = ux[nb];
            vy = uy[nb];
            vz = uz[nb];
        } else {
            kind = NbKind::Wall;
            vx = (wall_ux != nullptr) ? wall_ux[nb] : 0.0f;
            vy = (wall_uy != nullptr) ? wall_uy[nb] : 0.0f;
            vz = (wall_uz != nullptr) ? wall_uz[nb] : 0.0f;
        }
    };

    Scalar a11, a12, a13;
    {
        NbKind km = NbKind::Open;
        NbKind kp = NbKind::Open;
        Scalar umx = 0.0f, umy = 0.0f, umz = 0.0f;
        Scalar upx = 0.0f, upy = 0.0f, upz = 0.0f;
        if (x > 0 || kPeriodic) {
            const int xm = (x > 0) ? (x - 1) : (nx - 1);
            read_nb(row_base + static_cast<std::size_t>(xm), km, umx, umy, umz);
        } else if constexpr (kBC == BoundaryCondition::ClosedBox) {
            km = NbKind::Wall;
        }
        if (x + 1 < nx || kPeriodic) {
            const int xp = (x + 1 < nx) ? (x + 1) : 0;
            read_nb(row_base + static_cast<std::size_t>(xp), kp, upx, upy, upz);
        } else if constexpr (kBC == BoundaryCondition::ClosedBox) {
            kp = NbKind::Wall;
        }
        a11 = deriv_1d_wall_3d_dev(ux_c, km, umx, kp, upx, /*is_normal=*/true);
        a12 = deriv_1d_wall_3d_dev(uy_c, km, umy, kp, upy, /*is_normal=*/false);
        a13 = deriv_1d_wall_3d_dev(uz_c, km, umz, kp, upz, /*is_normal=*/false);
    }

    Scalar a21, a22, a23;
    {
        NbKind km = NbKind::Wall;
        NbKind kp = NbKind::Wall;
        Scalar umx = 0.0f, umy = 0.0f, umz = 0.0f;
        Scalar upx = 0.0f, upy = 0.0f, upz = 0.0f;
        const std::size_t zx_off = z_plane + static_cast<std::size_t>(x);
        if (y > 0 || kPeriodic) {
            const int ym = (y > 0) ? (y - 1) : (ny - 1);
            read_nb(zx_off + static_cast<std::size_t>(ym) * static_cast<std::size_t>(nx),
                    km, umx, umy, umz);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip) {
            km = NbKind::FreeSlip;
        } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround) {
            km = NbKind::Wall;
            umx = u_inlet;
        }
        if (y + 1 < ny || kPeriodic) {
            const int yp = (y + 1 < ny) ? (y + 1) : 0;
            read_nb(zx_off + static_cast<std::size_t>(yp) * static_cast<std::size_t>(nx),
                    kp, upx, upy, upz);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip ||
                             kBC == BoundaryCondition::ChannelMovingGround) {
            kp = NbKind::FreeSlip;
        }
        a21 = deriv_1d_wall_3d_dev(ux_c, km, umx, kp, upx, /*is_normal=*/false);
        a22 = deriv_1d_wall_3d_dev(uy_c, km, umy, kp, upy, /*is_normal=*/true);
        a23 = deriv_1d_wall_3d_dev(uz_c, km, umz, kp, upz, /*is_normal=*/false);
    }

    Scalar a31, a32, a33;
    {
        NbKind km = NbKind::Wall;
        NbKind kp = NbKind::Wall;
        Scalar umx = 0.0f, umy = 0.0f, umz = 0.0f;
        Scalar upx = 0.0f, upy = 0.0f, upz = 0.0f;
        const std::size_t xy_off =
            static_cast<std::size_t>(y) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(x);
        if (z > 0 || kPeriodic) {
            const int zm = (z > 0) ? (z - 1) : (nz - 1);
            read_nb(static_cast<std::size_t>(zm) * plane + xy_off, km, umx, umy, umz);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip ||
                             kBC == BoundaryCondition::ChannelMovingGround) {
            km = NbKind::FreeSlip;
        }
        if (z + 1 < nz || kPeriodic) {
            const int zp = (z + 1 < nz) ? (z + 1) : 0;
            read_nb(static_cast<std::size_t>(zp) * plane + xy_off, kp, upx, upy, upz);
        } else if constexpr (kBC == BoundaryCondition::ChannelFreeSlip ||
                             kBC == BoundaryCondition::ChannelMovingGround) {
            kp = NbKind::FreeSlip;
        }
        a31 = deriv_1d_wall_3d_dev(ux_c, km, umx, kp, upx, /*is_normal=*/false);
        a32 = deriv_1d_wall_3d_dev(uy_c, km, umy, kp, upy, /*is_normal=*/false);
        a33 = deriv_1d_wall_3d_dev(uz_c, km, umz, kp, upz, /*is_normal=*/true);
    }

    delta_tau_out = 0.0f;
    if (use_vreman) {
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
        if (alpha_sq > 1e-20f && b_beta > 0.0f) {
            delta_tau_out = 3.0f * vreman_cv * sqrtf(b_beta / alpha_sq);
        }
    }

    if constexpr (kNeedStrain) {
        s_xx = a11;
        s_yy = a22;
        s_zz = a33;
        s_xy = 0.5f * (a12 + a21);
        s_xz = 0.5f * (a13 + a31);
        s_yz = 0.5f * (a23 + a32);
    }
}

template <int kDir>
__device__ inline void relax_pair_inplace_3d(
    Scalar* __restrict__ f_curr,
    std::size_t n,
    std::size_t idx,
    Scalar rho,
    Scalar ux,
    Scalar uy,
    Scalar uz,
    Scalar u_sq_term,
    Scalar wp,
    Scalar wm) {
    Scalar fi = f_curr[static_cast<std::size_t>(kDir) * n + idx];
    Scalar fo = f_curr[static_cast<std::size_t>(kDir + 1) * n + idx];
    relax_pair_3d<kDir>(fi, fo, rho, ux, uy, uz, u_sq_term, wp, wm);
    f_curr[static_cast<std::size_t>(kDir) * n + idx] = fi;
    f_curr[static_cast<std::size_t>(kDir + 1) * n + idx] = fo;
}

template <int kDir>
__device__ inline void accum_stress_mem_pair_3d(
    const Scalar* __restrict__ f_curr,
    std::size_t n,
    std::size_t idx,
    Scalar rho,
    Scalar ux,
    Scalar uy,
    Scalar uz,
    Scalar u_sq_term,
    Scalar& pi_xx, Scalar& pi_yy, Scalar& pi_zz,
    Scalar& pi_xy, Scalar& pi_xz, Scalar& pi_yz) {
    const Scalar fi = f_curr[static_cast<std::size_t>(kDir) * n + idx];
    const Scalar fo = f_curr[static_cast<std::size_t>(kDir + 1) * n + idx];
    accum_stress_pair_3d<kDir>(
        fi, fo, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
}

// Low-register pair-wise 3D Vreman/HRR collision kernel (0 bytes stack frame / 0 local spill).
template <BoundaryCondition kBC, GradMode3D kMode>
__global__ void grad_collide_3d_kernel(
    Scalar* __restrict__ f_curr,
    const Scalar* __restrict__ rho_arr,
    const Scalar* __restrict__ ux_arr,
    const Scalar* __restrict__ uy_arr,
    const Scalar* __restrict__ uz_arr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ wall_uz,
    Scalar u_inlet,
    int nx,
    int ny,
    int nz,
    GradCollideParams3D p) {
    const std::size_t plane = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t n = plane * static_cast<std::size_t>(nz);
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n || mask[idx] != 0) {
        return;
    }

    const int z = static_cast<int>(idx / plane);
    const int rem = static_cast<int>(idx - static_cast<std::size_t>(z) * plane);
    const int y = rem / nx;
    const int x = rem - y * nx;

    Scalar delta_tau = 0.0f;
    Scalar s_xx = 0.0f, s_yy = 0.0f, s_zz = 0.0f;
    Scalar s_xy = 0.0f, s_xz = 0.0f, s_yz = 0.0f;
    compute_vreman_and_strain_3d<kBC, kMode == GradMode3D::Hrr>(
        ux_arr, uy_arr, uz_arr, mask, wall_ux, wall_uy, wall_uz, u_inlet,
        nx, ny, nz, x, y, z, idx,
        p.use_vreman, p.vreman_cv, delta_tau, s_xx, s_yy, s_zz, s_xy, s_xz, s_yz);

    const Scalar rho = rho_arr[idx];
    const Scalar ux = ux_arr[idx];
    const Scalar uy = uy_arr[idx];
    const Scalar uz = uz_arr[idx];
    const Scalar u_sq_term = 1.0f - 1.5f * (ux * ux + uy * uy + uz * uz);

    if constexpr (kMode == GradMode3D::RrVreman || kMode == GradMode3D::Hrr) {
        // Pair-by-pair stress accumulation keeps live population registers at <= 2.
        Scalar pi_xx = 0.0f, pi_yy = 0.0f, pi_zz = 0.0f;
        Scalar pi_xy = 0.0f, pi_xz = 0.0f, pi_yz = 0.0f;
        accum_stress_mem_pair_3d<1>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_mem_pair_3d<3>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_mem_pair_3d<5>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_mem_pair_3d<7>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_mem_pair_3d<9>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_mem_pair_3d<11>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_mem_pair_3d<13>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_mem_pair_3d<15>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);
        accum_stress_mem_pair_3d<17>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz);

        if constexpr (kMode == GradMode3D::Hrr) {
            if (!p.use_vreman && p.smag_coeff > 0.0f) {
                const Scalar q_neq = sqrtf(
                    pi_xx * pi_xx + pi_yy * pi_yy + pi_zz * pi_zz +
                    2.0f * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz));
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

        if constexpr (kMode == GradMode3D::Hrr) {
            const Scalar fd_scale = -(2.0f / 3.0f) * rho * tau_eff;
            const Scalar sig = p.hrr_sigma;
            const Scalar one_m_sig = 1.0f - sig;
            pi_xx = sig * pi_xx + one_m_sig * (fd_scale * s_xx);
            pi_yy = sig * pi_yy + one_m_sig * (fd_scale * s_yy);
            pi_zz = sig * pi_zz + one_m_sig * (fd_scale * s_zz);
            pi_xy = sig * pi_xy + one_m_sig * (fd_scale * s_xy);
            pi_xz = sig * pi_xz + one_m_sig * (fd_scale * s_xz);
            pi_yz = sig * pi_yz + one_m_sig * (fd_scale * s_yz);
        }

        const Scalar a_xx = rho * ux * ux + one_m_w * pi_xx;
        const Scalar a_yy = rho * uy * uy + one_m_w * pi_yy;
        const Scalar a_zz = rho * uz * uz + one_m_w * pi_zz;
        const Scalar a_xy = rho * ux * uy + one_m_w * pi_xy;
        const Scalar a_xz = rho * ux * uz + one_m_w * pi_xz;
        const Scalar a_yz = rho * uy * uz + one_m_w * pi_yz;

        const Scalar b_xxy = rho * ux * ux * uy + one_m_w * (2.0f * ux * pi_xy + uy * pi_xx);
        const Scalar b_xyy = rho * ux * uy * uy + one_m_w * (2.0f * uy * pi_xy + ux * pi_yy);
        const Scalar b_xxz = rho * ux * ux * uz + one_m_w * (2.0f * ux * pi_xz + uz * pi_xx);
        const Scalar b_xzz = rho * ux * uz * uz + one_m_w * (2.0f * uz * pi_xz + ux * pi_zz);
        const Scalar b_yyz = rho * uy * uy * uz + one_m_w * (2.0f * uy * pi_yz + uz * pi_yy);
        const Scalar b_yzz = rho * uy * uz * uz + one_m_w * (2.0f * uz * pi_yz + uy * pi_zz);

        const Scalar base = rho - 1.5f * (a_xx + a_yy + a_zz);
        constexpr Scalar kWf = kW[1];
        constexpr Scalar kWe = kW[7];
        const Scalar c3f_rho = (3.0f * kWf) * rho;
        const Scalar c3e_rho = (3.0f * kWe) * rho;

        // Write pair-by-pair directly to f_curr so output populations never accumulate in registers.
        f_curr[idx] = kW[0] * base;
        {
            const Scalar e1 = kWf * (base + 4.5f * a_xx);
            const Scalar o1 = c3f_rho * ux - 0.5f * (b_xyy + b_xzz);
            f_curr[1 * n + idx] = e1 + o1;
            f_curr[2 * n + idx] = e1 - o1;
        }
        {
            const Scalar e3 = kWf * (base + 4.5f * a_yy);
            const Scalar o3 = c3f_rho * uy - 0.5f * (b_xxy + b_yzz);
            f_curr[3 * n + idx] = e3 + o3;
            f_curr[4 * n + idx] = e3 - o3;
        }
        {
            const Scalar e5 = kWf * (base + 4.5f * a_zz);
            const Scalar o5 = c3f_rho * uz - 0.5f * (b_xxz + b_yyz);
            f_curr[5 * n + idx] = e5 + o5;
            f_curr[6 * n + idx] = e5 - o5;
        }
        {
            const Scalar base_xy = base + 4.5f * (a_xx + a_yy);
            const Scalar e7 = kWe * (base_xy + 9.0f * a_xy);
            const Scalar o7 = c3e_rho * (ux + uy) + 0.25f * (b_xyy + b_xxy);
            f_curr[7 * n + idx] = e7 + o7;
            f_curr[8 * n + idx] = e7 - o7;

            const Scalar e9 = kWe * (base_xy - 9.0f * a_xy);
            const Scalar o9 = c3e_rho * (ux - uy) + 0.25f * (b_xyy - b_xxy);
            f_curr[9 * n + idx] = e9 + o9;
            f_curr[10 * n + idx] = e9 - o9;
        }
        {
            const Scalar base_xz = base + 4.5f * (a_xx + a_zz);
            const Scalar e11 = kWe * (base_xz + 9.0f * a_xz);
            const Scalar o11 = c3e_rho * (ux + uz) + 0.25f * (b_xzz + b_xxz);
            f_curr[11 * n + idx] = e11 + o11;
            f_curr[12 * n + idx] = e11 - o11;

            const Scalar e13 = kWe * (base_xz - 9.0f * a_xz);
            const Scalar o13 = c3e_rho * (ux - uz) + 0.25f * (b_xzz - b_xxz);
            f_curr[13 * n + idx] = e13 + o13;
            f_curr[14 * n + idx] = e13 - o13;
        }
        {
            const Scalar base_yz = base + 4.5f * (a_yy + a_zz);
            const Scalar e15 = kWe * (base_yz + 9.0f * a_yz);
            const Scalar o15 = c3e_rho * (uy + uz) + 0.25f * (b_yzz + b_yyz);
            f_curr[15 * n + idx] = e15 + o15;
            f_curr[16 * n + idx] = e15 - o15;

            const Scalar e17 = kWe * (base_yz - 9.0f * a_yz);
            const Scalar o17 = c3e_rho * (uy - uz) + 0.25f * (b_yzz - b_yyz);
            f_curr[17 * n + idx] = e17 + o17;
            f_curr[18 * n + idx] = e17 - o17;
        }
        return;
    }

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

    const Scalar f0 = f_curr[idx];
    f_curr[idx] = f0 - wp_eff * (f0 - kW[0] * rho * u_sq_term);
    relax_pair_inplace_3d<1>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_inplace_3d<3>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_inplace_3d<5>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_inplace_3d<7>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_inplace_3d<9>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_inplace_3d<11>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_inplace_3d<13>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_inplace_3d<15>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
    relax_pair_inplace_3d<17>(f_curr, n, idx, rho, ux, uy, uz, u_sq_term, wp_eff, wm_eff);
}

template <BoundaryCondition kBC>
void dispatch_grad_mode_3d(
    const CudaBuffers3D& buf,
    bool has_wall_velocity,
    Scalar u_inlet,
    const GradCollideParams3D& params) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const int nz = static_cast<int>(buf.nz);
    const Scalar* wux = has_wall_velocity ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = has_wall_velocity ? buf.d_wall_uy : nullptr;
    const Scalar* wuz = has_wall_velocity ? buf.d_wall_uz : nullptr;
    if (params.collision == CollisionModel::HRR) {
        grad_collide_3d_kernel<kBC, GradMode3D::Hrr>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz, buf.d_mask,
                wux, wuy, wuz, u_inlet, nx, ny, nz, params);
    } else if (params.collision == CollisionModel::RR) {
        grad_collide_3d_kernel<kBC, GradMode3D::RrVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz, buf.d_mask,
                wux, wuy, wuz, u_inlet, nx, ny, nz, params);
    } else {
        grad_collide_3d_kernel<kBC, GradMode3D::TrtBgkVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz, buf.d_mask,
                wux, wuy, wuz, u_inlet, nx, ny, nz, params);
    }
}

} // namespace

void launch_grad_collide_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar u_inlet,
    const GradCollideParams3D& params) {
    switch (boundary) {
        case BoundaryCondition::ChannelFreeSlip:
            dispatch_grad_mode_3d<BoundaryCondition::ChannelFreeSlip>(
                buf, has_wall_velocity, u_inlet, params);
            break;
        case BoundaryCondition::ChannelNoSlip:
            dispatch_grad_mode_3d<BoundaryCondition::ChannelNoSlip>(
                buf, has_wall_velocity, u_inlet, params);
            break;
        case BoundaryCondition::Periodic:
            dispatch_grad_mode_3d<BoundaryCondition::Periodic>(
                buf, has_wall_velocity, u_inlet, params);
            break;
        case BoundaryCondition::ClosedBox:
            dispatch_grad_mode_3d<BoundaryCondition::ClosedBox>(
                buf, has_wall_velocity, u_inlet, params);
            break;
        case BoundaryCondition::ChannelMovingGround:
            dispatch_grad_mode_3d<BoundaryCondition::ChannelMovingGround>(
                buf, has_wall_velocity, u_inlet, params);
            break;
    }
}

} // namespace aero_rl::cuda::d3q19
