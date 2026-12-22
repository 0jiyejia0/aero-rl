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

// Compute fluid-only 3D velocity gradients and immediately reduce them to Vreman delta_tau
// and (for HRR) symmetric strain-rate S_ab so all 9 gradient registers die before loading f_curr.
template <bool kPeriodic, bool kNeedStrain>
__device__ inline void compute_vreman_and_strain_3d(
    const Scalar* __restrict__ ux,
    const Scalar* __restrict__ uy,
    const Scalar* __restrict__ uz,
    const std::uint8_t* __restrict__ mask,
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
    const Scalar ux_c = ux[idx];
    const Scalar uy_c = uy[idx];
    const Scalar uz_c = uz[idx];
    const std::size_t plane = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t z_plane = static_cast<std::size_t>(z) * plane;
    const std::size_t row_base = z_plane + static_cast<std::size_t>(y) * static_cast<std::size_t>(nx);

    Scalar a11, a12, a13;
    {
        const int xm = (x > 0) ? (x - 1) : (kPeriodic ? (nx - 1) : -1);
        const int xp = (x + 1 < nx) ? (x + 1) : (kPeriodic ? 0 : -1);
        const std::size_t im = (xm >= 0) ? (row_base + static_cast<std::size_t>(xm)) : 0;
        const std::size_t ip = (xp >= 0) ? (row_base + static_cast<std::size_t>(xp)) : 0;
        const bool hm = (xm >= 0) && (mask[im] == 0);
        const bool hp = (xp >= 0) && (mask[ip] == 0);
        if (hm && hp) {
            a11 = 0.5f * (ux[ip] - ux[im]);
            a12 = 0.5f * (uy[ip] - uy[im]);
            a13 = 0.5f * (uz[ip] - uz[im]);
        } else if (hp) {
            a11 = ux[ip] - ux_c;
            a12 = uy[ip] - uy_c;
            a13 = uz[ip] - uz_c;
        } else if (hm) {
            a11 = ux_c - ux[im];
            a12 = uy_c - uy[im];
            a13 = uz_c - uz[im];
        } else {
            a11 = a12 = a13 = 0.0f;
        }
    }

    Scalar a21, a22, a23;
    {
        const int ym = (y > 0) ? (y - 1) : (kPeriodic ? (ny - 1) : -1);
        const int yp = (y + 1 < ny) ? (y + 1) : (kPeriodic ? 0 : -1);
        const std::size_t zx_off = z_plane + static_cast<std::size_t>(x);
        const std::size_t im = (ym >= 0) ? (zx_off + static_cast<std::size_t>(ym) * static_cast<std::size_t>(nx)) : 0;
        const std::size_t ip = (yp >= 0) ? (zx_off + static_cast<std::size_t>(yp) * static_cast<std::size_t>(nx)) : 0;
        const bool hm = (ym >= 0) && (mask[im] == 0);
        const bool hp = (yp >= 0) && (mask[ip] == 0);
        if (hm && hp) {
            a21 = 0.5f * (ux[ip] - ux[im]);
            a22 = 0.5f * (uy[ip] - uy[im]);
            a23 = 0.5f * (uz[ip] - uz[im]);
        } else if (hp) {
            a21 = ux[ip] - ux_c;
            a22 = uy[ip] - uy_c;
            a23 = uz[ip] - uz_c;
        } else if (hm) {
            a21 = ux_c - ux[im];
            a22 = uy_c - uy[im];
            a23 = uz_c - uz[im];
        } else {
            a21 = a22 = a23 = 0.0f;
        }
    }

    Scalar a31, a32, a33;
    {
        const int zm = (z > 0) ? (z - 1) : (kPeriodic ? (nz - 1) : -1);
        const int zp = (z + 1 < nz) ? (z + 1) : (kPeriodic ? 0 : -1);
        const std::size_t xy_off =
            static_cast<std::size_t>(y) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(x);
        const std::size_t im = (zm >= 0) ? (static_cast<std::size_t>(zm) * plane + xy_off) : 0;
        const std::size_t ip = (zp >= 0) ? (static_cast<std::size_t>(zp) * plane + xy_off) : 0;
        const bool hm = (zm >= 0) && (mask[im] == 0);
        const bool hp = (zp >= 0) && (mask[ip] == 0);
        if (hm && hp) {
            a31 = 0.5f * (ux[ip] - ux[im]);
            a32 = 0.5f * (uy[ip] - uy[im]);
            a33 = 0.5f * (uz[ip] - uz[im]);
        } else if (hp) {
            a31 = ux[ip] - ux_c;
            a32 = uy[ip] - uy_c;
            a33 = uz[ip] - uz_c;
        } else if (hm) {
            a31 = ux_c - ux[im];
            a32 = uy_c - uy[im];
            a33 = uz_c - uz[im];
        } else {
            a31 = a32 = a33 = 0.0f;
        }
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
template <bool kPeriodic, GradMode3D kMode>
__global__ void grad_collide_3d_kernel(
    Scalar* __restrict__ f_curr,
    const Scalar* __restrict__ rho_arr,
    const Scalar* __restrict__ ux_arr,
    const Scalar* __restrict__ uy_arr,
    const Scalar* __restrict__ uz_arr,
    const std::uint8_t* __restrict__ mask,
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
    compute_vreman_and_strain_3d<kPeriodic, kMode == GradMode3D::Hrr>(
        ux_arr, uy_arr, uz_arr, mask, nx, ny, nz, x, y, z, idx,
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

template <bool kPeriodic>
void dispatch_grad_mode_3d(const CudaBuffers3D& buf, const GradCollideParams3D& params) {
    const unsigned int grid = grid_dim_1d(buf.num_cells, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const int nz = static_cast<int>(buf.nz);
    if (params.collision == CollisionModel::HRR) {
        grad_collide_3d_kernel<kPeriodic, GradMode3D::Hrr>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz, buf.d_mask,
                nx, ny, nz, params);
    } else if (params.collision == CollisionModel::RR) {
        grad_collide_3d_kernel<kPeriodic, GradMode3D::RrVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz, buf.d_mask,
                nx, ny, nz, params);
    } else {
        grad_collide_3d_kernel<kPeriodic, GradMode3D::TrtBgkVreman>
            <<<grid, kBlockSize, 0, buf.stream>>>(
                buf.d_f_curr, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz, buf.d_mask,
                nx, ny, nz, params);
    }
}

} // namespace

void launch_grad_collide_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    const GradCollideParams3D& params) {
    if (boundary == BoundaryCondition::Periodic) {
        dispatch_grad_mode_3d<true>(buf, params);
    } else {
        dispatch_grad_mode_3d<false>(buf, params);
    }
}

} // namespace aero_rl::cuda::d3q19
