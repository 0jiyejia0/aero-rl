#include "core/cuda/d3q19/kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d3q19/device_ops.cuh"
#include "core/cuda/d3q19/pull_ops.cuh"

namespace aero_rl::cuda::d3q19 {

namespace {

inline constexpr Scalar kCs2 = 1.0f / 3.0f;
inline constexpr Scalar kCs = 0.5773502691896258f;     // 1 / sqrt(3)
inline constexpr Scalar kInv2Cs2 = 1.5f;               // 1 / (2 * c_s^2)
inline constexpr Scalar kInv2Cs = 0.8660254037844386f; // 1 / (2 * c_s)

__device__ inline Scalar compute_outlet_k_3d(
    Scalar outlet_sigma, Scalar u_inlet, int nx) {
    const Scalar ma = fabsf(u_inlet) / kCs;
    const Scalar one_m_ma2 = fmaxf(0.0f, 1.0f - ma * ma);
    const Scalar k_raw = outlet_sigma * one_m_ma2 * kCs / static_cast<Scalar>(nx);
    return fminf(k_raw, 1.0f);
}

template <int kDir>
__device__ inline Scalar feq_3d_dir(
    Scalar rho, Scalar ux, Scalar uy, Scalar uz, Scalar base) {
    const Scalar cu = compute_cu_3d<kDir>(ux, uy, uz);
    return kW[kDir] * rho * (base + 3.0f * cu + 4.5f * cu * cu);
}

// Low-register streaming macro sum directly from SoA f_curr (avoids holding 19 scalars alive).
__device__ inline void load_cell_macro_3d_dev(
    const Scalar* __restrict__ f_curr,
    std::size_t n,
    std::size_t idx,
    Scalar& rho,
    Scalar& jx,
    Scalar& jy,
    Scalar& jz) {
    const Scalar f0 = f_curr[idx];
    Scalar rho_face = 0.0f;
    Scalar rho_edge = 0.0f;
    jx = 0.0f;
    jy = 0.0f;
    jz = 0.0f;

    auto accum_pair = [&](int p, Scalar& rho_tier) {
        const Scalar fp = f_curr[static_cast<std::size_t>(p) * n + idx];
        const Scalar fm = f_curr[static_cast<std::size_t>(p + 1) * n + idx];
        rho_tier += (fp + fm);
        const Scalar d = fp - fm;
        if (kCx[p] != 0) jx += static_cast<Scalar>(kCx[p]) * d;
        if (kCy[p] != 0) jy += static_cast<Scalar>(kCy[p]) * d;
        if (kCz[p] != 0) jz += static_cast<Scalar>(kCz[p]) * d;
    };
    accum_pair(1, rho_face);
    accum_pair(3, rho_face);
    accum_pair(5, rho_face);
    accum_pair(7, rho_edge);
    accum_pair(9, rho_edge);
    accum_pair(11, rho_edge);
    accum_pair(13, rho_edge);
    accum_pair(15, rho_edge);
    accum_pair(17, rho_edge);
    rho = f0 + (rho_face + rho_edge);
}

template <int kDir>
__device__ inline Scalar nscbc_recon_dir_3d(
    const Scalar* __restrict__ f_curr,
    std::size_t n,
    std::size_t idx_m,
    bool has_m,
    Scalar rho_tgt, Scalar ux_tgt, Scalar uy_tgt, Scalar uz_tgt, Scalar base_t,
    Scalar rho_m, Scalar ux_m, Scalar uy_m, Scalar uz_m, Scalar base_m) {
    Scalar val = feq_3d_dir<kDir>(rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t);
    if (has_m) {
        val += f_curr[static_cast<std::size_t>(kDir) * n + idx_m] -
               feq_3d_dir<kDir>(rho_m, ux_m, uy_m, uz_m, base_m);
    }
    return val;
}

template <int kDir>
__device__ inline bool eval_lodi_ghost_dir_3d_dev(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    int nx,
    int ny,
    int nz,
    std::size_t n,
    int y_row,
    int z_row,
    Scalar rho0,
    Scalar k_relax,
    Scalar& out_f) {
    const std::size_t ib =
        (static_cast<std::size_t>(z_row) * static_cast<std::size_t>(ny) +
         static_cast<std::size_t>(y_row)) * static_cast<std::size_t>(nx) +
        static_cast<std::size_t>(nx - 1);
    const std::size_t im = ib - 1;
    Scalar rho_r, jx_r, jy_r, jz_r;
    load_cell_macro_3d_dev(f_curr, n, ib, rho_r, jx_r, jy_r, jz_r);
    if (!isfinite(rho_r) || rho_r <= 0.0f) {
        return false;
    }
    const Scalar inv_rr = 1.0f / rho_r;
    const Scalar ux_r = jx_r * inv_rr;
    const Scalar uy_r = jy_r * inv_rr;
    const Scalar uz_r = jz_r * inv_rr;
    if (!isfinite(ux_r) || !isfinite(uy_r) || !isfinite(uz_r)) {
        return false;
    }

    const bool has_rm = (mask[im] == 0);
    Scalar rho_rm = rho_r, ux_rm = ux_r, uy_rm = uy_r, uz_rm = uz_r;
    if (has_rm) {
        Scalar jx_m, jy_m, jz_m;
        load_cell_macro_3d_dev(f_curr, n, im, rho_rm, jx_m, jy_m, jz_m);
        if (!isfinite(rho_rm) || rho_rm <= 0.0f) {
            return false;
        }
        const Scalar inv_rm = 1.0f / rho_rm;
        ux_rm = jx_m * inv_rm;
        uy_rm = jy_m * inv_rm;
        uz_rm = jz_m * inv_rm;
        if (!isfinite(ux_rm) || !isfinite(uy_rm) || !isfinite(uz_rm)) {
            return false;
        }
    }

    const Scalar u_n = fmaxf(ux_r, 0.0f);
    const Scalar d5 = kCs2 * (rho_r - rho_rm) + rho_r * kCs * (ux_r - ux_rm);
    const Scalar l1 = k_relax * kCs2 * (rho_r - rho0);
    const Scalar d1 = -l1 / fmaxf(kCs - u_n, 0.2f);
    const Scalar rho_g = rho_r + (d5 + d1) * kInv2Cs2;
    const Scalar ux_g = ux_r + (d5 - d1) * (kInv2Cs * inv_rr);
    const Scalar uy_g = (y_row == 0 || y_row == ny - 1) ? 0.0f : (uy_r - u_n * (uy_r - uy_rm));
    const Scalar uz_g = (z_row == 0 || z_row == nz - 1) ? 0.0f : (uz_r - u_n * (uz_r - uz_rm));
    if (!isfinite(rho_g) || rho_g <= 0.0f ||
        !isfinite(ux_g) || !isfinite(uy_g) || !isfinite(uz_g)) {
        return false;
    }
    const Scalar base_g = 1.0f - 1.5f * (ux_g * ux_g + uy_g * uy_g + uz_g * uz_g);
    const Scalar base_m = 1.0f - 1.5f * (ux_rm * ux_rm + uy_rm * uy_rm + uz_rm * uz_rm);
    out_f = nscbc_recon_dir_3d<kDir>(
        f_curr, n, im, has_rm, rho_g, ux_g, uy_g, uz_g, base_g,
        rho_rm, ux_rm, uy_rm, uz_rm, base_m);
    return true;
}

template <BoundaryCondition kBC, bool kMovingWall>
__device__ inline bool reconstruct_east_outlet_3d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ wall_uz,
    int nx,
    int ny,
    int nz,
    std::size_t n,
    int y,
    int z,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4, Scalar& f5, Scalar& f6,
    Scalar& f7, Scalar& f8, Scalar& f9, Scalar& f10, Scalar& f11, Scalar& f12,
    Scalar& f13, Scalar& f14, Scalar& f15, Scalar& f16, Scalar& f17, Scalar& f18) {
    const int x = nx - 1;
    const std::size_t idx_b =
        (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) +
         static_cast<std::size_t>(y)) * static_cast<std::size_t>(nx) +
        static_cast<std::size_t>(x);
    const std::size_t idx_m = idx_b - 1;

    Scalar rho_b, jx_b, jy_b, jz_b;
    load_cell_macro_3d_dev(f_curr, n, idx_b, rho_b, jx_b, jy_b, jz_b);
    if (!isfinite(rho_b) || rho_b <= 0.0f) {
        return false;
    }
    const Scalar inv_rb = 1.0f / rho_b;
    const Scalar ux_b = jx_b * inv_rb;
    const Scalar uy_b = jy_b * inv_rb;
    const Scalar uz_b = jz_b * inv_rb;
    if (!isfinite(ux_b) || !isfinite(uy_b) || !isfinite(uz_b)) {
        return false;
    }

    const bool has_m = (mask[idx_m] == 0);
    const Scalar k_relax = compute_outlet_k_3d(outlet_sigma, u_inlet, nx);
    const std::size_t y_stride = static_cast<std::size_t>(nx);
    const std::size_t z_stride = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const bool on_y_wall = (y == 0 || y == ny - 1);
    const bool on_z_wall = (z == 0 || z == nz - 1);
    const bool solid_ym = (y > 0 && mask[idx_b - y_stride] != 0);
    const bool solid_yp = (y + 1 < ny && mask[idx_b + y_stride] != 0);
    const bool solid_zm = (z > 0 && mask[idx_b - z_stride] != 0);
    const bool solid_zp = (z + 1 < nz && mask[idx_b + z_stride] != 0);
    const bool touches_wall =
        on_y_wall || on_z_wall || solid_ym || solid_yp || solid_zm || solid_zp;
    Scalar rho_ghost = rho_b;
    Scalar ux_ghost = ux_b;
    Scalar uy_edge = 0.0f;
    Scalar uz_edge = 0.0f;
    Scalar rho_m = rho_b;
    Scalar ux_m = ux_b;
    Scalar uy_m = uy_b;
    Scalar uz_m = uz_b;

    if (outlet == OutletModel::NSCBC) {
        if (has_m) {
            Scalar jx_m, jy_m, jz_m;
            load_cell_macro_3d_dev(f_curr, n, idx_m, rho_m, jx_m, jy_m, jz_m);
            if (!isfinite(rho_m) || rho_m <= 0.0f) {
                return false;
            }
            const Scalar inv_rm = 1.0f / rho_m;
            ux_m = jx_m * inv_rm;
            uy_m = jy_m * inv_rm;
            uz_m = jz_m * inv_rm;
            if (!isfinite(ux_m) || !isfinite(uy_m) || !isfinite(uz_m)) {
                return false;
            }
        }

        const Scalar drho_dx = rho_b - rho_m;
        const Scalar dux_dx = ux_b - ux_m;
        const Scalar duy_dx = uy_b - uy_m;
        const Scalar duz_dx = uz_b - uz_m;
        const Scalar u_n = fmaxf(ux_b, 0.0f);

        const Scalar d5 = kCs2 * drho_dx + rho_b * kCs * dux_dx;
        const Scalar l5 = (u_n + kCs) * d5;
        const Scalar l1 = k_relax * kCs2 * (rho_b - rho0);
        const Scalar l3 = u_n * duy_dx;
        const Scalar l4 = u_n * duz_dx;

        if (!touches_wall) {
            const Scalar rho_tgt = rho_b - (l5 + l1) * kInv2Cs2;
            const Scalar ux_tgt = ux_b - (l5 - l1) * (kInv2Cs * inv_rb);
            const Scalar uy_tgt = uy_b - l3;
            const Scalar uz_tgt = uz_b - l4;
            if (!isfinite(rho_tgt) || rho_tgt <= 0.0f ||
                !isfinite(ux_tgt) || !isfinite(uy_tgt) || !isfinite(uz_tgt)) {
                return false;
            }

            const Scalar base_t = 1.0f - 1.5f * (ux_tgt * ux_tgt + uy_tgt * uy_tgt + uz_tgt * uz_tgt);
            const Scalar base_m = 1.0f - 1.5f * (ux_m * ux_m + uy_m * uy_m + uz_m * uz_m);

            f0 = nscbc_recon_dir_3d<0>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f1 = nscbc_recon_dir_3d<1>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f2 = nscbc_recon_dir_3d<2>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f3 = nscbc_recon_dir_3d<3>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f4 = nscbc_recon_dir_3d<4>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f5 = nscbc_recon_dir_3d<5>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f6 = nscbc_recon_dir_3d<6>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f7 = nscbc_recon_dir_3d<7>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f8 = nscbc_recon_dir_3d<8>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f9 = nscbc_recon_dir_3d<9>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f10 = nscbc_recon_dir_3d<10>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f11 = nscbc_recon_dir_3d<11>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f12 = nscbc_recon_dir_3d<12>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f13 = nscbc_recon_dir_3d<13>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f14 = nscbc_recon_dir_3d<14>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f15 = nscbc_recon_dir_3d<15>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f16 = nscbc_recon_dir_3d<16>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f17 = nscbc_recon_dir_3d<17>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            f18 = nscbc_recon_dir_3d<18>(f_curr, n, idx_m, has_m, rho_tgt, ux_tgt, uy_tgt, uz_tgt, base_t, rho_m, ux_m, uy_m, uz_m, base_m);
            return true;
        }
        // East-ghost state at (x + 1, t) consistent with LODI (outgoing d5, incoming anchor l1).
        const Scalar d1 = -l1 / fmaxf(kCs - u_n, 0.2f);
        rho_ghost = rho_b + (d5 + d1) * kInv2Cs2;
        ux_ghost = ux_b + (d5 - d1) * (kInv2Cs * inv_rb);
        uy_edge = on_y_wall ? 0.0f : (uy_b - l3);
        uz_edge = on_z_wall ? 0.0f : (uz_b - l4);
        if (!isfinite(rho_ghost) || rho_ghost <= 0.0f ||
            !isfinite(ux_ghost) || !isfinite(uy_edge) || !isfinite(uz_edge)) {
            return false;
        }
    }

    // Pull known c_ix >= 0 via lateral-BC-aware pull_dir_3d (shared by Convective everywhere and
    // NSCBC on the 4 east-outlet lateral edges/corners to preserve lateral wall BCs).
    f0 = f_curr[idx_b];
    f1 = pull_dir_3d<kBC, kMovingWall, 1>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f3 = pull_dir_3d<kBC, kMovingWall, 3>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f4 = pull_dir_3d<kBC, kMovingWall, 4>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f5 = pull_dir_3d<kBC, kMovingWall, 5>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f6 = pull_dir_3d<kBC, kMovingWall, 6>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f7 = pull_dir_3d<kBC, kMovingWall, 7>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f9 = pull_dir_3d<kBC, kMovingWall, 9>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f11 = pull_dir_3d<kBC, kMovingWall, 11>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f13 = pull_dir_3d<kBC, kMovingWall, 13>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f15 = pull_dir_3d<kBC, kMovingWall, 15>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f16 = pull_dir_3d<kBC, kMovingWall, 16>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f17 = pull_dir_3d<kBC, kMovingWall, 17>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);
    f18 = pull_dir_3d<kBC, kMovingWall, 18>(f_curr, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, n, x, y, z, idx_b);

    if (outlet == OutletModel::NSCBC) {
        const Scalar base_g = 1.0f - 1.5f * (ux_ghost * ux_ghost + uy_edge * uy_edge + uz_edge * uz_edge);
        const Scalar base_m = 1.0f - 1.5f * (ux_m * ux_m + uy_m * uy_m + uz_m * uz_m);
        f2 = nscbc_recon_dir_3d<2>(
            f_curr, n, idx_m, has_m, rho_ghost, ux_ghost, uy_edge, uz_edge, base_g,
            rho_m, ux_m, uy_m, uz_m, base_m);

        // Dir 8 = (-1, -1, 0) streams from (x + 1, y + 1, z); opposite is 7 = (+1, +1, 0).
        if (y == ny - 1) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f8 = f_curr[7 * n + idx_b];
            } else {
                f8 = nscbc_recon_dir_3d<10>(
                    f_curr, n, idx_m, has_m, rho_ghost, ux_ghost, uy_edge, uz_edge, base_g,
                    rho_m, ux_m, uy_m, uz_m, base_m);
            }
        } else if (solid_yp) {
            const std::size_t nb = idx_b + y_stride;
            f8 = f_curr[7 * n + idx_b];
            if constexpr (kMovingWall) {
                f8 -= (6.0f * kW[8]) * rho0 * (wall_ux[nb] + wall_uy[nb]);
            }
        } else {
            if (!eval_lodi_ghost_dir_3d_dev<8>(
                    f_curr, mask, nx, ny, nz, n, y + 1, z, rho0, k_relax, f8)) {
                return false;
            }
        }

        // Dir 10 = (-1, +1, 0) streams from (x + 1, y - 1, z); opposite is 9 = (+1, -1, 0).
        if (y == 0) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f10 = f_curr[9 * n + idx_b];
            } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround) {
                f10 = f_curr[9 * n + idx_b] - (6.0f * kW[10]) * rho0 * u_inlet;
            } else {
                f10 = nscbc_recon_dir_3d<8>(
                    f_curr, n, idx_m, has_m, rho_ghost, ux_ghost, uy_edge, uz_edge, base_g,
                    rho_m, ux_m, uy_m, uz_m, base_m);
            }
        } else if (solid_ym) {
            const std::size_t nb = idx_b - y_stride;
            f10 = f_curr[9 * n + idx_b];
            if constexpr (kMovingWall) {
                f10 -= (6.0f * kW[10]) * rho0 * (wall_ux[nb] - wall_uy[nb]);
            }
        } else {
            if (!eval_lodi_ghost_dir_3d_dev<10>(
                    f_curr, mask, nx, ny, nz, n, y - 1, z, rho0, k_relax, f10)) {
                return false;
            }
        }

        // Dir 12 = (-1, 0, -1) streams from (x + 1, y, z + 1); opposite is 11 = (+1, 0, +1).
        if (z == nz - 1) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f12 = f_curr[11 * n + idx_b];
            } else {
                f12 = nscbc_recon_dir_3d<14>(
                    f_curr, n, idx_m, has_m, rho_ghost, ux_ghost, uy_edge, uz_edge, base_g,
                    rho_m, ux_m, uy_m, uz_m, base_m);
            }
        } else if (solid_zp) {
            const std::size_t nb = idx_b + z_stride;
            f12 = f_curr[11 * n + idx_b];
            if constexpr (kMovingWall) {
                f12 -= (6.0f * kW[12]) * rho0 * (wall_ux[nb] + wall_uz[nb]);
            }
        } else {
            if (!eval_lodi_ghost_dir_3d_dev<12>(
                    f_curr, mask, nx, ny, nz, n, y, z + 1, rho0, k_relax, f12)) {
                return false;
            }
        }

        // Dir 14 = (-1, 0, +1) streams from (x + 1, y, z - 1); opposite is 13 = (+1, 0, -1).
        if (z == 0) {
            if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
                f14 = f_curr[13 * n + idx_b];
            } else {
                f14 = nscbc_recon_dir_3d<12>(
                    f_curr, n, idx_m, has_m, rho_ghost, ux_ghost, uy_edge, uz_edge, base_g,
                    rho_m, ux_m, uy_m, uz_m, base_m);
            }
        } else if (solid_zm) {
            const std::size_t nb = idx_b - z_stride;
            f14 = f_curr[13 * n + idx_b];
            if constexpr (kMovingWall) {
                f14 -= (6.0f * kW[14]) * rho0 * (wall_ux[nb] - wall_uz[nb]);
            }
        } else {
            if (!eval_lodi_ghost_dir_3d_dev<14>(
                    f_curr, mask, nx, ny, nz, n, y, z - 1, rho0, k_relax, f14)) {
                return false;
            }
        }
        return true;
    }

    // Explicit convective outflow (Lou et al. 2013) on unknown incoming dirs 2, 8, 10, 12, 14.
    Scalar u_c = fmaxf(u_inlet, ux_b);
    u_c = fminf(fmaxf(u_c, 1e-3f), 0.5f);
    const Scalar one_m_uc = 1.0f - u_c;
    const Scalar anchor = 3.0f * k_relax * (rho_b - rho0);

    auto advect_in = [&](int d) -> Scalar {
        const Scalar fb = f_curr[static_cast<std::size_t>(d) * n + idx_b];
        const Scalar fm = has_m ? f_curr[static_cast<std::size_t>(d) * n + idx_m] : fb;
        return one_m_uc * fb + u_c * fm - anchor * kW[d];
    };
    f2 = advect_in(2);
    f8 = advect_in(8);
    f10 = advect_in(10);
    f12 = advect_in(12);
    f14 = advect_in(14);
    return true;
}

__device__ inline void store_outlet_pops_3d(
    Scalar* __restrict__ f_next,
    std::size_t n,
    std::size_t idx,
    Scalar f0, Scalar f1, Scalar f2, Scalar f3, Scalar f4, Scalar f5, Scalar f6,
    Scalar f7, Scalar f8, Scalar f9, Scalar f10, Scalar f11, Scalar f12,
    Scalar f13, Scalar f14, Scalar f15, Scalar f16, Scalar f17, Scalar f18) {
    f_next[idx] = f0;
    f_next[1 * n + idx] = f1;
    f_next[2 * n + idx] = f2;
    f_next[3 * n + idx] = f3;
    f_next[4 * n + idx] = f4;
    f_next[5 * n + idx] = f5;
    f_next[6 * n + idx] = f6;
    f_next[7 * n + idx] = f7;
    f_next[8 * n + idx] = f8;
    f_next[9 * n + idx] = f9;
    f_next[10 * n + idx] = f10;
    f_next[11 * n + idx] = f11;
    f_next[12 * n + idx] = f12;
    f_next[13 * n + idx] = f13;
    f_next[14 * n + idx] = f14;
    f_next[15 * n + idx] = f15;
    f_next[16 * n + idx] = f16;
    f_next[17 * n + idx] = f17;
    f_next[18 * n + idx] = f18;
}

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
__global__ void east_outlet_fused_3d_kernel(
    const Scalar* __restrict__ f_curr,
    Scalar* __restrict__ f_next,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ wall_uz,
    int* __restrict__ d_diverged,
    int nx,
    int ny,
    int nz,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    CollideParams3D params) {
    const std::size_t face_count = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= face_count) {
        return;
    }
    const int z = static_cast<int>(tid / static_cast<std::size_t>(ny));
    const int y = static_cast<int>(tid - static_cast<std::size_t>(z) * static_cast<std::size_t>(ny));
    const std::size_t n = static_cast<std::size_t>(nx) * face_count;
    const std::size_t idx =
        tid * static_cast<std::size_t>(nx) + static_cast<std::size_t>(nx - 1);
    if (mask[idx] != 0) {
        return;
    }

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18;
    if (!reconstruct_east_outlet_3d<kBC, kMovingWall>(
            f_curr, mask, wall_ux, wall_uy, wall_uz, nx, ny, nz, n, y, z, rho0, u_inlet,
            outlet, outlet_sigma,
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18)) {
        atomicOr(d_diverged, 1);
        return;
    }

    Scalar rho, jx, jy, jz;
    compute_macro_3d(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
        rho, jx, jy, jz);
    if (!isfinite(rho) || rho <= 0.0f) {
        atomicOr(d_diverged, 1);
        return;
    }
    const Scalar inv_rho = 1.0f / rho;
    const Scalar ux = jx * inv_rho;
    const Scalar uy = jy * inv_rho;
    const Scalar uz = jz * inv_rho;
    if (!isfinite(ux) || !isfinite(uy) || !isfinite(uz)) {
        atomicOr(d_diverged, 1);
        return;
    }

    collide_scalars_3d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
        rho, ux, uy, uz, nx - 1, params);
    store_outlet_pops_3d(
        f_next, n, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);
}

template <BoundaryCondition kBC, bool kMovingWall>
__global__ void east_outlet_epilogue_3d_kernel(
    const Scalar* __restrict__ f_curr,
    Scalar* __restrict__ f_next,
    Scalar* __restrict__ rho_arr,
    Scalar* __restrict__ ux_arr,
    Scalar* __restrict__ uy_arr,
    Scalar* __restrict__ uz_arr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ wall_uz,
    int* __restrict__ d_diverged,
    int nx,
    int ny,
    int nz,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma) {
    const std::size_t face_count = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= face_count) {
        return;
    }
    const int z = static_cast<int>(tid / static_cast<std::size_t>(ny));
    const int y = static_cast<int>(tid - static_cast<std::size_t>(z) * static_cast<std::size_t>(ny));
    const std::size_t n = static_cast<std::size_t>(nx) * face_count;
    const std::size_t idx =
        tid * static_cast<std::size_t>(nx) + static_cast<std::size_t>(nx - 1);
    if (mask[idx] != 0) {
        return;
    }

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18;
    if (!reconstruct_east_outlet_3d<kBC, kMovingWall>(
            f_curr, mask, wall_ux, wall_uy, wall_uz, nx, ny, nz, n, y, z, rho0, u_inlet,
            outlet, outlet_sigma,
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18)) {
        atomicOr(d_diverged, 1);
        return;
    }

    store_outlet_pops_3d(
        f_next, n, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);

    Scalar rho, jx, jy, jz;
    compute_macro_3d(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
        rho, jx, jy, jz);
    finalize_cell_macro_3d(rho, jx, jy, jz, rho_arr, ux_arr, uy_arr, uz_arr, d_diverged, idx);
}

template <CollisionMode kMode, bool kMovingWall>
void dispatch_outlet_fused_bc_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition bc,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams3D& params) {
    const std::size_t face_count = buf.ny * buf.nz;
    const unsigned int grid = grid_dim_1d(face_count, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const int nz = static_cast<int>(buf.nz);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    const Scalar* wuz = kMovingWall ? buf.d_wall_uz : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            east_outlet_fused_3d_kernel<kMode, BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, wuz, buf.d_diverged,
                    nx, ny, nz, rho0, u_inlet, outlet, outlet_sigma, params);
            break;
        case BoundaryCondition::ChannelNoSlip:
            east_outlet_fused_3d_kernel<kMode, BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, wuz, buf.d_diverged,
                    nx, ny, nz, rho0, u_inlet, outlet, outlet_sigma, params);
            break;
        case BoundaryCondition::ChannelMovingGround:
            east_outlet_fused_3d_kernel<kMode, BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_mask, wux, wuy, wuz, buf.d_diverged,
                    nx, ny, nz, rho0, u_inlet, outlet, outlet_sigma, params);
            break;
        default:
            break;
    }
}

template <bool kMovingWall>
void dispatch_outlet_epilogue_bc_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition bc,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma) {
    const std::size_t face_count = buf.ny * buf.nz;
    const unsigned int grid = grid_dim_1d(face_count, kBlockSize);
    const int nx = static_cast<int>(buf.nx);
    const int ny = static_cast<int>(buf.ny);
    const int nz = static_cast<int>(buf.nz);
    const Scalar* wux = kMovingWall ? buf.d_wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? buf.d_wall_uy : nullptr;
    const Scalar* wuz = kMovingWall ? buf.d_wall_uz : nullptr;
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            east_outlet_epilogue_3d_kernel<BoundaryCondition::ChannelFreeSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, wux, wuy, wuz, buf.d_diverged, nx, ny, nz, rho0, u_inlet,
                    outlet, outlet_sigma);
            break;
        case BoundaryCondition::ChannelNoSlip:
            east_outlet_epilogue_3d_kernel<BoundaryCondition::ChannelNoSlip, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, wux, wuy, wuz, buf.d_diverged, nx, ny, nz, rho0, u_inlet,
                    outlet, outlet_sigma);
            break;
        case BoundaryCondition::ChannelMovingGround:
            east_outlet_epilogue_3d_kernel<BoundaryCondition::ChannelMovingGround, kMovingWall>
                <<<grid, kBlockSize, 0, buf.stream>>>(
                    buf.d_f_curr, buf.d_f_next, buf.d_rho, buf.d_ux, buf.d_uy, buf.d_uz,
                    buf.d_mask, wux, wuy, wuz, buf.d_diverged, nx, ny, nz, rho0, u_inlet,
                    outlet, outlet_sigma);
            break;
        default:
            break;
    }
}

} // namespace

void launch_east_outlet_fused_3d(
    const CudaBuffers3D& buf,
    CollisionMode mode,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams3D& params) {
    if (has_wall_velocity) {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_outlet_fused_bc_3d<CollisionMode::Laminar, true>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::Sponge:
                dispatch_outlet_fused_bc_3d<CollisionMode::Sponge, true>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::Les:
                dispatch_outlet_fused_bc_3d<CollisionMode::Les, true>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::RR:
                dispatch_outlet_fused_bc_3d<CollisionMode::RR, true>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
        }
    } else {
        switch (mode) {
            case CollisionMode::Laminar:
                dispatch_outlet_fused_bc_3d<CollisionMode::Laminar, false>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::Sponge:
                dispatch_outlet_fused_bc_3d<CollisionMode::Sponge, false>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::Les:
                dispatch_outlet_fused_bc_3d<CollisionMode::Les, false>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
            case CollisionMode::RR:
                dispatch_outlet_fused_bc_3d<CollisionMode::RR, false>(
                    buf, boundary, rho0, u_inlet, outlet, outlet_sigma, params);
                break;
        }
    }
}

void launch_east_outlet_epilogue_3d(
    const CudaBuffers3D& buf,
    BoundaryCondition boundary,
    bool has_wall_velocity,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma) {
    if (has_wall_velocity) {
        dispatch_outlet_epilogue_bc_3d<true>(buf, boundary, rho0, u_inlet, outlet, outlet_sigma);
    } else {
        dispatch_outlet_epilogue_bc_3d<false>(buf, boundary, rho0, u_inlet, outlet, outlet_sigma);
    }
}

} // namespace aero_rl::cuda::d3q19
