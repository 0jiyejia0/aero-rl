#include "core/cpu/d3q19/step_fused.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cpu/d3q19/boundaries.hpp"
#include "core/cpu/d3q19/curved.hpp"
#include "core/cpu/d3q19/forces.hpp"
#include "core/cpu/d3q19/outlet.hpp"
#include "core/cpu/omp_utils.hpp"

namespace aero_rl::cpu::d3q19 {

namespace {

inline void store_cell_3d(
    PopArrays3D& dst_f, std::size_t idx,
    Scalar f0, Scalar f1, Scalar f2, Scalar f3, Scalar f4, Scalar f5, Scalar f6,
    Scalar f7, Scalar f8, Scalar f9, Scalar f10, Scalar f11, Scalar f12,
    Scalar f13, Scalar f14, Scalar f15, Scalar f16, Scalar f17, Scalar f18) noexcept {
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
}

template <CollisionMode kMode>
inline void prologue_collide_cell_3d(
    CpuGrid3D& grid, std::size_t x, std::size_t idx, const CollideParams3D& params) noexcept {
    Scalar f0 = grid.f_curr[0][idx];
    Scalar f1 = grid.f_curr[1][idx];
    Scalar f2 = grid.f_curr[2][idx];
    Scalar f3 = grid.f_curr[3][idx];
    Scalar f4 = grid.f_curr[4][idx];
    Scalar f5 = grid.f_curr[5][idx];
    Scalar f6 = grid.f_curr[6][idx];
    Scalar f7 = grid.f_curr[7][idx];
    Scalar f8 = grid.f_curr[8][idx];
    Scalar f9 = grid.f_curr[9][idx];
    Scalar f10 = grid.f_curr[10][idx];
    Scalar f11 = grid.f_curr[11][idx];
    Scalar f12 = grid.f_curr[12][idx];
    Scalar f13 = grid.f_curr[13][idx];
    Scalar f14 = grid.f_curr[14][idx];
    Scalar f15 = grid.f_curr[15][idx];
    Scalar f16 = grid.f_curr[16][idx];
    Scalar f17 = grid.f_curr[17][idx];
    Scalar f18 = grid.f_curr[18][idx];

    collide_scalars_3d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
        f11, f12, f13, f14, f15, f16, f17, f18,
        grid.rho[idx], grid.ux[idx], grid.uy[idx], grid.uz[idx], x, params);

    store_cell_3d(
        grid.f_curr, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);
}

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
inline void fused_boundary_cell_3d(
    const PopArrays3D& src_f,
    PopArrays3D& dst_f,
    const CpuGrid3D& grid,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams3D& params,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::ptrdiff_t z,
    int& local_div) noexcept {
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(grid.nz);
    const auto idx = static_cast<std::size_t>((z * ny_s + y) * nx_s + x);
    if (grid.mask[idx] != 0) {
        return;
    }
    const Scalar* wux = kMovingWall ? grid.wall_ux.data() : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy.data() : nullptr;
    const Scalar* wuz = kMovingWall ? grid.wall_uz.data() : nullptr;

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18;
    pull_and_bc_3d<kBC, kMovingWall>(
        src_f, grid.mask.data(), wux, wuy, wuz, rho0, u_inlet, nx_s, ny_s, nz_s, x, y, z, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);

    Scalar rho, jx, jy, jz;
    compute_macro_3d(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
        rho, jx, jy, jz);
    if (!std::isfinite(rho) || rho <= Scalar{0}) {
        local_div = 1;
        return;
    }
    const Scalar inv_rho = Scalar{1} / rho;
    const Scalar ux = jx * inv_rho;
    const Scalar uy = jy * inv_rho;
    const Scalar uz = jz * inv_rho;
    if (!std::isfinite(ux) || !std::isfinite(uy) || !std::isfinite(uz)) {
        local_div = 1;
        return;
    }

    collide_scalars_3d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
        rho, ux, uy, uz, static_cast<std::size_t>(x), params);
    store_cell_3d(
        dst_f, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);
}

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
inline void fused_row_3d(
    const PopArrays3D& src_f,
    PopArrays3D& dst_f,
    const CpuGrid3D& grid,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams3D& params,
    std::ptrdiff_t z,
    std::ptrdiff_t y,
    int& local_div) noexcept {
    const std::size_t nx = grid.nx;
    const std::size_t ny = grid.ny;
    const std::size_t plane = nx * ny;
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(grid.nz);

    if (z == 0 || z == nz_s - 1 || y == 0 || y == ny_s - 1) {
        for (std::ptrdiff_t x = 0; x < nx_s; ++x) {
            fused_boundary_cell_3d<kMode, kBC, kMovingWall>(
                src_f, dst_f, grid, rho0, u_inlet, params, x, y, z, local_div);
        }
        return;
    }

    fused_boundary_cell_3d<kMode, kBC, kMovingWall>(
        src_f, dst_f, grid, rho0, u_inlet, params, 0, y, z, local_div);
    fused_boundary_cell_3d<kMode, kBC, kMovingWall>(
        src_f, dst_f, grid, rho0, u_inlet, params, nx_s - 1, y, z, local_div);

    const std::size_t row_id = static_cast<std::size_t>(z) * ny + static_cast<std::size_t>(y);
    const std::size_t row = row_id * nx;

    const Scalar* __restrict__ s0 = src_f[0].data();
    const Scalar* __restrict__ s1 = src_f[1].data();
    const Scalar* __restrict__ s2 = src_f[2].data();
    const Scalar* __restrict__ s3 = src_f[3].data();
    const Scalar* __restrict__ s4 = src_f[4].data();
    const Scalar* __restrict__ s5 = src_f[5].data();
    const Scalar* __restrict__ s6 = src_f[6].data();
    const Scalar* __restrict__ s7 = src_f[7].data();
    const Scalar* __restrict__ s8 = src_f[8].data();
    const Scalar* __restrict__ s9 = src_f[9].data();
    const Scalar* __restrict__ s10 = src_f[10].data();
    const Scalar* __restrict__ s11 = src_f[11].data();
    const Scalar* __restrict__ s12 = src_f[12].data();
    const Scalar* __restrict__ s13 = src_f[13].data();
    const Scalar* __restrict__ s14 = src_f[14].data();
    const Scalar* __restrict__ s15 = src_f[15].data();
    const Scalar* __restrict__ s16 = src_f[16].data();
    const Scalar* __restrict__ s17 = src_f[17].data();
    const Scalar* __restrict__ s18 = src_f[18].data();

    Scalar* __restrict__ d0 = dst_f[0].data();
    Scalar* __restrict__ d1 = dst_f[1].data();
    Scalar* __restrict__ d2 = dst_f[2].data();
    Scalar* __restrict__ d3 = dst_f[3].data();
    Scalar* __restrict__ d4 = dst_f[4].data();
    Scalar* __restrict__ d5 = dst_f[5].data();
    Scalar* __restrict__ d6 = dst_f[6].data();
    Scalar* __restrict__ d7 = dst_f[7].data();
    Scalar* __restrict__ d8 = dst_f[8].data();
    Scalar* __restrict__ d9 = dst_f[9].data();
    Scalar* __restrict__ d10 = dst_f[10].data();
    Scalar* __restrict__ d11 = dst_f[11].data();
    Scalar* __restrict__ d12 = dst_f[12].data();
    Scalar* __restrict__ d13 = dst_f[13].data();
    Scalar* __restrict__ d14 = dst_f[14].data();
    Scalar* __restrict__ d15 = dst_f[15].data();
    Scalar* __restrict__ d16 = dst_f[16].data();
    Scalar* __restrict__ d17 = dst_f[17].data();
    Scalar* __restrict__ d18 = dst_f[18].data();

    if (grid.row_near_solid[row_id] == 0) {
        // Pure-fluid interior fast path: zero mask/outer-BC branches for SIMD auto-vectorization.
        int row_bad = 0;
        for (std::size_t x = 1; x + 1 < nx; ++x) {
            const std::size_t idx = row + x;
            Scalar f0 = s0[idx];
            Scalar f1 = s1[idx - 1];
            Scalar f2 = s2[idx + 1];
            Scalar f3 = s3[idx - nx];
            Scalar f4 = s4[idx + nx];
            Scalar f5 = s5[idx - plane];
            Scalar f6 = s6[idx + plane];
            Scalar f7 = s7[idx - nx - 1];
            Scalar f8 = s8[idx + nx + 1];
            Scalar f9 = s9[idx + nx - 1];
            Scalar f10 = s10[idx - nx + 1];
            Scalar f11 = s11[idx - plane - 1];
            Scalar f12 = s12[idx + plane + 1];
            Scalar f13 = s13[idx + plane - 1];
            Scalar f14 = s14[idx - plane + 1];
            Scalar f15 = s15[idx - plane - nx];
            Scalar f16 = s16[idx + plane + nx];
            Scalar f17 = s17[idx + plane - nx];
            Scalar f18 = s18[idx - plane + nx];

            Scalar rho, jx, jy, jz;
            compute_macro_3d(
                f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
                f11, f12, f13, f14, f15, f16, f17, f18, rho, jx, jy, jz);
            const bool rho_ok = (rho > Scalar{0}) && ((rho - rho) == Scalar{0});
            const Scalar inv_rho = Scalar{1} / (rho_ok ? rho : Scalar{1});
            const Scalar ux = jx * inv_rho;
            const Scalar uy = jy * inv_rho;
            const Scalar uz = jz * inv_rho;
            const bool u_ok =
                ((ux - ux) == Scalar{0}) && ((uy - uy) == Scalar{0}) && ((uz - uz) == Scalar{0});
            row_bad |= static_cast<int>(!(rho_ok && u_ok));

            collide_scalars_3d<kMode>(
                f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
                f11, f12, f13, f14, f15, f16, f17, f18, rho, ux, uy, uz, x, params);

            d0[idx] = f0;
            d1[idx] = f1;
            d2[idx] = f2;
            d3[idx] = f3;
            d4[idx] = f4;
            d5[idx] = f5;
            d6[idx] = f6;
            d7[idx] = f7;
            d8[idx] = f8;
            d9[idx] = f9;
            d10[idx] = f10;
            d11[idx] = f11;
            d12[idx] = f12;
            d13[idx] = f13;
            d14[idx] = f14;
            d15[idx] = f15;
            d16[idx] = f16;
            d17[idx] = f17;
            d18[idx] = f18;
        }
        if (row_bad != 0) {
            local_div = 1;
        }
        return;
    }

    const std::uint8_t* __restrict__ mask = grid.mask.data();
    const Scalar* __restrict__ wux = kMovingWall ? grid.wall_ux.data() : nullptr;
    const Scalar* __restrict__ wuy = kMovingWall ? grid.wall_uy.data() : nullptr;
    const Scalar* __restrict__ wuz = kMovingWall ? grid.wall_uz.data() : nullptr;

    for (std::size_t x = 1; x + 1 < nx; ++x) {
        const std::size_t idx = row + x;
        if (mask[idx] != 0) {
            continue;
        }
        Scalar f0 = s0[idx];
        Scalar f1 = pull_interior_solid_3d<kMovingWall, 1>(s1, s2, mask, wux, wuy, wuz, rho0, idx, idx - 1);
        Scalar f2 = pull_interior_solid_3d<kMovingWall, 2>(s2, s1, mask, wux, wuy, wuz, rho0, idx, idx + 1);
        Scalar f3 = pull_interior_solid_3d<kMovingWall, 3>(s3, s4, mask, wux, wuy, wuz, rho0, idx, idx - nx);
        Scalar f4 = pull_interior_solid_3d<kMovingWall, 4>(s4, s3, mask, wux, wuy, wuz, rho0, idx, idx + nx);
        Scalar f5 = pull_interior_solid_3d<kMovingWall, 5>(s5, s6, mask, wux, wuy, wuz, rho0, idx, idx - plane);
        Scalar f6 = pull_interior_solid_3d<kMovingWall, 6>(s6, s5, mask, wux, wuy, wuz, rho0, idx, idx + plane);
        Scalar f7 = pull_interior_solid_3d<kMovingWall, 7>(s7, s8, mask, wux, wuy, wuz, rho0, idx, idx - nx - 1);
        Scalar f8 = pull_interior_solid_3d<kMovingWall, 8>(s8, s7, mask, wux, wuy, wuz, rho0, idx, idx + nx + 1);
        Scalar f9 = pull_interior_solid_3d<kMovingWall, 9>(s9, s10, mask, wux, wuy, wuz, rho0, idx, idx + nx - 1);
        Scalar f10 = pull_interior_solid_3d<kMovingWall, 10>(s10, s9, mask, wux, wuy, wuz, rho0, idx, idx - nx + 1);
        Scalar f11 = pull_interior_solid_3d<kMovingWall, 11>(s11, s12, mask, wux, wuy, wuz, rho0, idx, idx - plane - 1);
        Scalar f12 = pull_interior_solid_3d<kMovingWall, 12>(s12, s11, mask, wux, wuy, wuz, rho0, idx, idx + plane + 1);
        Scalar f13 = pull_interior_solid_3d<kMovingWall, 13>(s13, s14, mask, wux, wuy, wuz, rho0, idx, idx + plane - 1);
        Scalar f14 = pull_interior_solid_3d<kMovingWall, 14>(s14, s13, mask, wux, wuy, wuz, rho0, idx, idx - plane + 1);
        Scalar f15 = pull_interior_solid_3d<kMovingWall, 15>(s15, s16, mask, wux, wuy, wuz, rho0, idx, idx - plane - nx);
        Scalar f16 = pull_interior_solid_3d<kMovingWall, 16>(s16, s15, mask, wux, wuy, wuz, rho0, idx, idx + plane + nx);
        Scalar f17 = pull_interior_solid_3d<kMovingWall, 17>(s17, s18, mask, wux, wuy, wuz, rho0, idx, idx + plane - nx);
        Scalar f18 = pull_interior_solid_3d<kMovingWall, 18>(s18, s17, mask, wux, wuy, wuz, rho0, idx, idx - plane + nx);

        Scalar rho, jx, jy, jz;
        compute_macro_3d(
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
            f11, f12, f13, f14, f15, f16, f17, f18, rho, jx, jy, jz);
        if (!std::isfinite(rho) || rho <= Scalar{0}) {
            local_div = 1;
            continue;
        }
        const Scalar inv_rho = Scalar{1} / rho;
        const Scalar ux = jx * inv_rho;
        const Scalar uy = jy * inv_rho;
        const Scalar uz = jz * inv_rho;
        if (!std::isfinite(ux) || !std::isfinite(uy) || !std::isfinite(uz)) {
            local_div = 1;
            continue;
        }

        collide_scalars_3d<kMode>(
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
            f11, f12, f13, f14, f15, f16, f17, f18, rho, ux, uy, uz, x, params);
        store_cell_3d(
            dst_f, idx,
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);
    }
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void epilogue_row_3d(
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
        store_cell_3d(
            dst_f, idx,
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);

        Scalar rho, jx, jy, jz;
        compute_macro_3d(
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
            f11, f12, f13, f14, f15, f16, f17, f18, rho, jx, jy, jz);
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

// Unified persistent-OpenMP 3D driver (kSampleForces == false has zero force-sampling overhead).
// Uses parity-alternating buffers so each hot step requires only a single omp barrier.
template <bool kSampleForces, CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
ForceStats run_fused_driver_3d(
    CpuGrid3D& grid,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams3D& params,
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride,
    std::size_t& step_count,
    bool& diverged) noexcept {
    const std::size_t n_samples = kSampleForces ? (sample_window / sample_stride) : 0;
    const std::size_t settling = kSampleForces ? (total_steps - n_samples * sample_stride) : 0;
    const std::size_t nx = grid.nx;
    const std::size_t ny = grid.ny;
    const std::size_t n_rows = ny * grid.nz;
    const bool periodic = (kBC == BoundaryCondition::Periodic);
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
    double sample_fx = 0.0;
    double sample_fy = 0.0;
    double sample_fz = 0.0;
    double fx_mean = 0.0;
    double fy_mean = 0.0;
    double fz_mean = 0.0;
    double fx_m2 = 0.0;
    double fy_m2 = 0.0;
    double fz_m2 = 0.0;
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
        // 1. Prologue: collide f_curr in-place -> f*(0).
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::size_t r = 0; r < n_rows; ++r) {
            const std::size_t row = r * nx;
            for (std::size_t x = 0; x < nx; ++x) {
                const std::size_t idx = row + x;
                if (grid.mask[idx] == 0) {
                    prologue_collide_cell_3d<kMode>(grid, x, idx, params);
                }
            }
        }

        // 2. Single-pass fused hot loop for steps 1 .. total_steps - 1.
        std::size_t next_sample = settling + sample_stride;
        for (std::size_t s = 1; s < total_steps; ++s) {
            const PopArrays3D& src_f = (((s - 1) & 1U) == 0U) ? grid.f_curr : grid.f_next;
            PopArrays3D& dst_f = (((s - 1) & 1U) == 0U) ? grid.f_next : grid.f_curr;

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
                    double lfx = 0.0;
                    double lfy = 0.0;
                    double lfz = 0.0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                    for (std::size_t r = 0; r < n_rows; ++r) {
                        const auto z = static_cast<std::ptrdiff_t>(r / ny);
                        const auto y = static_cast<std::ptrdiff_t>(r - static_cast<std::size_t>(z) * ny);
                        accumulate_row_force_3d<kMovingWall, /*kFromPostCollision=*/true>(
                            src_f, grid, periodic, rho0, z, y, lfx, lfy, lfz);
                    }
                    if (has_curved) {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                        for (std::size_t m = 0; m < n_curved; ++m) {
                            accumulate_curved_force_delta_3d<kMovingWall, /*kFromPostCollision=*/true>(
                                src_f, grid, m, periodic, rho0, lfx, lfy, lfz);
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
#pragma omp single nowait
#endif
                    {
                        record_welford();
                    }
                    next_sample += sample_stride;
                }
            }

            int local_div = 0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (std::size_t r = 0; r < n_rows; ++r) {
                const auto z = static_cast<std::ptrdiff_t>(r / ny);
                const auto y = static_cast<std::ptrdiff_t>(r - static_cast<std::size_t>(z) * ny);
                fused_row_3d<kMode, kBC, kMovingWall>(
                    src_f, dst_f, grid, rho0, u_inlet, params, z, y, local_div);
            }
            if (has_curved) {
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static) nowait
#endif
                for (std::size_t m = 0; m < n_curved; ++m) {
                    curved_fused_cell_3d<kMode, kBC, kMovingWall>(
                        src_f, dst_f, grid, m, rho0, u_inlet, params, local_div);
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
                    east_outlet_fused_cell_3d<kMode, kBC, kMovingWall>(
                        src_f, dst_f, grid, z, y, rho0, u_inlet, outlet, outlet_sigma, params,
                        local_div);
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
        }

        // 3. Epilogue: restore pre-collision f_next + global rho/u (and record final sample).
        if (step_diverged.load(std::memory_order_relaxed) == 0) {
            const std::size_t last_s = total_steps - 1;
            const PopArrays3D& src_f = ((last_s & 1U) == 0U) ? grid.f_curr : grid.f_next;
            PopArrays3D& dst_f = ((last_s & 1U) == 0U) ? grid.f_next : grid.f_curr;
            int local_div = 0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (std::size_t r = 0; r < n_rows; ++r) {
                const auto z = static_cast<std::ptrdiff_t>(r / ny);
                const auto y = static_cast<std::ptrdiff_t>(r - static_cast<std::size_t>(z) * ny);
                epilogue_row_3d<kBC, kMovingWall>(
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
            if constexpr (kSampleForces) {
#ifdef _OPENMP
#pragma omp barrier
#endif
                if (step_diverged.load(std::memory_order_relaxed) == 0) {
#ifdef _OPENMP
#pragma omp single
#endif
                    {
                        sample_fx = 0.0;
                        sample_fy = 0.0;
                        sample_fz = 0.0;
                    }
                    double lfx = 0.0;
                    double lfy = 0.0;
                    double lfz = 0.0;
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
#pragma omp single nowait
#endif
                    {
                        record_welford();
                    }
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

template <bool kSampleForces, CollisionMode kMode, bool kMovingWall>
ForceStats dispatch_bc_3d(
    CpuGrid3D& grid, BoundaryCondition bc, Scalar rho0, Scalar u_inlet,
    OutletModel outlet, Scalar outlet_sigma,
    const CollideParams3D& params, std::size_t total_steps, std::size_t sample_window,
    std::size_t sample_stride, std::size_t& step_count, bool& diverged) noexcept {
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            return run_fused_driver_3d<kSampleForces, kMode, BoundaryCondition::ChannelFreeSlip, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
        case BoundaryCondition::ChannelNoSlip:
            return run_fused_driver_3d<kSampleForces, kMode, BoundaryCondition::ChannelNoSlip, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
        case BoundaryCondition::Periodic:
            return run_fused_driver_3d<kSampleForces, kMode, BoundaryCondition::Periodic, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
        case BoundaryCondition::ClosedBox:
            return run_fused_driver_3d<kSampleForces, kMode, BoundaryCondition::ClosedBox, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
        case BoundaryCondition::ChannelMovingGround:
            return run_fused_driver_3d<kSampleForces, kMode, BoundaryCondition::ChannelMovingGround, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
    }
    return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
}

template <bool kSampleForces>
ForceStats dispatch_all_3d(
    CpuGrid3D& grid, CollisionMode mode, BoundaryCondition bc, bool has_wall_velocity,
    Scalar rho0, Scalar u_inlet, OutletModel outlet, Scalar outlet_sigma,
    const CollideParams3D& params, std::size_t total_steps,
    std::size_t sample_window, std::size_t sample_stride,
    std::size_t& step_count, bool& diverged) noexcept {
    if (has_wall_velocity) {
        switch (mode) {
            case CollisionMode::Laminar:
                return dispatch_bc_3d<kSampleForces, CollisionMode::Laminar, true>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
            case CollisionMode::Sponge:
                return dispatch_bc_3d<kSampleForces, CollisionMode::Sponge, true>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
            case CollisionMode::Les:
                return dispatch_bc_3d<kSampleForces, CollisionMode::Les, true>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
            case CollisionMode::RR:
                return dispatch_bc_3d<kSampleForces, CollisionMode::RR, true>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
        }
    } else {
        switch (mode) {
            case CollisionMode::Laminar:
                return dispatch_bc_3d<kSampleForces, CollisionMode::Laminar, false>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
            case CollisionMode::Sponge:
                return dispatch_bc_3d<kSampleForces, CollisionMode::Sponge, false>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
            case CollisionMode::Les:
                return dispatch_bc_3d<kSampleForces, CollisionMode::Les, false>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
            case CollisionMode::RR:
                return dispatch_bc_3d<kSampleForces, CollisionMode::RR, false>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged);
        }
    }
    return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
}

} // namespace

void run_fused_steps_3d(
    CpuGrid3D& grid, CollisionMode mode, BoundaryCondition boundary, bool has_wall_velocity,
    Scalar rho0, Scalar u_inlet, OutletModel outlet, Scalar outlet_sigma,
    const CollideParams3D& params, std::size_t n_steps,
    std::size_t& step_count, bool& diverged) noexcept {
    (void)dispatch_all_3d<false>(
        grid, mode, boundary, has_wall_velocity, rho0, u_inlet, outlet, outlet_sigma,
        params, n_steps, 0, 1, step_count, diverged);
}

ForceStats run_fused_step_and_sample_3d(
    CpuGrid3D& grid, CollisionMode mode, BoundaryCondition boundary, bool has_wall_velocity,
    Scalar rho0, Scalar u_inlet, OutletModel outlet, Scalar outlet_sigma,
    const CollideParams3D& params, std::size_t total_steps,
    std::size_t sample_window, std::size_t sample_stride,
    std::size_t& step_count, bool& diverged) noexcept {
    return dispatch_all_3d<true>(
        grid, mode, boundary, has_wall_velocity, rho0, u_inlet, outlet, outlet_sigma,
        params, total_steps, sample_window, sample_stride, step_count, diverged);
}

} // namespace aero_rl::cpu::d3q19
