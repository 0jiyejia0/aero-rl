#include "core/cpu/d2q9/step_fused.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cpu/d2q9/boundaries.hpp"
#include "core/cpu/d2q9/curved.hpp"
#include "core/cpu/d2q9/forces.hpp"
#include "core/cpu/d2q9/outlet.hpp"
#include "core/cpu/omp_utils.hpp"

namespace aero_rl::cpu {

namespace {

template <CollisionMode kMode>
inline void prologue_collide_cell_2d(
    const CpuGridSlice& grid, std::size_t x, std::size_t idx, const CollideParams& params) noexcept {
    PopArrays2D& f_curr = *grid.f_curr;
    Scalar f0 = f_curr[0][idx];
    Scalar f1 = f_curr[1][idx];
    Scalar f2 = f_curr[2][idx];
    Scalar f3 = f_curr[3][idx];
    Scalar f4 = f_curr[4][idx];
    Scalar f5 = f_curr[5][idx];
    Scalar f6 = f_curr[6][idx];
    Scalar f7 = f_curr[7][idx];
    Scalar f8 = f_curr[8][idx];

    collide_scalars_2d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8,
        grid.rho[idx], grid.ux[idx], grid.uy[idx], x, params);

    f_curr[0][idx] = f0;
    f_curr[1][idx] = f1;
    f_curr[2][idx] = f2;
    f_curr[3][idx] = f3;
    f_curr[4][idx] = f4;
    f_curr[5][idx] = f5;
    f_curr[6][idx] = f6;
    f_curr[7][idx] = f7;
    f_curr[8][idx] = f8;
}

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
inline void fused_boundary_cell_2d(
    const PopArrays2D& src_f,
    PopArrays2D& dst_f,
    const CpuGridSlice& grid,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams& params,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    int& local_div) noexcept {
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto idx = static_cast<std::size_t>(y * nx_s + x);
    if (grid.mask[idx] != 0) {
        return;
    }
    const Scalar* wux = kMovingWall ? grid.wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy : nullptr;

    Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
    pull_and_bc_2d<kBC, kMovingWall>(
        src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx,
        f0, f1, f2, f3, f4, f5, f6, f7, f8);

    const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
    if (!std::isfinite(rho) || rho <= Scalar{0}) {
        local_div = 1;
        return;
    }
    const Scalar inv_rho = Scalar{1} / rho;
    const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
    const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;
    if (!std::isfinite(ux) || !std::isfinite(uy)) {
        local_div = 1;
        return;
    }

    collide_scalars_2d<kMode>(
        f0, f1, f2, f3, f4, f5, f6, f7, f8, rho, ux, uy, static_cast<std::size_t>(x), params);

    dst_f[0][idx] = f0;
    dst_f[1][idx] = f1;
    dst_f[2][idx] = f2;
    dst_f[3][idx] = f3;
    dst_f[4][idx] = f4;
    dst_f[5][idx] = f5;
    dst_f[6][idx] = f6;
    dst_f[7][idx] = f7;
    dst_f[8][idx] = f8;
}

template <CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
inline void fused_row_2d(
    const PopArrays2D& src_f,
    PopArrays2D& dst_f,
    const CpuGridSlice& grid,
    Scalar rho0,
    Scalar u_inlet,
    const CollideParams& params,
    std::ptrdiff_t y,
    int& local_div) noexcept {
    const std::size_t nx = grid.nx;
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);

    if (y == 0 || y == ny_s - 1) {
        for (std::ptrdiff_t x = 0; x < nx_s; ++x) {
            fused_boundary_cell_2d<kMode, kBC, kMovingWall>(
                src_f, dst_f, grid, rho0, u_inlet, params, x, y, local_div);
        }
        return;
    }

    fused_boundary_cell_2d<kMode, kBC, kMovingWall>(
        src_f, dst_f, grid, rho0, u_inlet, params, 0, y, local_div);
    fused_boundary_cell_2d<kMode, kBC, kMovingWall>(
        src_f, dst_f, grid, rho0, u_inlet, params, nx_s - 1, y, local_div);

    const std::size_t row = static_cast<std::size_t>(y) * nx;
    const Scalar* __restrict__ s0 = src_f[0].data();
    const Scalar* __restrict__ s1 = src_f[1].data();
    const Scalar* __restrict__ s2 = src_f[2].data();
    const Scalar* __restrict__ s3 = src_f[3].data();
    const Scalar* __restrict__ s4 = src_f[4].data();
    const Scalar* __restrict__ s5 = src_f[5].data();
    const Scalar* __restrict__ s6 = src_f[6].data();
    const Scalar* __restrict__ s7 = src_f[7].data();
    const Scalar* __restrict__ s8 = src_f[8].data();
    Scalar* __restrict__ d0 = dst_f[0].data();
    Scalar* __restrict__ d1 = dst_f[1].data();
    Scalar* __restrict__ d2 = dst_f[2].data();
    Scalar* __restrict__ d3 = dst_f[3].data();
    Scalar* __restrict__ d4 = dst_f[4].data();
    Scalar* __restrict__ d5 = dst_f[5].data();
    Scalar* __restrict__ d6 = dst_f[6].data();
    Scalar* __restrict__ d7 = dst_f[7].data();
    Scalar* __restrict__ d8 = dst_f[8].data();

    if (grid.row_near_solid[static_cast<std::size_t>(y)] == 0) {
        // Pure-fluid interior fast path: zero mask/outer-BC branches for SIMD auto-vectorization.
        // IEEE-754 (v - v == 0) detects NaN/Inf without libm calls that block vectorization.
        int row_bad = 0;
        for (std::size_t x = 1; x + 1 < nx; ++x) {
            const std::size_t idx = row + x;
            Scalar f0 = s0[idx];
            Scalar f1 = s1[idx - 1];
            Scalar f2 = s2[idx - nx];
            Scalar f3 = s3[idx + 1];
            Scalar f4 = s4[idx + nx];
            Scalar f5 = s5[idx - nx - 1];
            Scalar f6 = s6[idx - nx + 1];
            Scalar f7 = s7[idx + nx + 1];
            Scalar f8 = s8[idx + nx - 1];

            const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
            const bool rho_ok = (rho > Scalar{0}) && ((rho - rho) == Scalar{0});
            const Scalar inv_rho = Scalar{1} / (rho_ok ? rho : Scalar{1});
            const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
            const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;
            const bool u_ok = ((ux - ux) == Scalar{0}) && ((uy - uy) == Scalar{0});
            row_bad |= static_cast<int>(!(rho_ok && u_ok));

            collide_scalars_2d<kMode>(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho, ux, uy, x, params);

            d0[idx] = f0;
            d1[idx] = f1;
            d2[idx] = f2;
            d3[idx] = f3;
            d4[idx] = f4;
            d5[idx] = f5;
            d6[idx] = f6;
            d7[idx] = f7;
            d8[idx] = f8;
        }
        if (row_bad != 0) {
            local_div = 1;
        }
        return;
    }

    const std::uint8_t* __restrict__ mask = grid.mask;
    const Scalar* __restrict__ wux = kMovingWall ? grid.wall_ux : nullptr;
    const Scalar* __restrict__ wuy = kMovingWall ? grid.wall_uy : nullptr;

    for (std::size_t x = 1; x + 1 < nx; ++x) {
        const std::size_t idx = row + x;
        if (mask[idx] != 0) {
            continue;
        }
        Scalar f0 = s0[idx];
        Scalar f1 = pull_interior_solid_2d<kMovingWall, 1>(s1, s3, mask, wux, wuy, rho0, idx, idx - 1);
        Scalar f2 = pull_interior_solid_2d<kMovingWall, 2>(s2, s4, mask, wux, wuy, rho0, idx, idx - nx);
        Scalar f3 = pull_interior_solid_2d<kMovingWall, 3>(s3, s1, mask, wux, wuy, rho0, idx, idx + 1);
        Scalar f4 = pull_interior_solid_2d<kMovingWall, 4>(s4, s2, mask, wux, wuy, rho0, idx, idx + nx);
        Scalar f5 = pull_interior_solid_2d<kMovingWall, 5>(s5, s7, mask, wux, wuy, rho0, idx, idx - nx - 1);
        Scalar f6 = pull_interior_solid_2d<kMovingWall, 6>(s6, s8, mask, wux, wuy, rho0, idx, idx - nx + 1);
        Scalar f7 = pull_interior_solid_2d<kMovingWall, 7>(s7, s5, mask, wux, wuy, rho0, idx, idx + nx + 1);
        Scalar f8 = pull_interior_solid_2d<kMovingWall, 8>(s8, s6, mask, wux, wuy, rho0, idx, idx + nx - 1);

        const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
        if (!std::isfinite(rho) || rho <= Scalar{0}) {
            local_div = 1;
            continue;
        }
        const Scalar inv_rho = Scalar{1} / rho;
        const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
        const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;
        if (!std::isfinite(ux) || !std::isfinite(uy)) {
            local_div = 1;
            continue;
        }

        collide_scalars_2d<kMode>(f0, f1, f2, f3, f4, f5, f6, f7, f8, rho, ux, uy, x, params);

        d0[idx] = f0;
        d1[idx] = f1;
        d2[idx] = f2;
        d3[idx] = f3;
        d4[idx] = f4;
        d5[idx] = f5;
        d6[idx] = f6;
        d7[idx] = f7;
        d8[idx] = f8;
    }
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void epilogue_row_2d(
    const PopArrays2D& src_f,
    PopArrays2D& dst_f,
    const CpuGridSlice& grid,
    Scalar rho0,
    Scalar u_inlet,
    std::ptrdiff_t y,
    int& local_div) noexcept {
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const Scalar* wux = kMovingWall ? grid.wall_ux : nullptr;
    const Scalar* wuy = kMovingWall ? grid.wall_uy : nullptr;

    for (std::ptrdiff_t x = 0; x < nx_s; ++x) {
        const auto idx = static_cast<std::size_t>(y * nx_s + x);
        if (grid.mask[idx] != 0) {
            grid.rho[idx] = rho0;
            grid.ux[idx] = Scalar{0};
            grid.uy[idx] = Scalar{0};
            continue;
        }
        Scalar f0, f1, f2, f3, f4, f5, f6, f7, f8;
        pull_and_bc_2d<kBC, kMovingWall>(
            src_f, grid.mask, wux, wuy, rho0, u_inlet, nx_s, ny_s, x, y, idx,
            f0, f1, f2, f3, f4, f5, f6, f7, f8);

        dst_f[0][idx] = f0;
        dst_f[1][idx] = f1;
        dst_f[2][idx] = f2;
        dst_f[3][idx] = f3;
        dst_f[4][idx] = f4;
        dst_f[5][idx] = f5;
        dst_f[6][idx] = f6;
        dst_f[7][idx] = f7;
        dst_f[8][idx] = f8;

        const Scalar rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
        if (!std::isfinite(rho) || rho <= Scalar{0}) {
            grid.rho[idx] = rho;
            grid.ux[idx] = Scalar{0};
            grid.uy[idx] = Scalar{0};
            local_div = 1;
            continue;
        }
        const Scalar inv_rho = Scalar{1} / rho;
        const Scalar ux = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_rho;
        const Scalar uy = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_rho;
        grid.rho[idx] = rho;
        grid.ux[idx] = ux;
        grid.uy[idx] = uy;
        if (!std::isfinite(ux) || !std::isfinite(uy)) {
            local_div = 1;
        }
    }
}

// Unified persistent-OpenMP driver (kSampleForces == false has zero force-sampling overhead).
// Uses parity-alternating buffers so each hot step requires only a single omp barrier.
template <bool kSampleForces, CollisionMode kMode, BoundaryCondition kBC, bool kMovingWall>
ForceStats run_fused_driver_2d(
    const CpuGridSlice& grid,
    Scalar rho0,
    Scalar u_inlet,
    OutletModel outlet,
    Scalar outlet_sigma,
    const CollideParams& params,
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride,
    std::size_t& step_count,
    bool& diverged,
    bool use_omp) noexcept {
    const std::size_t n_samples = kSampleForces ? (sample_window / sample_stride) : 0;
    const std::size_t settling = kSampleForces ? (total_steps - n_samples * sample_stride) : 0;
    const std::size_t nx = grid.nx;
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const bool periodic = (kBC == BoundaryCondition::Periodic);
    const std::size_t n_curved = grid.curved_cell_count;
    const bool has_curved = (n_curved > 0);
    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip ||
         kBC == BoundaryCondition::ChannelNoSlip ||
         kBC == BoundaryCondition::ChannelMovingGround);
    const bool has_custom_outlet = kIsChannel && (outlet != OutletModel::ZouHePressure);
    [[maybe_unused]] const int n_threads =
        use_omp ? choose_omp_threads(grid.num_cells, grid.ny, /*is_3d=*/false) : 1;

    std::atomic<int> step_diverged{0};
    std::size_t steps_completed = total_steps;
    double sample_fx = 0.0;
    double sample_fy = 0.0;
    double fx_mean = 0.0;
    double fy_mean = 0.0;
    double fx_m2 = 0.0;
    double fy_m2 = 0.0;
    std::size_t sample_k = 0;

    auto record_welford = [&]() noexcept {
        if (!std::isfinite(sample_fx) || !std::isfinite(sample_fy)) {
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
    };

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
    {
        // 1. Prologue: collide f_curr in-place -> f*(0).
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * nx;
            for (std::size_t x = 0; x < nx; ++x) {
                const std::size_t idx = row + x;
                if (grid.mask[idx] == 0) {
                    prologue_collide_cell_2d<kMode>(grid, x, idx, params);
                }
            }
        }

        // 2. Single-pass fused hot loop for steps 1 .. total_steps - 1.
        std::size_t next_sample = settling + sample_stride;
        for (std::size_t s = 1; s < total_steps; ++s) {
            const PopArrays2D& src_f = (((s - 1) & 1U) == 0U) ? *grid.f_curr : *grid.f_next;
            PopArrays2D& dst_f = (((s - 1) & 1U) == 0U) ? *grid.f_next : *grid.f_curr;

            if constexpr (kSampleForces) {
                if (s == next_sample) {
#ifdef _OPENMP
#pragma omp single
#endif
                    {
                        sample_fx = 0.0;
                        sample_fy = 0.0;
                    }
                    double lfx = 0.0;
                    double lfy = 0.0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                    for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
                        accumulate_row_force_2d<kMovingWall, /*kFromPostCollision=*/true>(
                            src_f, grid, periodic, rho0, y, lfx, lfy);
                    }
                    if (has_curved) {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                        for (std::size_t m = 0; m < n_curved; ++m) {
                            accumulate_curved_force_delta_2d<kMovingWall, /*kFromPostCollision=*/true>(
                                src_f, grid, m, periodic, rho0, lfx, lfy);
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
            for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
                fused_row_2d<kMode, kBC, kMovingWall>(
                    src_f, dst_f, grid, rho0, u_inlet, params, y, local_div);
            }
            if (has_curved) {
                // Barrier prevents race between bulk row writes and sparse near-wall overwrites.
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static) nowait
#endif
                for (std::size_t m = 0; m < n_curved; ++m) {
                    curved_fused_cell_2d<kMode, kBC, kMovingWall>(
                        src_f, dst_f, grid, m, rho0, u_inlet, params, local_div);
                }
            }
            if (has_custom_outlet) {
                // Sparse east-column overwrite (x = nx - 1) reading untouched post-collision src_f.
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static) nowait
#endif
                for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
                    east_outlet_fused_cell_2d<kMode, kBC, kMovingWall>(
                        src_f, dst_f, grid, y, rho0, u_inlet, outlet, outlet_sigma, params,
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
            const PopArrays2D& src_f = ((last_s & 1U) == 0U) ? *grid.f_curr : *grid.f_next;
            PopArrays2D& dst_f = ((last_s & 1U) == 0U) ? *grid.f_next : *grid.f_curr;
            int local_div = 0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
                epilogue_row_2d<kBC, kMovingWall>(src_f, dst_f, grid, rho0, u_inlet, y, local_div);
            }
            if (has_curved) {
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static) nowait
#endif
                for (std::size_t m = 0; m < n_curved; ++m) {
                    curved_epilogue_cell_2d<kBC, kMovingWall>(
                        src_f, dst_f, grid, m, rho0, u_inlet, local_div);
                }
            }
            if (has_custom_outlet) {
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static) nowait
#endif
                for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
                    east_outlet_epilogue_cell_2d<kBC, kMovingWall>(
                        src_f, dst_f, grid, y, rho0, u_inlet, outlet, outlet_sigma, local_div);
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
                    }
                    double lfx = 0.0;
                    double lfy = 0.0;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                    for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
                        accumulate_row_force_2d<kMovingWall, /*kFromPostCollision=*/false>(
                            dst_f, grid, periodic, rho0, y, lfx, lfy);
                    }
                    if (has_curved) {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                        for (std::size_t m = 0; m < n_curved; ++m) {
                            accumulate_curved_force_delta_2d<kMovingWall, /*kFromPostCollision=*/false>(
                                dst_f, grid, m, periodic, rho0, lfx, lfy);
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
        if (!std::isfinite(fx_mean) || !std::isfinite(fy_mean) ||
            !std::isfinite(fx_rms) || !std::isfinite(fy_rms)) {
            diverged = true;
            return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
        }
        return ForceStats{fx_mean, fy_mean, 0.0, fx_rms, fy_rms, 0.0, n_samples, false};
    }
}

template <bool kSampleForces, CollisionMode kMode, bool kMovingWall>
ForceStats dispatch_bc_2d(
    const CpuGridSlice& grid, BoundaryCondition bc, Scalar rho0, Scalar u_inlet,
    OutletModel outlet, Scalar outlet_sigma,
    const CollideParams& params, std::size_t total_steps, std::size_t sample_window,
    std::size_t sample_stride, std::size_t& step_count, bool& diverged, bool use_omp) noexcept {
    switch (bc) {
        case BoundaryCondition::ChannelFreeSlip:
            return run_fused_driver_2d<kSampleForces, kMode, BoundaryCondition::ChannelFreeSlip, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
        case BoundaryCondition::ChannelNoSlip:
            return run_fused_driver_2d<kSampleForces, kMode, BoundaryCondition::ChannelNoSlip, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
        case BoundaryCondition::Periodic:
            return run_fused_driver_2d<kSampleForces, kMode, BoundaryCondition::Periodic, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
        case BoundaryCondition::ClosedBox:
            return run_fused_driver_2d<kSampleForces, kMode, BoundaryCondition::ClosedBox, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
        case BoundaryCondition::ChannelMovingGround:
            return run_fused_driver_2d<kSampleForces, kMode, BoundaryCondition::ChannelMovingGround, kMovingWall>(
                grid, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
    }
    return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
}

template <bool kSampleForces>
ForceStats dispatch_all_2d(
    const CpuGridSlice& grid, CollisionMode mode, BoundaryCondition bc, bool has_wall_velocity,
    Scalar rho0, Scalar u_inlet, OutletModel outlet, Scalar outlet_sigma,
    const CollideParams& params, std::size_t total_steps,
    std::size_t sample_window, std::size_t sample_stride,
    std::size_t& step_count, bool& diverged, bool use_omp) noexcept {
    if (has_wall_velocity) {
        switch (mode) {
            case CollisionMode::Laminar:
                return dispatch_bc_2d<kSampleForces, CollisionMode::Laminar, true>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
            case CollisionMode::Sponge:
                return dispatch_bc_2d<kSampleForces, CollisionMode::Sponge, true>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
            case CollisionMode::Les:
                return dispatch_bc_2d<kSampleForces, CollisionMode::Les, true>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
            case CollisionMode::RR:
                return dispatch_bc_2d<kSampleForces, CollisionMode::RR, true>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
        }
    } else {
        switch (mode) {
            case CollisionMode::Laminar:
                return dispatch_bc_2d<kSampleForces, CollisionMode::Laminar, false>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
            case CollisionMode::Sponge:
                return dispatch_bc_2d<kSampleForces, CollisionMode::Sponge, false>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
            case CollisionMode::Les:
                return dispatch_bc_2d<kSampleForces, CollisionMode::Les, false>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
            case CollisionMode::RR:
                return dispatch_bc_2d<kSampleForces, CollisionMode::RR, false>(
                    grid, bc, rho0, u_inlet, outlet, outlet_sigma, params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
        }
    }
    return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
}

} // namespace

void run_fused_steps_2d(
    CpuGridSlice grid, CollisionMode mode, BoundaryCondition boundary, bool has_wall_velocity,
    Scalar rho0, Scalar u_inlet, OutletModel outlet, Scalar outlet_sigma,
    const CollideParams& params, std::size_t n_steps,
    std::size_t& step_count, bool& diverged, bool use_omp) noexcept {
    (void)dispatch_all_2d<false>(
        grid, mode, boundary, has_wall_velocity, rho0, u_inlet, outlet, outlet_sigma,
        params, n_steps, 0, 1, step_count, diverged, use_omp);
}

ForceStats run_fused_step_and_sample_2d(
    CpuGridSlice grid, CollisionMode mode, BoundaryCondition boundary, bool has_wall_velocity,
    Scalar rho0, Scalar u_inlet, OutletModel outlet, Scalar outlet_sigma,
    const CollideParams& params, std::size_t total_steps,
    std::size_t sample_window, std::size_t sample_stride,
    std::size_t& step_count, bool& diverged, bool use_omp) noexcept {
    return dispatch_all_2d<true>(
        grid, mode, boundary, has_wall_velocity, rho0, u_inlet, outlet, outlet_sigma,
        params, total_steps, sample_window, sample_stride, step_count, diverged, use_omp);
}

} // namespace aero_rl::cpu
