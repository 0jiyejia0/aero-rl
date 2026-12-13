#include "core/cpu/d2q9/forces.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/cpu/d2q9/curved.hpp"
#include "core/cpu/omp_utils.hpp"

namespace aero_rl::cpu {

namespace {

template <bool kMovingWall, bool kFromPostCollision>
ForceResult compute_obstacle_forces_impl(
    const CpuGridSlice& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool& diverged,
    bool use_omp) noexcept {
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    [[maybe_unused]] const int n_threads =
        use_omp ? choose_omp_threads(grid.num_cells, grid.ny, /*is_3d=*/false) : 1;

    double fx = 0.0;
    double fy = 0.0;

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) if (n_threads > 1) reduction(+ : fx, fy) schedule(static)
#endif
    for (std::ptrdiff_t y = 0; y < ny; ++y) {
        accumulate_row_force_2d<kMovingWall, kFromPostCollision>(
            *grid.f_curr, grid, periodic, rho0, y, fx, fy);
    }
    if (grid.curved_cell_count > 0 && grid.curved_f_star_out != nullptr) {
        for (std::size_t m = 0; m < grid.curved_cell_count; ++m) {
            accumulate_curved_force_delta_2d<kMovingWall, kFromPostCollision>(
                *grid.f_curr, grid, m, periodic, rho0, fx, fy);
        }
    }

    if (!std::isfinite(fx) || !std::isfinite(fy)) {
        diverged = true;
        return ForceResult{0.0, 0.0};
    }
    return ForceResult{fx, fy};
}

template <bool kMovingWall>
WrenchResult compute_obstacle_wrench_impl(
    const CpuGridSlice& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    double ref_x,
    double ref_y,
    bool& diverged,
    bool use_omp) noexcept {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    const double rho0_d = static_cast<double>(rho0);
    const PopArrays2D& f_buf = *grid.f_curr;
    [[maybe_unused]] const int n_threads =
        use_omp ? choose_omp_threads(grid.num_cells, grid.ny, /*is_3d=*/false) : 1;

    double fx = 0.0;
    double fy = 0.0;
    double mz = 0.0;

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) if (n_threads > 1) reduction(+ : fx, fy, mz) schedule(static)
#endif
    for (std::ptrdiff_t y = 0; y < ny; ++y) {
        if (grid.row_near_solid[static_cast<std::size_t>(y)] == 0) {
            continue;
        }
        for (std::ptrdiff_t x = 0; x < nx; ++x) {
            const auto cell = static_cast<std::size_t>(y * nx + x);
            if (grid.mask[cell] != 0) {
                continue;
            }
            for (int i = 1; i < kQ; ++i) {
                std::ptrdiff_t nb_x = x + kCx[i];
                std::ptrdiff_t nb_y = y + kCy[i];
                if (periodic) {
                    nb_x = (nb_x + nx) % nx;
                    nb_y = (nb_y + ny) % ny;
                } else if (nb_x < 0 || nb_x >= nx || nb_y < 0 || nb_y >= ny) {
                    continue;
                }
                const auto nb_cell = static_cast<std::size_t>(nb_y * nx + nb_x);
                if (grid.mask[nb_cell] == 0) {
                    continue;
                }
                const double cx_d = static_cast<double>(kCx[i]);
                const double cy_d = static_cast<double>(kCy[i]);
                double transfer = 2.0 * static_cast<double>(f_buf[kOpp[i]][cell]);
                if constexpr (kMovingWall) {
                    const double cu_w = cx_d * static_cast<double>(grid.wall_ux[nb_cell]) +
                                        cy_d * static_cast<double>(grid.wall_uy[nb_cell]);
                    transfer += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
                }
                const double dfx = cx_d * transfer;
                const double dfy = cy_d * transfer;
                // Half-way bounce-back wall midpoint x_w = x_f + 0.5 * c_i.
                const double rx = (static_cast<double>(x) + 0.5 * cx_d) - ref_x;
                const double ry = (static_cast<double>(y) + 0.5 * cy_d) - ref_y;
                fx += dfx;
                fy += dfy;
                mz += rx * dfy - ry * dfx;
            }
        }
    }
    if (grid.curved_cell_count > 0 && grid.curved_f_star_out != nullptr) {
        for (std::size_t m = 0; m < grid.curved_cell_count; ++m) {
            accumulate_curved_wrench_delta_2d<kMovingWall>(
                f_buf, grid, m, periodic, rho0, ref_x, ref_y, fx, fy, mz);
        }
    }

    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(mz)) {
        diverged = true;
        return WrenchResult{};
    }
    return WrenchResult{fx, fy, 0.0, 0.0, 0.0, mz};
}

template <bool kMovingWall>
std::vector<BodyWrenchResult> compute_obstacle_body_wrenches_impl(
    const CpuGridSlice& grid,
    const std::array<bool, 256>& present_body_ids,
    BoundaryCondition boundary,
    Scalar rho0,
    double ref_x,
    double ref_y,
    bool& diverged,
    bool use_omp) {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    const double rho0_d = static_cast<double>(rho0);
    const PopArrays2D& f_buf = *grid.f_curr;
    [[maybe_unused]] const int n_threads =
        use_omp ? choose_omp_threads(grid.num_cells, grid.ny, /*is_3d=*/false) : 1;

    std::array<std::array<double, 3>, 256> total_w{};

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
    {
        std::array<std::array<double, 3>, 256> local_w{};
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for (std::ptrdiff_t y = 0; y < ny; ++y) {
            if (grid.row_near_solid[static_cast<std::size_t>(y)] == 0) {
                continue;
            }
            for (std::ptrdiff_t x = 0; x < nx; ++x) {
                const auto cell = static_cast<std::size_t>(y * nx + x);
                if (grid.mask[cell] != 0) {
                    continue;
                }
                for (int i = 1; i < kQ; ++i) {
                    std::ptrdiff_t nb_x = x + kCx[i];
                    std::ptrdiff_t nb_y = y + kCy[i];
                    if (periodic) {
                        nb_x = (nb_x + nx) % nx;
                        nb_y = (nb_y + ny) % ny;
                    } else if (nb_x < 0 || nb_x >= nx || nb_y < 0 || nb_y >= ny) {
                        continue;
                    }
                    const auto nb_cell = static_cast<std::size_t>(nb_y * nx + nb_x);
                    const std::uint8_t bid = grid.mask[nb_cell];
                    if (bid == 0) {
                        continue;
                    }
                    const double cx_d = static_cast<double>(kCx[i]);
                    const double cy_d = static_cast<double>(kCy[i]);
                    double transfer = 2.0 * static_cast<double>(f_buf[kOpp[i]][cell]);
                    if constexpr (kMovingWall) {
                        const double cu_w = cx_d * static_cast<double>(grid.wall_ux[nb_cell]) +
                                            cy_d * static_cast<double>(grid.wall_uy[nb_cell]);
                        transfer += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
                    }
                    const double dfx = cx_d * transfer;
                    const double dfy = cy_d * transfer;
                    const double rx = (static_cast<double>(x) + 0.5 * cx_d) - ref_x;
                    const double ry = (static_cast<double>(y) + 0.5 * cy_d) - ref_y;
                    auto& bin = local_w[bid];
                    bin[0] += dfx;
                    bin[1] += dfy;
                    bin[2] += rx * dfy - ry * dfx;
                }
            }
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        {
            for (std::size_t id = 1; id < 256; ++id) {
                if (present_body_ids[id]) {
                    total_w[id][0] += local_w[id][0];
                    total_w[id][1] += local_w[id][1];
                    total_w[id][2] += local_w[id][2];
                }
            }
        }
    }
    if (grid.curved_cell_count > 0 && grid.curved_f_star_out != nullptr) {
        for (std::size_t m = 0; m < grid.curved_cell_count; ++m) {
            accumulate_curved_body_wrench_delta_2d<kMovingWall>(
                f_buf, grid, m, periodic, rho0, ref_x, ref_y, total_w);
        }
    }

    std::vector<BodyWrenchResult> out;
    for (std::size_t id = 1; id < 256; ++id) {
        if (!present_body_ids[id]) {
            continue;
        }
        const double fx = total_w[id][0];
        const double fy = total_w[id][1];
        const double mz = total_w[id][2];
        if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(mz)) {
            diverged = true;
            return {};
        }
        out.push_back(BodyWrenchResult{
            static_cast<std::uint8_t>(id),
            WrenchResult{fx, fy, 0.0, 0.0, 0.0, mz},
        });
    }
    return out;
}

} // namespace

ForceResult compute_obstacle_forces(
    const CpuGridSlice& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool& diverged,
    bool from_post_collision,
    bool use_omp) noexcept {
    if (from_post_collision) {
        return has_wall_velocity
            ? compute_obstacle_forces_impl<true, true>(grid, boundary, rho0, diverged, use_omp)
            : compute_obstacle_forces_impl<false, true>(grid, boundary, rho0, diverged, use_omp);
    }
    return has_wall_velocity
        ? compute_obstacle_forces_impl<true, false>(grid, boundary, rho0, diverged, use_omp)
        : compute_obstacle_forces_impl<false, false>(grid, boundary, rho0, diverged, use_omp);
}

WrenchResult compute_obstacle_wrench(
    const CpuGridSlice& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    bool& diverged,
    bool use_omp) noexcept {
    return has_wall_velocity
        ? compute_obstacle_wrench_impl<true>(grid, boundary, rho0, ref_x, ref_y, diverged, use_omp)
        : compute_obstacle_wrench_impl<false>(grid, boundary, rho0, ref_x, ref_y, diverged, use_omp);
}

std::vector<BodyWrenchResult> compute_obstacle_body_wrenches(
    const CpuGridSlice& grid,
    const std::array<bool, 256>& present_body_ids,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    bool& diverged,
    bool use_omp) {
    return has_wall_velocity
        ? compute_obstacle_body_wrenches_impl<true>(
              grid, present_body_ids, boundary, rho0, ref_x, ref_y, diverged, use_omp)
        : compute_obstacle_body_wrenches_impl<false>(
              grid, present_body_ids, boundary, rho0, ref_x, ref_y, diverged, use_omp);
}

} // namespace aero_rl::cpu
