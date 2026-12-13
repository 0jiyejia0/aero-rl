#include "core/cpu/d3q19/forces.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/cpu/d3q19/curved.hpp"
#include "core/cpu/omp_utils.hpp"

namespace aero_rl::cpu::d3q19 {

namespace {

template <bool kMovingWall, bool kFromPostCollision>
ForceResult compute_obstacle_forces_impl(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool& diverged) noexcept {
    const std::size_t ny = grid.ny;
    const std::size_t n_rows = ny * grid.nz;
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    [[maybe_unused]] const int n_threads =
        choose_omp_threads(grid.num_cells, n_rows, /*is_3d=*/true);

    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) if (n_threads > 1) reduction(+ : fx, fy, fz) schedule(static)
#endif
    for (std::size_t r = 0; r < n_rows; ++r) {
        const auto z = static_cast<std::ptrdiff_t>(r / ny);
        const auto y = static_cast<std::ptrdiff_t>(r - static_cast<std::size_t>(z) * ny);
        accumulate_row_force_3d<kMovingWall, kFromPostCollision>(
            grid.f_curr, grid, periodic, rho0, z, y, fx, fy, fz);
    }
    if (!grid.curved_cells.empty() && (kFromPostCollision || grid.curved_f_star_valid)) {
        for (std::size_t m = 0; m < grid.curved_cells.size(); ++m) {
            accumulate_curved_force_delta_3d<kMovingWall, kFromPostCollision>(
                grid.f_curr, grid, m, periodic, rho0, fx, fy, fz);
        }
    }

    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) {
        diverged = true;
        return ForceResult{0.0, 0.0, 0.0};
    }
    return ForceResult{fx, fy, fz};
}

template <bool kMovingWall>
WrenchResult compute_obstacle_wrench_impl(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    double ref_x,
    double ref_y,
    double ref_z,
    bool& diverged) noexcept {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz = static_cast<std::ptrdiff_t>(grid.nz);
    const std::size_t n_rows = grid.ny * grid.nz;
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    const double rho0_d = static_cast<double>(rho0);
    [[maybe_unused]] const int n_threads =
        choose_omp_threads(grid.num_cells, n_rows, /*is_3d=*/true);

    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    double mx = 0.0;
    double my = 0.0;
    double mz = 0.0;

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) if (n_threads > 1) reduction(+ : fx, fy, fz, mx, my, mz) schedule(static)
#endif
    for (std::size_t r = 0; r < n_rows; ++r) {
        if (grid.row_near_solid[r] == 0) {
            continue;
        }
        const auto z = static_cast<std::ptrdiff_t>(r / grid.ny);
        const auto y = static_cast<std::ptrdiff_t>(r - static_cast<std::size_t>(z) * grid.ny);
        for (std::ptrdiff_t x = 0; x < nx; ++x) {
            const auto cell = static_cast<std::size_t>((z * ny + y) * nx + x);
            if (grid.mask[cell] != 0) {
                continue;
            }
            for (int i = 1; i < kQ; ++i) {
                std::ptrdiff_t nb_x = x + kCx[i];
                std::ptrdiff_t nb_y = y + kCy[i];
                std::ptrdiff_t nb_z = z + kCz[i];
                if (periodic) {
                    nb_x = (nb_x + nx) % nx;
                    nb_y = (nb_y + ny) % ny;
                    nb_z = (nb_z + nz) % nz;
                } else if (nb_x < 0 || nb_x >= nx || nb_y < 0 || nb_y >= ny ||
                           nb_z < 0 || nb_z >= nz) {
                    continue;
                }
                const auto nb_cell = static_cast<std::size_t>((nb_z * ny + nb_y) * nx + nb_x);
                if (grid.mask[nb_cell] == 0) {
                    continue;
                }
                const double cx_d = static_cast<double>(kCx[i]);
                const double cy_d = static_cast<double>(kCy[i]);
                const double cz_d = static_cast<double>(kCz[i]);
                double transfer = 2.0 * static_cast<double>(grid.f_curr[kOpp[i]][cell]);
                if constexpr (kMovingWall) {
                    const double cu_w = cx_d * static_cast<double>(grid.wall_ux[nb_cell]) +
                                        cy_d * static_cast<double>(grid.wall_uy[nb_cell]) +
                                        cz_d * static_cast<double>(grid.wall_uz[nb_cell]);
                    transfer += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
                }
                const double dfx = cx_d * transfer;
                const double dfy = cy_d * transfer;
                const double dfz = cz_d * transfer;
                // Half-way bounce-back wall midpoint x_w = x_f + 0.5 * c_i.
                const double rx = (static_cast<double>(x) + 0.5 * cx_d) - ref_x;
                const double ry = (static_cast<double>(y) + 0.5 * cy_d) - ref_y;
                const double rz = (static_cast<double>(z) + 0.5 * cz_d) - ref_z;
                fx += dfx;
                fy += dfy;
                fz += dfz;
                mx += ry * dfz - rz * dfy;
                my += rz * dfx - rx * dfz;
                mz += rx * dfy - ry * dfx;
            }
        }
    }
    if (!grid.curved_cells.empty() && grid.curved_f_star_valid) {
        for (std::size_t m = 0; m < grid.curved_cells.size(); ++m) {
            accumulate_curved_wrench_delta_3d<kMovingWall>(
                grid.f_curr, grid, m, periodic, rho0, ref_x, ref_y, ref_z,
                fx, fy, fz, mx, my, mz);
        }
    }

    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz) ||
        !std::isfinite(mx) || !std::isfinite(my) || !std::isfinite(mz)) {
        diverged = true;
        return WrenchResult{};
    }
    return WrenchResult{fx, fy, fz, mx, my, mz};
}

template <bool kMovingWall>
std::vector<BodyWrenchResult> compute_obstacle_body_wrenches_impl(
    const CpuGrid3D& grid,
    const std::array<bool, 256>& present_body_ids,
    BoundaryCondition boundary,
    Scalar rho0,
    double ref_x,
    double ref_y,
    double ref_z,
    bool& diverged) {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz = static_cast<std::ptrdiff_t>(grid.nz);
    const std::size_t n_rows = grid.ny * grid.nz;
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    const double rho0_d = static_cast<double>(rho0);
    [[maybe_unused]] const int n_threads =
        choose_omp_threads(grid.num_cells, n_rows, /*is_3d=*/true);

    std::array<std::array<double, 6>, 256> total_w{};

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
#endif
    {
        std::array<std::array<double, 6>, 256> local_w{};
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for (std::size_t r = 0; r < n_rows; ++r) {
            if (grid.row_near_solid[r] == 0) {
                continue;
            }
            const auto z = static_cast<std::ptrdiff_t>(r / grid.ny);
            const auto y = static_cast<std::ptrdiff_t>(r - static_cast<std::size_t>(z) * grid.ny);
            for (std::ptrdiff_t x = 0; x < nx; ++x) {
                const auto cell = static_cast<std::size_t>((z * ny + y) * nx + x);
                if (grid.mask[cell] != 0) {
                    continue;
                }
                for (int i = 1; i < kQ; ++i) {
                    std::ptrdiff_t nb_x = x + kCx[i];
                    std::ptrdiff_t nb_y = y + kCy[i];
                    std::ptrdiff_t nb_z = z + kCz[i];
                    if (periodic) {
                        nb_x = (nb_x + nx) % nx;
                        nb_y = (nb_y + ny) % ny;
                        nb_z = (nb_z + nz) % nz;
                    } else if (nb_x < 0 || nb_x >= nx || nb_y < 0 || nb_y >= ny ||
                               nb_z < 0 || nb_z >= nz) {
                        continue;
                    }
                    const auto nb_cell = static_cast<std::size_t>((nb_z * ny + nb_y) * nx + nb_x);
                    const std::uint8_t bid = grid.mask[nb_cell];
                    if (bid == 0) {
                        continue;
                    }
                    const double cx_d = static_cast<double>(kCx[i]);
                    const double cy_d = static_cast<double>(kCy[i]);
                    const double cz_d = static_cast<double>(kCz[i]);
                    double transfer = 2.0 * static_cast<double>(grid.f_curr[kOpp[i]][cell]);
                    if constexpr (kMovingWall) {
                        const double cu_w = cx_d * static_cast<double>(grid.wall_ux[nb_cell]) +
                                            cy_d * static_cast<double>(grid.wall_uy[nb_cell]) +
                                            cz_d * static_cast<double>(grid.wall_uz[nb_cell]);
                        transfer += 6.0 * static_cast<double>(kW[i]) * rho0_d * cu_w;
                    }
                    const double dfx = cx_d * transfer;
                    const double dfy = cy_d * transfer;
                    const double dfz = cz_d * transfer;
                    const double rx = (static_cast<double>(x) + 0.5 * cx_d) - ref_x;
                    const double ry = (static_cast<double>(y) + 0.5 * cy_d) - ref_y;
                    const double rz = (static_cast<double>(z) + 0.5 * cz_d) - ref_z;
                    auto& bin = local_w[bid];
                    bin[0] += dfx;
                    bin[1] += dfy;
                    bin[2] += dfz;
                    bin[3] += ry * dfz - rz * dfy;
                    bin[4] += rz * dfx - rx * dfz;
                    bin[5] += rx * dfy - ry * dfx;
                }
            }
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        {
            for (std::size_t id = 1; id < 256; ++id) {
                if (present_body_ids[id]) {
                    for (int c = 0; c < 6; ++c) {
                        total_w[id][c] += local_w[id][c];
                    }
                }
            }
        }
    }
    if (!grid.curved_cells.empty() && grid.curved_f_star_valid) {
        for (std::size_t m = 0; m < grid.curved_cells.size(); ++m) {
            accumulate_curved_body_wrench_delta_3d<kMovingWall>(
                grid.f_curr, grid, m, periodic, rho0, ref_x, ref_y, ref_z, total_w);
        }
    }

    std::vector<BodyWrenchResult> out;
    for (std::size_t id = 1; id < 256; ++id) {
        if (!present_body_ids[id]) {
            continue;
        }
        const auto& b = total_w[id];
        if (!std::isfinite(b[0]) || !std::isfinite(b[1]) || !std::isfinite(b[2]) ||
            !std::isfinite(b[3]) || !std::isfinite(b[4]) || !std::isfinite(b[5])) {
            diverged = true;
            return {};
        }
        out.push_back(BodyWrenchResult{
            static_cast<std::uint8_t>(id),
            WrenchResult{b[0], b[1], b[2], b[3], b[4], b[5]},
        });
    }
    return out;
}

} // namespace

ForceResult compute_obstacle_forces(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    bool& diverged,
    bool from_post_collision) noexcept {
    if (from_post_collision) {
        return has_wall_velocity
            ? compute_obstacle_forces_impl<true, true>(grid, boundary, rho0, diverged)
            : compute_obstacle_forces_impl<false, true>(grid, boundary, rho0, diverged);
    }
    return has_wall_velocity
        ? compute_obstacle_forces_impl<true, false>(grid, boundary, rho0, diverged)
        : compute_obstacle_forces_impl<false, false>(grid, boundary, rho0, diverged);
}

WrenchResult compute_obstacle_wrench(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    double ref_z,
    bool& diverged) noexcept {
    return has_wall_velocity
        ? compute_obstacle_wrench_impl<true>(
              grid, boundary, rho0, ref_x, ref_y, ref_z, diverged)
        : compute_obstacle_wrench_impl<false>(
              grid, boundary, rho0, ref_x, ref_y, ref_z, diverged);
}

std::vector<BodyWrenchResult> compute_obstacle_body_wrenches(
    const CpuGrid3D& grid,
    const std::array<bool, 256>& present_body_ids,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity,
    double ref_x,
    double ref_y,
    double ref_z,
    bool& diverged) {
    return has_wall_velocity
        ? compute_obstacle_body_wrenches_impl<true>(
              grid, present_body_ids, boundary, rho0, ref_x, ref_y, ref_z, diverged)
        : compute_obstacle_body_wrenches_impl<false>(
              grid, present_body_ids, boundary, rho0, ref_x, ref_y, ref_z, diverged);
}

} // namespace aero_rl::cpu::d3q19
