#include "core/cpu/d3q19/boundaries.hpp"

#include <cstddef>

namespace aero_rl::cpu::d3q19 {

namespace {

// Pull one population arriving at fluid cell (x, y, z) along direction i from upstream neighbor.
// Handles solid obstacles via half-way bounce-back (+ optional Ladd moving-wall term).
template <bool kMovingWall>
Scalar pull_population(
    const CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::ptrdiff_t z,
    std::size_t dst,
    int i) noexcept {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz = static_cast<std::ptrdiff_t>(grid.nz);
    std::ptrdiff_t sx = x - kCx[i];
    std::ptrdiff_t sy = y - kCy[i];
    std::ptrdiff_t sz = z - kCz[i];

    if (boundary == BoundaryCondition::Periodic) {
        sx = (sx + nx) % nx;
        sy = (sy + ny) % ny;
        sz = (sz + nz) % nz;
    } else if (boundary == BoundaryCondition::ClosedBox) {
        if (sx < 0 || sx >= nx || sy < 0 || sy >= ny || sz < 0 || sz >= nz) {
            return grid.f_curr[kOpp[i]][dst];
        }
    } else {
        // Channel modes: West/East out-of-bounds entries are overwritten by Hecht-Harting BCs.
        if (sx < 0 || sx >= nx) {
            return grid.f_curr[i][dst];
        }
        if (sy < 0 || sy >= ny || sz < 0 || sz >= nz) {
            if (boundary == BoundaryCondition::ChannelNoSlip) {
                return grid.f_curr[kOpp[i]][dst];
            }
            // Half-way specular free-slip on y/z lateral faces and double reflection on y+z edges.
            int pull_dir = i;
            if (sy < 0 || sy >= ny) {
                sy = y;
                pull_dir = kFlipY[pull_dir];
            }
            if (sz < 0 || sz >= nz) {
                sz = z;
                pull_dir = kFlipZ[pull_dir];
            }
            const auto slip_src = static_cast<std::size_t>((sz * ny + sy) * nx + sx);
            return (grid.mask[slip_src] != 0)
                       ? grid.f_curr[kOpp[i]][dst]
                       : grid.f_curr[pull_dir][slip_src];
        }
    }

    const auto src = static_cast<std::size_t>((sz * ny + sy) * nx + sx);
    if (grid.mask[src] != 0) {
        Scalar f_val = grid.f_curr[kOpp[i]][dst];
        if constexpr (kMovingWall) {
            // Ladd (1994) moving-wall correction using fixed rho0 (exact ZNMF for symmetric jets).
            const Scalar cu_w = static_cast<Scalar>(kCx[i]) * grid.wall_ux[src] +
                                static_cast<Scalar>(kCy[i]) * grid.wall_uy[src] +
                                static_cast<Scalar>(kCz[i]) * grid.wall_uz[src];
            f_val += Scalar{6} * kW[i] * rho0 * cu_w;
        }
        return f_val;
    }
    return grid.f_curr[i][src];
}

template <bool kMovingWall>
void stream_grid_impl(CpuGrid3D& grid, BoundaryCondition boundary, Scalar rho0) noexcept {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz = static_cast<std::ptrdiff_t>(grid.nz);

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (std::ptrdiff_t z = 0; z < nz; ++z) {
        for (std::ptrdiff_t y = 0; y < ny; ++y) {
            for (std::ptrdiff_t x = 0; x < nx; ++x) {
                const auto dst = static_cast<std::size_t>((z * ny + y) * nx + x);
                if (grid.mask[dst] != 0) {
                    continue;
                }
                grid.f_next[0][dst] = grid.f_curr[0][dst];
                for (int i = 1; i < kQ; ++i) {
                    grid.f_next[i][dst] =
                        pull_population<kMovingWall>(grid, boundary, rho0, x, y, z, dst, i);
                }
            }
        }
    }
}

} // namespace

void stream_grid(
    CpuGrid3D& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity) noexcept {
    if (has_wall_velocity) {
        stream_grid_impl<true>(grid, boundary, rho0);
    } else {
        stream_grid_impl<false>(grid, boundary, rho0);
    }
}

void apply_west_inlet(CpuGrid3D& grid, Scalar u_inlet) noexcept {
    // Hecht & Harting (2010) 3D Zou-He velocity inlet at x = 0: u = (u_inlet, 0, 0).
    // Reconstructs incoming cx = +1 populations {1, 7, 9, 11, 13} from known cx = 0 and cx = -1.
    const Scalar inv_one_minus_u = Scalar{1} / (Scalar{1} - u_inlet);

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (std::size_t z = 0; z < grid.nz; ++z) {
        for (std::size_t y = 0; y < grid.ny; ++y) {
            const std::size_t idx = grid.idx(0, y, z);
            if (grid.mask[idx] != 0) {
                continue;
            }
            const Scalar f0 = grid.f_next[0][idx];
            const Scalar f2 = grid.f_next[2][idx];
            const Scalar f3 = grid.f_next[3][idx];
            const Scalar f4 = grid.f_next[4][idx];
            const Scalar f5 = grid.f_next[5][idx];
            const Scalar f6 = grid.f_next[6][idx];
            const Scalar f8 = grid.f_next[8][idx];
            const Scalar f10 = grid.f_next[10][idx];
            const Scalar f12 = grid.f_next[12][idx];
            const Scalar f14 = grid.f_next[14][idx];
            const Scalar f15 = grid.f_next[15][idx];
            const Scalar f16 = grid.f_next[16][idx];
            const Scalar f17 = grid.f_next[17][idx];
            const Scalar f18 = grid.f_next[18][idx];

            // Group same-magnitude face/edge terms before adding f0 to prevent float32 sum bias.
            const Scalar s0 = f0 + (((f3 + f4) + (f5 + f6)) + ((f15 + f16) + (f17 + f18)));
            const Scalar s_minus = f2 + ((f8 + f10) + (f12 + f14));
            const Scalar rho_w = (s0 + Scalar{2} * s_minus) * inv_one_minus_u;
            const Scalar rho_u = rho_w * u_inlet;

            // Transverse cx = 0 momentum corrections enforce exact u_y = u_z = 0.
            const Scalar ny_corr = Scalar{0.5f} * ((f3 + f15 + f17) - (f4 + f16 + f18));
            const Scalar nz_corr = Scalar{0.5f} * ((f5 + f15 + f18) - (f6 + f16 + f17));

            grid.f_next[1][idx] = f2 + (Scalar{1} / Scalar{3}) * rho_u;
            grid.f_next[7][idx] = f8 + (Scalar{1} / Scalar{6}) * rho_u - ny_corr;
            grid.f_next[9][idx] = f10 + (Scalar{1} / Scalar{6}) * rho_u + ny_corr;
            grid.f_next[11][idx] = f12 + (Scalar{1} / Scalar{6}) * rho_u - nz_corr;
            grid.f_next[13][idx] = f14 + (Scalar{1} / Scalar{6}) * rho_u + nz_corr;
        }
    }
}

void apply_east_outlet(CpuGrid3D& grid, Scalar rho0) noexcept {
    // Hecht & Harting (2010) 3D Zou-He constant-pressure outlet at x = nx - 1: rho = rho0, uy = uz = 0.
    // Reconstructs incoming cx = -1 populations {2, 8, 10, 12, 14} from known cx = 0 and cx = +1.
    const std::size_t x_out = grid.nx - 1;
    const Scalar inv_rho0 = Scalar{1} / rho0;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (std::size_t z = 0; z < grid.nz; ++z) {
        for (std::size_t y = 0; y < grid.ny; ++y) {
            const std::size_t idx = grid.idx(x_out, y, z);
            if (grid.mask[idx] != 0) {
                continue;
            }
            const Scalar f0 = grid.f_next[0][idx];
            const Scalar f1 = grid.f_next[1][idx];
            const Scalar f3 = grid.f_next[3][idx];
            const Scalar f4 = grid.f_next[4][idx];
            const Scalar f5 = grid.f_next[5][idx];
            const Scalar f6 = grid.f_next[6][idx];
            const Scalar f7 = grid.f_next[7][idx];
            const Scalar f9 = grid.f_next[9][idx];
            const Scalar f11 = grid.f_next[11][idx];
            const Scalar f13 = grid.f_next[13][idx];
            const Scalar f15 = grid.f_next[15][idx];
            const Scalar f16 = grid.f_next[16][idx];
            const Scalar f17 = grid.f_next[17][idx];
            const Scalar f18 = grid.f_next[18][idx];

            const Scalar s0 = f0 + (((f3 + f4) + (f5 + f6)) + ((f15 + f16) + (f17 + f18)));
            const Scalar s_plus = f1 + ((f7 + f9) + (f11 + f13));
            const Scalar ux_out = Scalar{-1} + (s0 + Scalar{2} * s_plus) * inv_rho0;
            const Scalar rho_u = rho0 * ux_out;

            const Scalar ny_corr = Scalar{0.5f} * ((f3 + f15 + f17) - (f4 + f16 + f18));
            const Scalar nz_corr = Scalar{0.5f} * ((f5 + f15 + f18) - (f6 + f16 + f17));

            grid.f_next[2][idx] = f1 - (Scalar{1} / Scalar{3}) * rho_u;
            grid.f_next[8][idx] = f7 - (Scalar{1} / Scalar{6}) * rho_u + ny_corr;
            grid.f_next[10][idx] = f9 - (Scalar{1} / Scalar{6}) * rho_u - ny_corr;
            grid.f_next[12][idx] = f11 - (Scalar{1} / Scalar{6}) * rho_u + nz_corr;
            grid.f_next[14][idx] = f13 - (Scalar{1} / Scalar{6}) * rho_u - nz_corr;
        }
    }
}

} // namespace aero_rl::cpu::d3q19
