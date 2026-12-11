#include "core/cpu/d2q9/boundaries.hpp"

#include <cstddef>

namespace aero_rl::cpu {

namespace {

// Pull one population arriving at fluid cell (x, y) along direction i from its upstream neighbor.
// Handles solid obstacles via half-way bounce-back (+ optional Ladd moving-wall term).
template <bool kMovingWall>
Scalar pull_population(
    const CpuGrid& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::size_t dst,
    int i) noexcept {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);
    std::ptrdiff_t sx = x - kCx[i];
    std::ptrdiff_t sy = y - kCy[i];

    if (boundary == BoundaryCondition::Periodic) {
        sx = (sx + nx) % nx;
        sy = (sy + ny) % ny;
    } else if (boundary == BoundaryCondition::ClosedBox) {
        if (sx < 0 || sx >= nx || sy < 0 || sy >= ny) {
            return grid.f_curr[kOpp[i]][dst];
        }
    } else {
        // Channel modes: West/East out-of-bounds entries are overwritten by Zou-He BCs.
        if (sx < 0 || sx >= nx) {
            return grid.f_curr[i][dst];
        }
        if (sy < 0 || sy >= ny) {
            if (boundary == BoundaryCondition::ChannelNoSlip) {
                return grid.f_curr[kOpp[i]][dst];
            }
            // Half-way specular free-slip: pull y-flipped velocity from (sx, y) if fluid.
            const auto slip_src = static_cast<std::size_t>(y * nx + sx);
            return (grid.mask[slip_src] != 0)
                       ? grid.f_curr[kOpp[i]][dst]
                       : grid.f_curr[kFlipY[i]][slip_src];
        }
    }

    const auto src = static_cast<std::size_t>(sy * nx + sx);
    if (grid.mask[src] != 0) {
        Scalar f_val = grid.f_curr[kOpp[i]][dst]; // Half-way bounce-back off solid obstacle
        if constexpr (kMovingWall) {
            // Ladd (1994) moving-wall correction using fixed rho0 (exact ZNMF for symmetric jets):
            //   f_i(xf, t+1) = f_opp*(xf, t) + 6 * w_i * rho0 * (c_i . u_w(xs))
            const Scalar cu_w = static_cast<Scalar>(kCx[i]) * grid.wall_ux[src] +
                                static_cast<Scalar>(kCy[i]) * grid.wall_uy[src];
            f_val += Scalar{6} * kW[i] * rho0 * cu_w;
        }
        return f_val;
    }
    return grid.f_curr[i][src];
}

template <bool kMovingWall>
void stream_grid_impl(CpuGrid& grid, BoundaryCondition boundary, Scalar rho0) noexcept {
    const auto nx = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny = static_cast<std::ptrdiff_t>(grid.ny);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t y = 0; y < ny; ++y) {
        for (std::ptrdiff_t x = 0; x < nx; ++x) {
            const auto dst = static_cast<std::size_t>(y * nx + x);
            if (grid.mask[dst] != 0) {
                continue;
            }
            grid.f_next[0][dst] = grid.f_curr[0][dst];
            for (int i = 1; i < kQ; ++i) {
                grid.f_next[i][dst] =
                    pull_population<kMovingWall>(grid, boundary, rho0, x, y, dst, i);
            }
        }
    }
}

} // namespace

void stream_grid(
    CpuGrid& grid,
    BoundaryCondition boundary,
    Scalar rho0,
    bool has_wall_velocity) noexcept {
    if (has_wall_velocity) {
        stream_grid_impl<true>(grid, boundary, rho0);
    } else {
        stream_grid_impl<false>(grid, boundary, rho0);
    }
}

void apply_west_inlet(CpuGrid& grid, Scalar u_inlet) noexcept {
    // Zou-He velocity inlet at x = 0 with prescribed (u_x = u_inlet, u_y = 0).
    // Unknown incoming populations {1 (E), 5 (NE), 8 (SE)} are reconstructed from knowns.
    const Scalar inv_one_minus_u = Scalar{1} / (Scalar{1} - u_inlet);

    for (std::size_t y = 0; y < grid.ny; ++y) {
        const std::size_t idx = grid.idx(0, y);
        if (grid.mask[idx] != 0) {
            continue;
        }
        const Scalar f0 = grid.f_next[0][idx];
        const Scalar f2 = grid.f_next[2][idx];
        const Scalar f3 = grid.f_next[3][idx];
        const Scalar f4 = grid.f_next[4][idx];
        const Scalar f6 = grid.f_next[6][idx];
        const Scalar f7 = grid.f_next[7][idx];

        const Scalar rho_w = (f0 + f2 + f4 + Scalar{2} * (f3 + f6 + f7)) * inv_one_minus_u;
        const Scalar rho_u = rho_w * u_inlet;
        const Scalar half_diff = Scalar{0.5f} * (f2 - f4);

        grid.f_next[1][idx] = f3 + (Scalar{2} / Scalar{3}) * rho_u;
        grid.f_next[5][idx] = f7 - half_diff + (Scalar{1} / Scalar{6}) * rho_u;
        grid.f_next[8][idx] = f6 + half_diff + (Scalar{1} / Scalar{6}) * rho_u;
    }
}

void apply_east_outlet(CpuGrid& grid, Scalar rho0) noexcept {
    // Zou-He constant-pressure outlet at x = nx - 1 with prescribed (rho = rho0, u_y = 0).
    // Unknown incoming populations {3 (W), 6 (NW), 7 (SW)} are reconstructed from knowns.
    const std::size_t x_out = grid.nx - 1;
    const Scalar inv_rho0 = Scalar{1} / rho0;

    for (std::size_t y = 0; y < grid.ny; ++y) {
        const std::size_t idx = grid.idx(x_out, y);
        if (grid.mask[idx] != 0) {
            continue;
        }
        const Scalar f0 = grid.f_next[0][idx];
        const Scalar f1 = grid.f_next[1][idx];
        const Scalar f2 = grid.f_next[2][idx];
        const Scalar f4 = grid.f_next[4][idx];
        const Scalar f5 = grid.f_next[5][idx];
        const Scalar f8 = grid.f_next[8][idx];

        const Scalar ux_out =
            Scalar{-1} + (f0 + f2 + f4 + Scalar{2} * (f1 + f5 + f8)) * inv_rho0;
        const Scalar rho_u = rho0 * ux_out;
        const Scalar half_diff = Scalar{0.5f} * (f2 - f4);

        grid.f_next[3][idx] = f1 - (Scalar{2} / Scalar{3}) * rho_u;
        grid.f_next[7][idx] = f5 + half_diff - (Scalar{1} / Scalar{6}) * rho_u;
        grid.f_next[6][idx] = f8 - half_diff - (Scalar{1} / Scalar{6}) * rho_u;
    }
}

} // namespace aero_rl::cpu
