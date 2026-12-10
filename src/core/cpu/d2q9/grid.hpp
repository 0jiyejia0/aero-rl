#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

// Standard D2Q9 lattice constants:
// 0=C, 1=E, 2=N, 3=W, 4=S, 5=NE, 6=NW, 7=SW, 8=SE
inline constexpr int kQ = 9;
inline constexpr std::array<int, kQ> kCx = {0, 1, 0, -1, 0, 1, -1, -1, 1};
inline constexpr std::array<int, kQ> kCy = {0, 0, 1, 0, -1, 1, 1, -1, -1};
inline constexpr std::array<int, kQ> kOpp = {0, 3, 4, 1, 2, 7, 8, 5, 6};
// Specular reflection across horizontal (y-normal) walls: flips cy while keeping cx.
inline constexpr std::array<int, kQ> kFlipY = {0, 1, 4, 3, 2, 8, 7, 6, 5};
inline constexpr std::array<Scalar, kQ> kW = {
    Scalar{4} / Scalar{9},
    Scalar{1} / Scalar{9},
    Scalar{1} / Scalar{9},
    Scalar{1} / Scalar{9},
    Scalar{1} / Scalar{9},
    Scalar{1} / Scalar{36},
    Scalar{1} / Scalar{36},
    Scalar{1} / Scalar{36},
    Scalar{1} / Scalar{36},
};

// Structure-of-Arrays (SoA) double-buffered 2D grid.
// Row-major indexing (y * nx + x) aligns directly with NumPy (ny, nx) views and SIMD loops.
struct CpuGrid {
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t num_cells = 0;

    std::array<std::vector<Scalar>, kQ> f_curr;
    std::array<std::vector<Scalar>, kQ> f_next;

    std::vector<Scalar> rho;
    std::vector<Scalar> ux;
    std::vector<Scalar> uy;
    std::vector<std::uint8_t> mask; // 0 = fluid, 1 = solid obstacle

    void allocate(std::size_t width, std::size_t height) {
        nx = width;
        ny = height;
        num_cells = nx * ny;

        for (int i = 0; i < kQ; ++i) {
            f_curr[i].assign(num_cells, Scalar{0});
            f_next[i].assign(num_cells, Scalar{0});
        }
        rho.assign(num_cells, Scalar{1});
        ux.assign(num_cells, Scalar{0});
        uy.assign(num_cells, Scalar{0});
        mask.assign(num_cells, std::uint8_t{0});
    }

    [[nodiscard]] std::size_t idx(std::size_t x, std::size_t y) const noexcept {
        return y * nx + x;
    }

    void swap_buffers() noexcept { std::swap(f_curr, f_next); }
};

// Maxwell-Boltzmann 2nd-order D2Q9 equilibrium distribution for a single cell.
inline void set_cell_equilibrium(
    CpuGrid& grid,
    std::size_t cell_idx,
    Scalar rho_val,
    Scalar ux_val,
    Scalar uy_val) noexcept {
    const Scalar u_sq = ux_val * ux_val + uy_val * uy_val;
    const Scalar base = Scalar{1} - Scalar{1.5f} * u_sq;
    for (int i = 0; i < kQ; ++i) {
        const Scalar cu =
            static_cast<Scalar>(kCx[i]) * ux_val + static_cast<Scalar>(kCy[i]) * uy_val;
        grid.f_curr[i][cell_idx] =
            kW[i] * rho_val * (base + Scalar{3} * cu + Scalar{4.5f} * cu * cu);
    }
    grid.rho[cell_idx] = rho_val;
    grid.ux[cell_idx] = ux_val;
    grid.uy[cell_idx] = uy_val;
}

} // namespace aero_rl::cpu
