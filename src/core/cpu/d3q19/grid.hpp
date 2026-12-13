#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/solver_interface.hpp"

namespace aero_rl::cpu::d3q19 {

// Standard D3Q19 lattice constants arranged as rest (0) + 9 opposite pairs (i, i + 1):
//   0: (0,0,0)
//   Face neighbors:  1/2=(+-1,0,0), 3/4=(0,+-1,0), 5/6=(0,0,+-1)
//   Edge neighbors:  7/8=(+-1,+-1,0), 9/10=(+-1,-+1,0),
//                   11/12=(+-1,0,+-1), 13/14=(+-1,0,-+1),
//                   15/16=(0,+-1,+-1), 17/18=(0,+-1,-+1)
inline constexpr int kQ = 19;
inline constexpr std::array<int, kQ> kCx = {
    0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
inline constexpr std::array<int, kQ> kCy = {
    0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
inline constexpr std::array<int, kQ> kCz = {
    0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};
inline constexpr std::array<int, kQ> kOpp = {
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};

// Specular reflection tables for free-slip lateral walls:
// kFlipY flips cy -> -cy (keeping cx, cz); kFlipZ flips cz -> -cz (keeping cx, cy).
// Composing kFlipZ[kFlipY[i]] handles the four y+z longitudinal channel edges exactly.
inline constexpr std::array<int, kQ> kFlipY = {
    0, 1, 2, 4, 3, 5, 6, 9, 10, 7, 8, 11, 12, 13, 14, 18, 17, 16, 15};
inline constexpr std::array<int, kQ> kFlipZ = {
    0, 1, 2, 3, 4, 6, 5, 7, 8, 9, 10, 13, 14, 11, 12, 17, 18, 15, 16};

inline constexpr std::array<Scalar, kQ> kW = {
    Scalar{1} / Scalar{3},
    Scalar{1} / Scalar{18}, Scalar{1} / Scalar{18},
    Scalar{1} / Scalar{18}, Scalar{1} / Scalar{18},
    Scalar{1} / Scalar{18}, Scalar{1} / Scalar{18},
    Scalar{1} / Scalar{36}, Scalar{1} / Scalar{36},
    Scalar{1} / Scalar{36}, Scalar{1} / Scalar{36},
    Scalar{1} / Scalar{36}, Scalar{1} / Scalar{36},
    Scalar{1} / Scalar{36}, Scalar{1} / Scalar{36},
    Scalar{1} / Scalar{36}, Scalar{1} / Scalar{36},
    Scalar{1} / Scalar{36}, Scalar{1} / Scalar{36},
};

using PopArrays3D = std::array<std::vector<Scalar>, kQ>;

// Structure-of-Arrays (SoA) double-buffered 3D grid.
// C row-major indexing ((z * ny + y) * nx + x) matches NumPy / PyTorch (nz, ny, nx).
struct CpuGrid3D {
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t nz = 0;
    std::size_t num_cells = 0;

    PopArrays3D f_curr;
    PopArrays3D f_next;

    std::vector<Scalar> rho;
    std::vector<Scalar> ux;
    std::vector<Scalar> uy;
    std::vector<Scalar> uz;
    std::vector<std::uint8_t> mask; // 0 = fluid, 1 = solid obstacle
    // Per (z, y) row flag (1 if any of its 9 periodic (z+-1, y+-1) rows contains a solid cell).
    // Enables branchless pure-fluid SIMD interior sweeps and O(1) empty-row skips in force sums.
    std::vector<std::uint8_t> row_near_solid;

    // Lazy-allocated moving-wall / synthetic-jet velocity fields (empty when inactive).
    std::vector<Scalar> wall_ux;
    std::vector<Scalar> wall_uy;
    std::vector<Scalar> wall_uz;

    // Lazy-allocated sparse Bouzidi (2001) curved boundary links (empty when inactive).
    std::vector<std::size_t> curved_cells;
    std::vector<Scalar> curved_q;
    std::vector<Scalar> curved_f_star_out;
    bool curved_f_star_valid = false;

    void allocate(std::size_t width, std::size_t height, std::size_t depth) {
        nx = width;
        ny = height;
        nz = depth;
        num_cells = nx * ny * nz;

        for (int i = 0; i < kQ; ++i) {
            f_curr[i].assign(num_cells, Scalar{0});
            f_next[i].assign(num_cells, Scalar{0});
        }
        rho.assign(num_cells, Scalar{1});
        ux.assign(num_cells, Scalar{0});
        uy.assign(num_cells, Scalar{0});
        uz.assign(num_cells, Scalar{0});
        mask.assign(num_cells, std::uint8_t{0});
        row_near_solid.assign(ny * nz, std::uint8_t{0});
        wall_ux.clear();
        wall_uy.clear();
        wall_uz.clear();
        curved_cells.clear();
        curved_q.clear();
        curved_f_star_out.clear();
        curved_f_star_valid = false;
    }

    void update_row_solid_flags() {
        const std::size_t n_rows = ny * nz;
        std::vector<std::uint8_t> row_solid(n_rows, std::uint8_t{0});
        for (std::size_t r = 0; r < n_rows; ++r) {
            const std::size_t base = r * nx;
            for (std::size_t x = 0; x < nx; ++x) {
                if (mask[base + x] != 0) {
                    row_solid[r] = 1;
                    break;
                }
            }
        }
        row_near_solid.assign(n_rows, std::uint8_t{0});
        for (std::size_t z = 0; z < nz; ++z) {
            const std::size_t z_nb[3] = {
                (z == 0) ? (nz - 1) : (z - 1),
                z,
                (z + 1 == nz) ? 0 : (z + 1),
            };
            for (std::size_t y = 0; y < ny; ++y) {
                const std::size_t y_nb[3] = {
                    (y == 0) ? (ny - 1) : (y - 1),
                    y,
                    (y + 1 == ny) ? 0 : (y + 1),
                };
                std::uint8_t near = 0;
                for (const std::size_t dz : z_nb) {
                    for (const std::size_t dy : y_nb) {
                        near |= row_solid[dz * ny + dy];
                    }
                }
                row_near_solid[z * ny + y] = near;
            }
        }
    }

    void ensure_wall_velocities_allocated() {
        if (wall_ux.size() != num_cells) {
            wall_ux.assign(num_cells, Scalar{0});
            wall_uy.assign(num_cells, Scalar{0});
            wall_uz.assign(num_cells, Scalar{0});
        }
    }

    [[nodiscard]] std::size_t idx(
        std::size_t x,
        std::size_t y,
        std::size_t z) const noexcept {
        return (z * ny + y) * nx + x;
    }

    void swap_buffers() noexcept { std::swap(f_curr, f_next); }
};

// Lazy-allocated single-slot 3D CPU snapshot (f_curr, macros, mask, step_count, active walls).
struct CpuSnapshot3D {
    bool valid = false;
    PopArrays3D f_curr;
    std::vector<Scalar> rho;
    std::vector<Scalar> ux;
    std::vector<Scalar> uy;
    std::vector<Scalar> uz;
    std::vector<std::uint8_t> mask;
    std::size_t step_count = 0;
    std::vector<std::size_t> wall_indices;
    std::vector<Scalar> wall_ux;
    std::vector<Scalar> wall_uy;
    std::vector<Scalar> wall_uz;
    std::vector<std::size_t> curved_cells;
    std::vector<Scalar> curved_q;
    std::vector<Scalar> curved_f_star_out;
    bool curved_f_star_valid = false;
};

// Maxwell-Boltzmann 2nd-order D3Q19 equilibrium distribution for a single cell.
inline void set_cell_equilibrium(
    CpuGrid3D& grid,
    std::size_t cell_idx,
    Scalar rho_val,
    Scalar ux_val,
    Scalar uy_val,
    Scalar uz_val) noexcept {
    const Scalar u_sq = ux_val * ux_val + uy_val * uy_val + uz_val * uz_val;
    const Scalar base = Scalar{1} - Scalar{1.5f} * u_sq;
    for (int i = 0; i < kQ; ++i) {
        const Scalar cu = static_cast<Scalar>(kCx[i]) * ux_val +
                          static_cast<Scalar>(kCy[i]) * uy_val +
                          static_cast<Scalar>(kCz[i]) * uz_val;
        grid.f_curr[i][cell_idx] =
            kW[i] * rho_val * (base + Scalar{3} * cu + Scalar{4.5f} * cu * cu);
    }
    grid.rho[cell_idx] = rho_val;
    grid.ux[cell_idx] = ux_val;
    grid.uy[cell_idx] = uy_val;
    grid.uz[cell_idx] = uz_val;
}

} // namespace aero_rl::cpu::d3q19
