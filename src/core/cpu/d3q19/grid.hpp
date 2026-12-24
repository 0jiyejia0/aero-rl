#pragma once

#include <algorithm>
#include <array>
#include <cmath>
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

// Race-free two-pass hot-start 3D obstacle mask update with 18-neighbor persistent-fluid
// non-equilibrium refill: f_i = f_i^eq(rho_avg, u_avg) + avg(f_i^neq), conserving (rho_avg, u_avg)
// with automatic fallback to pure f^eq if any population is non-finite or < -0.5.
inline void apply_obstacle_mask_refill_3d(
    CpuGrid3D& grid,
    const std::uint8_t* new_mask,
    BoundaryCondition boundary,
    Scalar rho0) noexcept {
    constexpr Scalar kMinRho = Scalar{0.1f};
    constexpr Scalar kMaxSpeedSq = Scalar{0.35f} * Scalar{0.35f};
    constexpr Scalar kSpeedCap = Scalar{0.3499f};
    constexpr Scalar kMinPop = Scalar{-0.5f};
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    const std::size_t plane = grid.nx * grid.ny;
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(grid.nz);

    for (std::size_t idx = 0; idx < grid.num_cells; ++idx) {
        const std::uint8_t new_label = new_mask[idx];
        const std::uint8_t old_label = grid.mask[idx];
        if (new_label != 0) {
            set_cell_equilibrium(grid, idx, rho0, Scalar{0}, Scalar{0}, Scalar{0});
            continue;
        }
        if (old_label == 0) {
            continue;
        }
        const auto z = static_cast<std::ptrdiff_t>(idx / plane);
        const std::size_t rem = idx - static_cast<std::size_t>(z) * plane;
        const auto y = static_cast<std::ptrdiff_t>(rem / grid.nx);
        const auto x = static_cast<std::ptrdiff_t>(rem - static_cast<std::size_t>(y) * grid.nx);
        Scalar sum_rho = Scalar{0};
        Scalar sum_ux = Scalar{0};
        Scalar sum_uy = Scalar{0};
        Scalar sum_uz = Scalar{0};
        std::array<Scalar, kQ> sum_fneq{};
        int count = 0;
        for (int i = 1; i < kQ; ++i) {
            std::ptrdiff_t nbx = x + kCx[i];
            std::ptrdiff_t nby = y + kCy[i];
            std::ptrdiff_t nbz = z + kCz[i];
            if (periodic) {
                if (nbx < 0) nbx = nx_s - 1;
                else if (nbx >= nx_s) nbx = 0;
                if (nby < 0) nby = ny_s - 1;
                else if (nby >= ny_s) nby = 0;
                if (nbz < 0) nbz = nz_s - 1;
                else if (nbz >= nz_s) nbz = 0;
            } else if (nbx < 0 || nbx >= nx_s || nby < 0 || nby >= ny_s ||
                       nbz < 0 || nbz >= nz_s) {
                continue;
            }
            const auto nb = static_cast<std::size_t>((nbz * ny_s + nby) * nx_s + nbx);
            if (grid.mask[nb] != 0 || new_mask[nb] != 0) {
                continue;
            }
            const Scalar r = grid.rho[nb];
            const Scalar vx = grid.ux[nb];
            const Scalar vy = grid.uy[nb];
            const Scalar vz = grid.uz[nb];
            if (!std::isfinite(r) || !std::isfinite(vx) || !std::isfinite(vy) ||
                !std::isfinite(vz) || r <= kMinRho) {
                continue;
            }
            bool pops_ok = true;
            for (int q = 0; q < kQ; ++q) {
                if (!std::isfinite(grid.f_curr[q][nb])) {
                    pops_ok = false;
                    break;
                }
            }
            if (!pops_ok) {
                continue;
            }
            const Scalar base_nb = Scalar{1} - Scalar{1.5f} * (vx * vx + vy * vy + vz * vz);
            for (int q = 0; q < kQ; ++q) {
                const Scalar cu = static_cast<Scalar>(kCx[q]) * vx +
                                  static_cast<Scalar>(kCy[q]) * vy +
                                  static_cast<Scalar>(kCz[q]) * vz;
                const Scalar feq_nb = kW[q] * r * (base_nb + Scalar{3} * cu + Scalar{4.5f} * cu * cu);
                sum_fneq[q] += grid.f_curr[q][nb] - feq_nb;
            }
            sum_rho += r;
            sum_ux += vx;
            sum_uy += vy;
            sum_uz += vz;
            ++count;
        }
        if (count > 0) {
            const Scalar inv_cnt = Scalar{1} / static_cast<Scalar>(count);
            const Scalar rho_avg = sum_rho * inv_cnt;
            Scalar ux_avg = sum_ux * inv_cnt;
            Scalar uy_avg = sum_uy * inv_cnt;
            Scalar uz_avg = sum_uz * inv_cnt;
            const Scalar u_sq = ux_avg * ux_avg + uy_avg * uy_avg + uz_avg * uz_avg;
            if (u_sq >= kMaxSpeedSq) {
                const Scalar scale = kSpeedCap / std::sqrt(u_sq);
                ux_avg *= scale;
                uy_avg *= scale;
                uz_avg *= scale;
            }
            const Scalar base_avg =
                Scalar{1} - Scalar{1.5f} * (ux_avg * ux_avg + uy_avg * uy_avg + uz_avg * uz_avg);
            std::array<Scalar, kQ> cand{};
            bool cand_ok = true;
            for (int q = 0; q < kQ; ++q) {
                const Scalar cu = static_cast<Scalar>(kCx[q]) * ux_avg +
                                  static_cast<Scalar>(kCy[q]) * uy_avg +
                                  static_cast<Scalar>(kCz[q]) * uz_avg;
                const Scalar feq =
                    kW[q] * rho_avg * (base_avg + Scalar{3} * cu + Scalar{4.5f} * cu * cu);
                const Scalar val = feq + sum_fneq[q] * inv_cnt;
                cand[q] = val;
                if (!std::isfinite(val) || val < kMinPop) {
                    cand_ok = false;
                }
            }
            if (cand_ok) {
                for (int q = 0; q < kQ; ++q) {
                    grid.f_curr[q][idx] = cand[q];
                }
                grid.rho[idx] = rho_avg;
                grid.ux[idx] = ux_avg;
                grid.uy[idx] = uy_avg;
                grid.uz[idx] = uz_avg;
            } else {
                set_cell_equilibrium(grid, idx, rho_avg, ux_avg, uy_avg, uz_avg);
            }
        } else {
            set_cell_equilibrium(grid, idx, rho0, Scalar{0}, Scalar{0}, Scalar{0});
        }
    }
    std::copy(new_mask, new_mask + grid.num_cells, grid.mask.begin());
}

} // namespace aero_rl::cpu::d3q19
