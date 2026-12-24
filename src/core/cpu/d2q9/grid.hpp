#pragma once

#include <algorithm>
#include <array>
#include <cmath>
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

using PopArrays2D = std::array<std::vector<Scalar>, kQ>;

// Non-owning view over a single 2D environment's SoA buffers.
// Shared identically by single-instance CpuSolver and BatchedCpuSolver (zero physics duplication).
struct CpuGridSlice {
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t num_cells = 0;

    PopArrays2D* f_curr = nullptr;
    PopArrays2D* f_next = nullptr;
    Scalar* rho = nullptr;
    Scalar* ux = nullptr;
    Scalar* uy = nullptr;
    std::uint8_t* mask = nullptr;
    const std::uint8_t* row_near_solid = nullptr;
    Scalar* wall_ux = nullptr;
    Scalar* wall_uy = nullptr;
    const std::size_t* curved_cells = nullptr;
    const Scalar* curved_q = nullptr;
    Scalar* curved_f_star_out = nullptr;
    std::size_t curved_cell_count = 0;

    void swap_buffers() const noexcept { std::swap(*f_curr, *f_next); }
};

inline void compute_row_solid_flags(
    const std::uint8_t* mask,
    std::size_t nx,
    std::size_t ny,
    std::uint8_t* row_near_solid) {
    std::vector<std::uint8_t> row_solid(ny, std::uint8_t{0});
    for (std::size_t y = 0; y < ny; ++y) {
        const std::size_t row = y * nx;
        for (std::size_t x = 0; x < nx; ++x) {
            if (mask[row + x] != 0) {
                row_solid[y] = 1;
                break;
            }
        }
    }
    for (std::size_t y = 0; y < ny; ++y) {
        const std::size_t y_prev = (y == 0) ? (ny - 1) : (y - 1);
        const std::size_t y_next = (y + 1 == ny) ? 0 : (y + 1);
        row_near_solid[y] = static_cast<std::uint8_t>(
            row_solid[y] | row_solid[y_prev] | row_solid[y_next]);
    }
}

// Structure-of-Arrays (SoA) double-buffered 2D grid.
// Row-major indexing (y * nx + x) aligns directly with NumPy (ny, nx) views and SIMD loops.
struct CpuGrid {
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t num_cells = 0;

    PopArrays2D f_curr;
    PopArrays2D f_next;

    std::vector<Scalar> rho;
    std::vector<Scalar> ux;
    std::vector<Scalar> uy;
    std::vector<std::uint8_t> mask; // 0 = fluid, 1 = solid obstacle
    // Per-row flag (1 if row y or its periodic y+-1 neighbors contain any solid cell).
    // Enables branchless pure-fluid SIMD interior sweeps and O(1) empty-row skips in force sums.
    std::vector<std::uint8_t> row_near_solid;

    // Lazy-allocated moving-wall / synthetic-jet velocity fields (empty when inactive).
    std::vector<Scalar> wall_ux;
    std::vector<Scalar> wall_uy;

    // Lazy-allocated sparse Bouzidi (2001) curved boundary links (empty when inactive).
    std::vector<std::size_t> curved_cells;
    std::vector<Scalar> curved_q;
    std::vector<Scalar> curved_f_star_out;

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
        row_near_solid.assign(ny, std::uint8_t{0});
        wall_ux.clear();
        wall_uy.clear();
        curved_cells.clear();
        curved_q.clear();
        curved_f_star_out.clear();
    }

    void update_row_solid_flags() {
        row_near_solid.assign(ny, std::uint8_t{0});
        compute_row_solid_flags(mask.data(), nx, ny, row_near_solid.data());
    }

    void ensure_wall_velocities_allocated() {
        if (wall_ux.size() != num_cells) {
            wall_ux.assign(num_cells, Scalar{0});
            wall_uy.assign(num_cells, Scalar{0});
        }
    }

    [[nodiscard]] CpuGridSlice slice() noexcept {
        return CpuGridSlice{
            nx,
            ny,
            num_cells,
            &f_curr,
            &f_next,
            rho.data(),
            ux.data(),
            uy.data(),
            mask.data(),
            row_near_solid.data(),
            wall_ux.empty() ? nullptr : wall_ux.data(),
            wall_uy.empty() ? nullptr : wall_uy.data(),
            curved_cells.empty() ? nullptr : curved_cells.data(),
            curved_q.empty() ? nullptr : curved_q.data(),
            curved_f_star_out.empty() ? nullptr : curved_f_star_out.data(),
            curved_cells.size(),
        };
    }

    [[nodiscard]] std::size_t idx(std::size_t x, std::size_t y) const noexcept {
        return y * nx + x;
    }

    void swap_buffers() noexcept { std::swap(f_curr, f_next); }
};

// Lazy-allocated single-slot CPU snapshot (stores f_curr, macros, mask, step_count, active walls).
struct CpuSnapshot {
    bool valid = false;
    PopArrays2D f_curr;
    std::vector<Scalar> rho;
    std::vector<Scalar> ux;
    std::vector<Scalar> uy;
    std::vector<std::uint8_t> mask;
    std::size_t step_count = 0;
    std::vector<std::size_t> wall_indices;
    std::vector<Scalar> wall_ux;
    std::vector<Scalar> wall_uy;
    std::vector<std::size_t> curved_cells;
    std::vector<Scalar> curved_q;
    std::vector<Scalar> curved_f_star_out;
    bool curved_f_star_valid = false;
};

// Maxwell-Boltzmann 2nd-order D2Q9 equilibrium distribution for a single cell.
inline void set_cell_equilibrium(
    CpuGridSlice grid,
    std::size_t cell_idx,
    Scalar rho_val,
    Scalar ux_val,
    Scalar uy_val) noexcept {
    const Scalar u_sq = ux_val * ux_val + uy_val * uy_val;
    const Scalar base = Scalar{1} - Scalar{1.5f} * u_sq;
    for (int i = 0; i < kQ; ++i) {
        const Scalar cu =
            static_cast<Scalar>(kCx[i]) * ux_val + static_cast<Scalar>(kCy[i]) * uy_val;
        (*grid.f_curr)[i][cell_idx] =
            kW[i] * rho_val * (base + Scalar{3} * cu + Scalar{4.5f} * cu * cu);
    }
    grid.rho[cell_idx] = rho_val;
    grid.ux[cell_idx] = ux_val;
    grid.uy[cell_idx] = uy_val;
}

inline void set_cell_equilibrium(
    CpuGrid& grid,
    std::size_t cell_idx,
    Scalar rho_val,
    Scalar ux_val,
    Scalar uy_val) noexcept {
    set_cell_equilibrium(grid.slice(), cell_idx, rho_val, ux_val, uy_val);
}

// Race-free two-pass hot-start obstacle mask update with 8-neighbor persistent-fluid refill:
// Pass 1 reads old mask (grid.mask) and new_mask without mutating old mask or persistent fluid
// cells, extrapolating newly exposed fluid cells (old != 0 && new == 0) via
//   f_i = f_i^eq(rho_avg, u_avg) + avg(f_i^neq)
// from persistent fluid neighbors (old == 0 && new == 0), conserving (rho_avg, u_avg) identically
// and safely falling back to pure f^eq if any distribution is non-finite or < -0.5.
// Pass 2 commits new_mask over grid.mask.
inline void apply_obstacle_mask_refill_2d(
    CpuGridSlice grid,
    const std::uint8_t* new_mask,
    BoundaryCondition boundary,
    Scalar rho0) noexcept {
    constexpr Scalar kMinRho = Scalar{0.1f};
    constexpr Scalar kMaxSpeedSq = Scalar{0.35f} * Scalar{0.35f};
    constexpr Scalar kSpeedCap = Scalar{0.3499f};
    constexpr Scalar kMinPop = Scalar{-0.5f};
    const bool periodic = (boundary == BoundaryCondition::Periodic);
    const auto nx_s = static_cast<std::ptrdiff_t>(grid.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(grid.ny);

    for (std::size_t idx = 0; idx < grid.num_cells; ++idx) {
        const std::uint8_t new_label = new_mask[idx];
        const std::uint8_t old_label = grid.mask[idx];
        if (new_label != 0) {
            set_cell_equilibrium(grid, idx, rho0, Scalar{0}, Scalar{0});
            continue;
        }
        if (old_label == 0) {
            continue;
        }
        const auto x = static_cast<std::ptrdiff_t>(idx % grid.nx);
        const auto y = static_cast<std::ptrdiff_t>(idx / grid.nx);
        Scalar sum_rho = Scalar{0};
        Scalar sum_ux = Scalar{0};
        Scalar sum_uy = Scalar{0};
        std::array<Scalar, kQ> sum_fneq{};
        int count = 0;
        for (int i = 1; i < kQ; ++i) {
            std::ptrdiff_t nbx = x + kCx[i];
            std::ptrdiff_t nby = y + kCy[i];
            if (periodic) {
                if (nbx < 0) nbx = nx_s - 1;
                else if (nbx >= nx_s) nbx = 0;
                if (nby < 0) nby = ny_s - 1;
                else if (nby >= ny_s) nby = 0;
            } else if (nbx < 0 || nbx >= nx_s || nby < 0 || nby >= ny_s) {
                continue;
            }
            const auto nb = static_cast<std::size_t>(nby * nx_s + nbx);
            if (grid.mask[nb] != 0 || new_mask[nb] != 0) {
                continue;
            }
            const Scalar r = grid.rho[nb];
            const Scalar vx = grid.ux[nb];
            const Scalar vy = grid.uy[nb];
            if (!std::isfinite(r) || !std::isfinite(vx) || !std::isfinite(vy) || r <= kMinRho) {
                continue;
            }
            bool pops_ok = true;
            for (int q = 0; q < kQ; ++q) {
                if (!std::isfinite((*grid.f_curr)[q][nb])) {
                    pops_ok = false;
                    break;
                }
            }
            if (!pops_ok) {
                continue;
            }
            const Scalar base_nb = Scalar{1} - Scalar{1.5f} * (vx * vx + vy * vy);
            for (int q = 0; q < kQ; ++q) {
                const Scalar cu = static_cast<Scalar>(kCx[q]) * vx +
                                  static_cast<Scalar>(kCy[q]) * vy;
                const Scalar feq_nb = kW[q] * r * (base_nb + Scalar{3} * cu + Scalar{4.5f} * cu * cu);
                sum_fneq[q] += (*grid.f_curr)[q][nb] - feq_nb;
            }
            sum_rho += r;
            sum_ux += vx;
            sum_uy += vy;
            ++count;
        }
        if (count > 0) {
            const Scalar inv_cnt = Scalar{1} / static_cast<Scalar>(count);
            const Scalar rho_avg = sum_rho * inv_cnt;
            Scalar ux_avg = sum_ux * inv_cnt;
            Scalar uy_avg = sum_uy * inv_cnt;
            const Scalar u_sq = ux_avg * ux_avg + uy_avg * uy_avg;
            if (u_sq >= kMaxSpeedSq) {
                const Scalar scale = kSpeedCap / std::sqrt(u_sq);
                ux_avg *= scale;
                uy_avg *= scale;
            }
            const Scalar base_avg = Scalar{1} - Scalar{1.5f} * (ux_avg * ux_avg + uy_avg * uy_avg);
            std::array<Scalar, kQ> cand{};
            bool cand_ok = true;
            for (int q = 0; q < kQ; ++q) {
                const Scalar cu = static_cast<Scalar>(kCx[q]) * ux_avg +
                                  static_cast<Scalar>(kCy[q]) * uy_avg;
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
                    (*grid.f_curr)[q][idx] = cand[q];
                }
                grid.rho[idx] = rho_avg;
                grid.ux[idx] = ux_avg;
                grid.uy[idx] = uy_avg;
            } else {
                set_cell_equilibrium(grid, idx, rho_avg, ux_avg, uy_avg);
            }
        } else {
            set_cell_equilibrium(grid, idx, rho0, Scalar{0}, Scalar{0});
        }
    }
    std::copy(new_mask, new_mask + grid.num_cells, grid.mask);
}

} // namespace aero_rl::cpu
