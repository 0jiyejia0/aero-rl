#pragma once

#include <cstddef>

#include "core/cpu/d2q9/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

// Standard laminar TRT/BGK collision (unchanged fast path when LES and sponge are both off).
void collide_laminar(CpuGrid& grid, Scalar omega_plus, Scalar omega_minus) noexcept;

// Laminar TRT/BGK collision with quadratic east-outlet sponge zone (single-pass, zero LES work).
void collide_sponge(
    CpuGrid& grid,
    Scalar tau0,
    Scalar three_nu,
    Scalar omega_plus,
    Scalar omega_minus,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength) noexcept;

// Register-only Smagorinsky LES collision with optional east-outlet sponge zone coupling.
void collide_les(
    CpuGrid& grid,
    Scalar tau0,
    Scalar three_nu,
    Scalar smag_coeff,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength) noexcept;

} // namespace aero_rl::cpu
