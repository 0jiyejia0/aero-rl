#pragma once

#include <cstddef>

#include "core/cpu/d3q19/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu::d3q19 {

// Standard laminar 3D TRT/BGK collision (unchanged fast path when LES and sponge are both off).
void collide_laminar(CpuGrid3D& grid, Scalar omega_plus, Scalar omega_minus) noexcept;

// Laminar 3D TRT/BGK collision with quadratic east-outlet sponge zone (single-pass, zero LES work).
void collide_sponge(
    CpuGrid3D& grid,
    Scalar tau0,
    Scalar three_nu,
    Scalar omega_plus,
    Scalar omega_minus,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength) noexcept;

// Two-pass register-only 3D Smagorinsky LES collision with optional east-outlet sponge coupling.
void collide_les(
    CpuGrid3D& grid,
    Scalar tau0,
    Scalar three_nu,
    Scalar smag_coeff,
    Scalar trt_magic,
    bool is_trt,
    std::size_t sponge_x0,
    Scalar sponge_inv_w,
    Scalar sponge_strength) noexcept;

} // namespace aero_rl::cpu::d3q19
