#pragma once

#include <cstddef>
#include <cstdint>

#include "core/cpu/d3q19/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu::d3q19 {

// Compile-time specialized 3D pull for direction kDir on arbitrary (including boundary) cells.
template <BoundaryCondition kBC, bool kMovingWall, int kDir>
inline Scalar pull_dir_3d(
    const PopArrays3D& src_f,
    const std::uint8_t* mask,
    const Scalar* wall_ux,
    const Scalar* wall_uy,
    const Scalar* wall_uz,
    Scalar rho0,
    Scalar u_inlet,
    std::ptrdiff_t nx,
    std::ptrdiff_t ny,
    std::ptrdiff_t nz,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::ptrdiff_t z,
    std::size_t dst) noexcept {
    constexpr int cx = kCx[kDir];
    constexpr int cy = kCy[kDir];
    constexpr int cz = kCz[kDir];
    constexpr int opp = kOpp[kDir];

    std::ptrdiff_t sx = x - cx;
    std::ptrdiff_t sy = y - cy;
    std::ptrdiff_t sz = z - cz;

    if constexpr (kBC == BoundaryCondition::Periodic) {
        if constexpr (cx == 1) {
            if (sx < 0) sx = nx - 1;
        } else if constexpr (cx == -1) {
            if (sx >= nx) sx = 0;
        }
        if constexpr (cy == 1) {
            if (sy < 0) sy = ny - 1;
        } else if constexpr (cy == -1) {
            if (sy >= ny) sy = 0;
        }
        if constexpr (cz == 1) {
            if (sz < 0) sz = nz - 1;
        } else if constexpr (cz == -1) {
            if (sz >= nz) sz = 0;
        }
    } else if constexpr (kBC == BoundaryCondition::ClosedBox) {
        const bool oob_x = (cx == 1 && sx < 0) || (cx == -1 && sx >= nx);
        const bool oob_y = (cy == 1 && sy < 0) || (cy == -1 && sy >= ny);
        const bool oob_z = (cz == 1 && sz < 0) || (cz == -1 && sz >= nz);
        if (oob_x || oob_y || oob_z) {
            return src_f[opp][dst];
        }
    } else {
        // Channel modes: caller skips out-of-bounds x pulls and reconstructs via Hecht-Harting.
        if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
            const bool oob_y = (cy == 1 && sy < 0) || (cy == -1 && sy >= ny);
            const bool oob_z = (cz == 1 && sz < 0) || (cz == -1 && sz >= nz);
            if (oob_y || oob_z) {
                return src_f[opp][dst];
            }
        } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround) {
            // Moving ground at y = 0 (u_ground = (u_inlet, 0, 0)), free-slip top & z-sides.
            if constexpr (cy == 1) {
                if (sy < 0) {
                    // Covers bottom face (no-slip u_z = 0) and bottom-side edges (dirs 15/17
                    // have cx == 0, where kFlipZ[kFlipY[kDir]] == kOpp[kDir] with zero shift).
                    Scalar f_val = src_f[opp][dst];
                    if constexpr (cx != 0) {
                        f_val += (Scalar{6} * kW[kDir]) * rho0 * (static_cast<Scalar>(cx) * u_inlet);
                    }
                    return f_val;
                }
                if constexpr (cz != 0) {
                    const bool oob_z = (cz == 1) ? (sz < 0) : (sz >= nz);
                    if (oob_z) {
                        const auto slip_src = static_cast<std::size_t>((z * ny + sy) * nx + sx);
                        return (mask[slip_src] != 0) ? src_f[opp][dst] : src_f[kFlipZ[kDir]][slip_src];
                    }
                }
            } else if constexpr (cy == -1 && cz != 0) {
                const bool oob_y = (sy >= ny);
                const bool oob_z = (cz == 1) ? (sz < 0) : (sz >= nz);
                if (oob_y && oob_z) {
                    return src_f[opp][dst];
                }
                if (oob_y) {
                    const auto slip_src = static_cast<std::size_t>((sz * ny + y) * nx + sx);
                    return (mask[slip_src] != 0) ? src_f[opp][dst] : src_f[kFlipY[kDir]][slip_src];
                }
                if (oob_z) {
                    const auto slip_src = static_cast<std::size_t>((z * ny + sy) * nx + sx);
                    return (mask[slip_src] != 0) ? src_f[opp][dst] : src_f[kFlipZ[kDir]][slip_src];
                }
            } else if constexpr (cy == -1) {
                if (sy >= ny) {
                    const auto slip_src = static_cast<std::size_t>((z * ny + y) * nx + sx);
                    return (mask[slip_src] != 0) ? src_f[opp][dst] : src_f[kFlipY[kDir]][slip_src];
                }
            } else if constexpr (cz != 0) {
                const bool oob_z = (cz == 1) ? (sz < 0) : (sz >= nz);
                if (oob_z) {
                    const auto slip_src = static_cast<std::size_t>((z * ny + y) * nx + sx);
                    return (mask[slip_src] != 0) ? src_f[opp][dst] : src_f[kFlipZ[kDir]][slip_src];
                }
            }
        } else {
            if constexpr (cy != 0 && cz != 0) {
                const bool oob_y = (cy == 1) ? (sy < 0) : (sy >= ny);
                const bool oob_z = (cz == 1) ? (sz < 0) : (sz >= nz);
                if (oob_y && oob_z) {
                    return src_f[opp][dst];
                }
                if (oob_y) {
                    const auto slip_src = static_cast<std::size_t>((sz * ny + y) * nx + sx);
                    return (mask[slip_src] != 0) ? src_f[opp][dst] : src_f[kFlipY[kDir]][slip_src];
                }
                if (oob_z) {
                    const auto slip_src = static_cast<std::size_t>((z * ny + sy) * nx + sx);
                    return (mask[slip_src] != 0) ? src_f[opp][dst] : src_f[kFlipZ[kDir]][slip_src];
                }
            } else if constexpr (cy != 0) {
                const bool oob_y = (cy == 1) ? (sy < 0) : (sy >= ny);
                if (oob_y) {
                    const auto slip_src = static_cast<std::size_t>((z * ny + y) * nx + sx);
                    return (mask[slip_src] != 0) ? src_f[opp][dst] : src_f[kFlipY[kDir]][slip_src];
                }
            } else if constexpr (cz != 0) {
                const bool oob_z = (cz == 1) ? (sz < 0) : (sz >= nz);
                if (oob_z) {
                    const auto slip_src = static_cast<std::size_t>((z * ny + y) * nx + sx);
                    return (mask[slip_src] != 0) ? src_f[opp][dst] : src_f[kFlipZ[kDir]][slip_src];
                }
            }
        }
    }

    const auto src = static_cast<std::size_t>((sz * ny + sy) * nx + sx);
    if (mask[src] != 0) {
        Scalar f_val = src_f[opp][dst];
        if constexpr (kMovingWall) {
            Scalar cu_w = Scalar{0};
            if constexpr (cx != 0) cu_w += static_cast<Scalar>(cx) * wall_ux[src];
            if constexpr (cy != 0) cu_w += static_cast<Scalar>(cy) * wall_uy[src];
            if constexpr (cz != 0) cu_w += static_cast<Scalar>(cz) * wall_uz[src];
            f_val += (Scalar{6} * kW[kDir]) * rho0 * cu_w;
        }
        return f_val;
    }
    return src_f[kDir][src];
}

// Inline Hecht & Harting (2010) 3D Zou-He velocity inlet (x = 0: u = (u_inlet, 0, 0)).
inline void apply_west_inlet_3d(
    Scalar f0, Scalar& f1, Scalar f2, Scalar f3, Scalar f4, Scalar f5, Scalar f6,
    Scalar& f7, Scalar f8, Scalar& f9, Scalar f10, Scalar& f11, Scalar f12,
    Scalar& f13, Scalar f14, Scalar f15, Scalar f16, Scalar f17, Scalar f18,
    Scalar u_inlet) noexcept {
    const Scalar s0 = f0 + (((f3 + f4) + (f5 + f6)) + ((f15 + f16) + (f17 + f18)));
    const Scalar s_minus = f2 + ((f8 + f10) + (f12 + f14));
    const Scalar rho_w = (s0 + Scalar{2} * s_minus) / (Scalar{1} - u_inlet);
    const Scalar rho_u = rho_w * u_inlet;
    const Scalar ny_corr = Scalar{0.5f} * ((f3 + f15 + f17) - (f4 + f16 + f18));
    const Scalar nz_corr = Scalar{0.5f} * ((f5 + f15 + f18) - (f6 + f16 + f17));

    f1 = f2 + (Scalar{1} / Scalar{3}) * rho_u;
    f7 = f8 + (Scalar{1} / Scalar{6}) * rho_u - ny_corr;
    f9 = f10 + (Scalar{1} / Scalar{6}) * rho_u + ny_corr;
    f11 = f12 + (Scalar{1} / Scalar{6}) * rho_u - nz_corr;
    f13 = f14 + (Scalar{1} / Scalar{6}) * rho_u + nz_corr;
}

// Inline Hecht & Harting (2010) 3D Zou-He constant-pressure outlet (x = nx - 1: rho = rho0, uy=uz=0).
inline void apply_east_outlet_3d(
    Scalar f0, Scalar f1, Scalar& f2, Scalar f3, Scalar f4, Scalar f5, Scalar f6,
    Scalar f7, Scalar& f8, Scalar f9, Scalar& f10, Scalar f11, Scalar& f12,
    Scalar f13, Scalar& f14, Scalar f15, Scalar f16, Scalar f17, Scalar f18,
    Scalar rho0) noexcept {
    const Scalar s0 = f0 + (((f3 + f4) + (f5 + f6)) + ((f15 + f16) + (f17 + f18)));
    const Scalar s_plus = f1 + ((f7 + f9) + (f11 + f13));
    const Scalar ux_out = Scalar{-1} + (s0 + Scalar{2} * s_plus) / rho0;
    const Scalar rho_u = rho0 * ux_out;
    const Scalar ny_corr = Scalar{0.5f} * ((f3 + f15 + f17) - (f4 + f16 + f18));
    const Scalar nz_corr = Scalar{0.5f} * ((f5 + f15 + f18) - (f6 + f16 + f17));

    f2 = f1 - (Scalar{1} / Scalar{3}) * rho_u;
    f8 = f7 - (Scalar{1} / Scalar{6}) * rho_u + ny_corr;
    f10 = f9 - (Scalar{1} / Scalar{6}) * rho_u - ny_corr;
    f12 = f11 - (Scalar{1} / Scalar{6}) * rho_u + nz_corr;
    f14 = f13 - (Scalar{1} / Scalar{6}) * rho_u - nz_corr;
}

template <BoundaryCondition kBC, bool kMovingWall>
inline void pull_and_bc_3d(
    const PopArrays3D& src_f,
    const std::uint8_t* mask,
    const Scalar* wall_ux,
    const Scalar* wall_uy,
    const Scalar* wall_uz,
    Scalar rho0,
    Scalar u_inlet,
    std::ptrdiff_t nx,
    std::ptrdiff_t ny,
    std::ptrdiff_t nz,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    std::ptrdiff_t z,
    std::size_t idx,
    Scalar& f0, Scalar& f1, Scalar& f2, Scalar& f3, Scalar& f4, Scalar& f5, Scalar& f6,
    Scalar& f7, Scalar& f8, Scalar& f9, Scalar& f10, Scalar& f11, Scalar& f12,
    Scalar& f13, Scalar& f14, Scalar& f15, Scalar& f16, Scalar& f17, Scalar& f18) noexcept {
    f0 = src_f[0][idx];
    f3 = pull_dir_3d<kBC, kMovingWall, 3>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f4 = pull_dir_3d<kBC, kMovingWall, 4>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f5 = pull_dir_3d<kBC, kMovingWall, 5>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f6 = pull_dir_3d<kBC, kMovingWall, 6>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f15 = pull_dir_3d<kBC, kMovingWall, 15>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f16 = pull_dir_3d<kBC, kMovingWall, 16>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f17 = pull_dir_3d<kBC, kMovingWall, 17>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    f18 = pull_dir_3d<kBC, kMovingWall, 18>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);

    constexpr bool kIsChannel =
        (kBC == BoundaryCondition::ChannelFreeSlip ||
         kBC == BoundaryCondition::ChannelNoSlip ||
         kBC == BoundaryCondition::ChannelMovingGround);
    if constexpr (kIsChannel) {
        if (x == 0) {
            f2 = pull_dir_3d<kBC, kMovingWall, 2>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f8 = pull_dir_3d<kBC, kMovingWall, 8>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f10 = pull_dir_3d<kBC, kMovingWall, 10>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f12 = pull_dir_3d<kBC, kMovingWall, 12>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f14 = pull_dir_3d<kBC, kMovingWall, 14>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            apply_west_inlet_3d(
                f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
                f11, f12, f13, f14, f15, f16, f17, f18, u_inlet);
        } else if (x == nx - 1) {
            f1 = pull_dir_3d<kBC, kMovingWall, 1>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f7 = pull_dir_3d<kBC, kMovingWall, 7>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f9 = pull_dir_3d<kBC, kMovingWall, 9>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f11 = pull_dir_3d<kBC, kMovingWall, 11>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f13 = pull_dir_3d<kBC, kMovingWall, 13>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            apply_east_outlet_3d(
                f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
                f11, f12, f13, f14, f15, f16, f17, f18, rho0);
        } else {
            f1 = pull_dir_3d<kBC, kMovingWall, 1>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f2 = pull_dir_3d<kBC, kMovingWall, 2>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f7 = pull_dir_3d<kBC, kMovingWall, 7>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f8 = pull_dir_3d<kBC, kMovingWall, 8>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f9 = pull_dir_3d<kBC, kMovingWall, 9>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f10 = pull_dir_3d<kBC, kMovingWall, 10>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f11 = pull_dir_3d<kBC, kMovingWall, 11>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f12 = pull_dir_3d<kBC, kMovingWall, 12>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f13 = pull_dir_3d<kBC, kMovingWall, 13>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
            f14 = pull_dir_3d<kBC, kMovingWall, 14>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        }
    } else {
        f1 = pull_dir_3d<kBC, kMovingWall, 1>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f2 = pull_dir_3d<kBC, kMovingWall, 2>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f7 = pull_dir_3d<kBC, kMovingWall, 7>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f8 = pull_dir_3d<kBC, kMovingWall, 8>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f9 = pull_dir_3d<kBC, kMovingWall, 9>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f10 = pull_dir_3d<kBC, kMovingWall, 10>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f11 = pull_dir_3d<kBC, kMovingWall, 11>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f12 = pull_dir_3d<kBC, kMovingWall, 12>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f13 = pull_dir_3d<kBC, kMovingWall, 13>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
        f14 = pull_dir_3d<kBC, kMovingWall, 14>(src_f, mask, wall_ux, wall_uy, wall_uz, rho0, u_inlet, nx, ny, nz, x, y, z, idx);
    }
}

// Interior obstacle-aware pull helper for strictly interior cells (no outer-BC checks).
template <bool kMovingWall, int kDir>
inline Scalar pull_interior_solid_3d(
    const Scalar* src_dir,
    const Scalar* src_opp,
    const std::uint8_t* mask,
    const Scalar* wall_ux,
    const Scalar* wall_uy,
    const Scalar* wall_uz,
    Scalar rho0,
    std::size_t dst,
    std::size_t src) noexcept {
    if (mask[src] != 0) {
        Scalar f_val = src_opp[dst];
        if constexpr (kMovingWall) {
            constexpr int cx = kCx[kDir];
            constexpr int cy = kCy[kDir];
            constexpr int cz = kCz[kDir];
            Scalar cu_w = Scalar{0};
            if constexpr (cx != 0) cu_w += static_cast<Scalar>(cx) * wall_ux[src];
            if constexpr (cy != 0) cu_w += static_cast<Scalar>(cy) * wall_uy[src];
            if constexpr (cz != 0) cu_w += static_cast<Scalar>(cz) * wall_uz[src];
            f_val += (Scalar{6} * kW[kDir]) * rho0 * cu_w;
        }
        return f_val;
    }
    return src_dir[src];
}

} // namespace aero_rl::cpu::d3q19
