#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "core/cuda/d3q19/device_ops.cuh"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda::d3q19 {

// Compile-time specialized 3D pull for direction kDir: folds lattice offsets/weights/reflections
// into scalar constants and eliminates integer modulo and dead axis checks per direction.
template <BoundaryCondition kBC, bool kMovingWall, int kDir>
__device__ inline Scalar pull_dir_3d(
    const Scalar* __restrict__ f_curr,
    const std::uint8_t* __restrict__ mask,
    const Scalar* __restrict__ wall_ux,
    const Scalar* __restrict__ wall_uy,
    const Scalar* __restrict__ wall_uz,
    Scalar rho0,
    Scalar u_inlet,
    int nx,
    int ny,
    int nz,
    std::size_t n,
    int x,
    int y,
    int z,
    std::size_t dst) {
    constexpr int cx = kCx[kDir];
    constexpr int cy = kCy[kDir];
    constexpr int cz = kCz[kDir];
    constexpr int opp = kOpp[kDir];

    int sx = x - cx;
    int sy = y - cy;
    int sz = z - cz;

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
            return f_curr[static_cast<std::size_t>(opp) * n + dst];
        }
    } else {
        // Channel modes: caller skips out-of-bounds x pulls and reconstructs via Hecht-Harting.
        if constexpr (kBC == BoundaryCondition::ChannelNoSlip) {
            const bool oob_y = (cy == 1 && sy < 0) || (cy == -1 && sy >= ny);
            const bool oob_z = (cz == 1 && sz < 0) || (cz == -1 && sz >= nz);
            if (oob_y || oob_z) {
                return f_curr[static_cast<std::size_t>(opp) * n + dst];
            }
        } else if constexpr (kBC == BoundaryCondition::ChannelMovingGround) {
            // Moving ground at y = 0 (u_ground = (u_inlet, 0, 0)), free-slip top & z-sides.
            if constexpr (cy == 1) {
                if (sy < 0) {
                    Scalar f_val = f_curr[static_cast<std::size_t>(opp) * n + dst];
                    if constexpr (cx != 0) {
                        f_val += (6.0f * kW[kDir]) * rho0 * (static_cast<Scalar>(cx) * u_inlet);
                    }
                    return f_val;
                }
                if constexpr (cz != 0) {
                    const bool oob_z = (cz == 1) ? (sz < 0) : (sz >= nz);
                    if (oob_z) {
                        const std::size_t slip_src =
                            (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) +
                             static_cast<std::size_t>(sy)) * static_cast<std::size_t>(nx) +
                            static_cast<std::size_t>(sx);
                        return (mask[slip_src] != 0)
                                   ? f_curr[static_cast<std::size_t>(opp) * n + dst]
                                   : f_curr[static_cast<std::size_t>(kFlipZ[kDir]) * n + slip_src];
                    }
                }
            } else if constexpr (cy == -1 && cz != 0) {
                const bool oob_y = (sy >= ny);
                const bool oob_z = (cz == 1) ? (sz < 0) : (sz >= nz);
                if (oob_y && oob_z) {
                    return f_curr[static_cast<std::size_t>(opp) * n + dst];
                }
                if (oob_y) {
                    const std::size_t slip_src =
                        (static_cast<std::size_t>(sz) * static_cast<std::size_t>(ny) +
                         static_cast<std::size_t>(y)) * static_cast<std::size_t>(nx) +
                        static_cast<std::size_t>(sx);
                    return (mask[slip_src] != 0)
                               ? f_curr[static_cast<std::size_t>(opp) * n + dst]
                               : f_curr[static_cast<std::size_t>(kFlipY[kDir]) * n + slip_src];
                }
                if (oob_z) {
                    const std::size_t slip_src =
                        (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) +
                         static_cast<std::size_t>(sy)) * static_cast<std::size_t>(nx) +
                        static_cast<std::size_t>(sx);
                    return (mask[slip_src] != 0)
                               ? f_curr[static_cast<std::size_t>(opp) * n + dst]
                               : f_curr[static_cast<std::size_t>(kFlipZ[kDir]) * n + slip_src];
                }
            } else if constexpr (cy == -1) {
                if (sy >= ny) {
                    const std::size_t slip_src =
                        (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) +
                         static_cast<std::size_t>(y)) * static_cast<std::size_t>(nx) +
                        static_cast<std::size_t>(sx);
                    return (mask[slip_src] != 0)
                               ? f_curr[static_cast<std::size_t>(opp) * n + dst]
                               : f_curr[static_cast<std::size_t>(kFlipY[kDir]) * n + slip_src];
                }
            } else if constexpr (cz != 0) {
                const bool oob_z = (cz == 1) ? (sz < 0) : (sz >= nz);
                if (oob_z) {
                    const std::size_t slip_src =
                        (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) +
                         static_cast<std::size_t>(y)) * static_cast<std::size_t>(nx) +
                        static_cast<std::size_t>(sx);
                    return (mask[slip_src] != 0)
                               ? f_curr[static_cast<std::size_t>(opp) * n + dst]
                               : f_curr[static_cast<std::size_t>(kFlipZ[kDir]) * n + slip_src];
                }
            }
        } else {
            // ChannelFreeSlip: specular reflection on y/z lateral faces and double reflection on edges.
            if constexpr (cy != 0 && cz != 0) {
                const bool oob_y = (cy == 1) ? (sy < 0) : (sy >= ny);
                const bool oob_z = (cz == 1) ? (sz < 0) : (sz >= nz);
                if (oob_y && oob_z) {
                    return f_curr[static_cast<std::size_t>(opp) * n + dst];
                }
                if (oob_y) {
                    const std::size_t slip_src =
                        (static_cast<std::size_t>(sz) * static_cast<std::size_t>(ny) +
                         static_cast<std::size_t>(y)) * static_cast<std::size_t>(nx) +
                        static_cast<std::size_t>(sx);
                    return (mask[slip_src] != 0)
                               ? f_curr[static_cast<std::size_t>(opp) * n + dst]
                               : f_curr[static_cast<std::size_t>(kFlipY[kDir]) * n + slip_src];
                }
                if (oob_z) {
                    const std::size_t slip_src =
                        (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) +
                         static_cast<std::size_t>(sy)) * static_cast<std::size_t>(nx) +
                        static_cast<std::size_t>(sx);
                    return (mask[slip_src] != 0)
                               ? f_curr[static_cast<std::size_t>(opp) * n + dst]
                               : f_curr[static_cast<std::size_t>(kFlipZ[kDir]) * n + slip_src];
                }
            } else if constexpr (cy != 0) {
                const bool oob_y = (cy == 1) ? (sy < 0) : (sy >= ny);
                if (oob_y) {
                    const std::size_t slip_src =
                        (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) +
                         static_cast<std::size_t>(y)) * static_cast<std::size_t>(nx) +
                        static_cast<std::size_t>(sx);
                    return (mask[slip_src] != 0)
                               ? f_curr[static_cast<std::size_t>(opp) * n + dst]
                               : f_curr[static_cast<std::size_t>(kFlipY[kDir]) * n + slip_src];
                }
            } else if constexpr (cz != 0) {
                const bool oob_z = (cz == 1) ? (sz < 0) : (sz >= nz);
                if (oob_z) {
                    const std::size_t slip_src =
                        (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) +
                         static_cast<std::size_t>(y)) * static_cast<std::size_t>(nx) +
                        static_cast<std::size_t>(sx);
                    return (mask[slip_src] != 0)
                               ? f_curr[static_cast<std::size_t>(opp) * n + dst]
                               : f_curr[static_cast<std::size_t>(kFlipZ[kDir]) * n + slip_src];
                }
            }
        }
    }

    const std::size_t src =
        (static_cast<std::size_t>(sz) * static_cast<std::size_t>(ny) +
         static_cast<std::size_t>(sy)) * static_cast<std::size_t>(nx) +
        static_cast<std::size_t>(sx);
    if (mask[src] != 0) {
        Scalar f_val = f_curr[static_cast<std::size_t>(opp) * n + dst];
        if constexpr (kMovingWall) {
            Scalar cu_w = 0.0f;
            if constexpr (cx != 0) cu_w += static_cast<Scalar>(cx) * wall_ux[src];
            if constexpr (cy != 0) cu_w += static_cast<Scalar>(cy) * wall_uy[src];
            if constexpr (cz != 0) cu_w += static_cast<Scalar>(cz) * wall_uz[src];
            f_val += (6.0f * kW[kDir]) * rho0 * cu_w;
        }
        return f_val;
    }
    return f_curr[static_cast<std::size_t>(kDir) * n + src];
}

// Inline Hecht & Harting (2010) 3D Zou-He velocity inlet (x = 0: u = (u_inlet, 0, 0)).
__device__ inline void apply_west_inlet_3d(
    Scalar f0, Scalar& f1, Scalar f2, Scalar f3, Scalar f4, Scalar f5, Scalar f6,
    Scalar& f7, Scalar f8, Scalar& f9, Scalar f10, Scalar& f11, Scalar f12,
    Scalar& f13, Scalar f14, Scalar f15, Scalar f16, Scalar f17, Scalar f18,
    Scalar u_inlet) {
    const Scalar s0 = f0 + (((f3 + f4) + (f5 + f6)) + ((f15 + f16) + (f17 + f18)));
    const Scalar s_minus = f2 + ((f8 + f10) + (f12 + f14));
    const Scalar rho_w = (s0 + 2.0f * s_minus) / (1.0f - u_inlet);
    const Scalar rho_u = rho_w * u_inlet;
    const Scalar ny_corr = 0.5f * ((f3 + f15 + f17) - (f4 + f16 + f18));
    const Scalar nz_corr = 0.5f * ((f5 + f15 + f18) - (f6 + f16 + f17));

    f1 = f2 + (1.0f / 3.0f) * rho_u;
    f7 = f8 + (1.0f / 6.0f) * rho_u - ny_corr;
    f9 = f10 + (1.0f / 6.0f) * rho_u + ny_corr;
    f11 = f12 + (1.0f / 6.0f) * rho_u - nz_corr;
    f13 = f14 + (1.0f / 6.0f) * rho_u + nz_corr;
}

// Inline Hecht & Harting (2010) 3D Zou-He constant-pressure outlet (x = nx - 1: rho = rho0, uy=uz=0).
__device__ inline void apply_east_outlet_3d(
    Scalar f0, Scalar f1, Scalar& f2, Scalar f3, Scalar f4, Scalar f5, Scalar f6,
    Scalar f7, Scalar& f8, Scalar f9, Scalar& f10, Scalar f11, Scalar& f12,
    Scalar f13, Scalar& f14, Scalar f15, Scalar f16, Scalar f17, Scalar f18,
    Scalar rho0) {
    const Scalar s0 = f0 + (((f3 + f4) + (f5 + f6)) + ((f15 + f16) + (f17 + f18)));
    const Scalar s_plus = f1 + ((f7 + f9) + (f11 + f13));
    const Scalar ux_out = -1.0f + (s0 + 2.0f * s_plus) / rho0;
    const Scalar rho_u = rho0 * ux_out;
    const Scalar ny_corr = 0.5f * ((f3 + f15 + f17) - (f4 + f16 + f18));
    const Scalar nz_corr = 0.5f * ((f5 + f15 + f18) - (f6 + f16 + f17));

    f2 = f1 - (1.0f / 3.0f) * rho_u;
    f8 = f7 - (1.0f / 6.0f) * rho_u + ny_corr;
    f10 = f9 - (1.0f / 6.0f) * rho_u - ny_corr;
    f12 = f11 - (1.0f / 6.0f) * rho_u + nz_corr;
    f14 = f13 - (1.0f / 6.0f) * rho_u - nz_corr;
}

} // namespace aero_rl::cuda::d3q19
