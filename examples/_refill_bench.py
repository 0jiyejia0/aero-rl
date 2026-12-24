"""Quantitative Hot-Start Neighborhood Refill (v0.8b) vs. Legacy Zero-Init (v0.7) Benchmark."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import (
    AirfoilParams,
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    Wing3DParams,
    create_solver,
    naca4_mask,
    wing3d_mask,
)

_CX2 = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.intp)
_CY2 = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.intp)
_OPP2 = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.intp)
_W2 = np.array(
    [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36], dtype=np.float64
)

_CX3 = np.array([0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0], dtype=np.intp)
_CY3 = np.array([0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1], dtype=np.intp)
_CZ3 = np.array([0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1], dtype=np.intp)
_W3 = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12, dtype=np.float64)


def _feq_2d(
    rho: NDArray[np.float64], ux: NDArray[np.float64], uy: NDArray[np.float64]
) -> NDArray[np.float64]:
    usq = ux * ux + uy * uy
    base = 1.0 - 1.5 * usq
    out = np.empty((9, *rho.shape), dtype=np.float64)
    for i in range(9):
        cu = _CX2[i] * ux + _CY2[i] * uy
        out[i] = _W2[i] * rho * (base + 3.0 * cu + 4.5 * cu * cu)
    return out


def _dilate_mask_2d(mask: NDArray[np.bool_], radius: int = 2) -> NDArray[np.bool_]:
    out = mask.copy()
    for _ in range(radius):
        pad = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            pad[:-2, :-2] | pad[:-2, 1:-1] | pad[:-2, 2:]
            | pad[1:-1, :-2] | pad[1:-1, 1:-1] | pad[1:-1, 2:]
            | pad[2:, :-2] | pad[2:, 1:-1] | pad[2:, 2:]
        )
    return out


def _sim_2d_post_morph_drho(
    rho_init: NDArray[np.float64],
    ux_init: NDArray[np.float64],
    uy_init: NDArray[np.float64],
    rho_ref: NDArray[np.float64],
    mask: NDArray[np.uint8],
    eval_zone: NDArray[np.bool_],
    nu: float,
    n_steps: int,
) -> list[float]:
    """Run exact D2Q9 BGK/bounce-back steps to measure local morph acoustic impulse |drho|."""
    solid = mask != 0
    f = _feq_2d(rho_init, ux_init, uy_init)
    omega = 1.0 / (3.0 * nu + 0.5)

    # Measure peak |rho(t) - rho_ref| inside the local morph zone (exposed cells + fluid halo).
    trace = [float(np.max(np.abs(rho_init[eval_zone] - rho_ref[eval_zone])))]
    for _ in range(n_steps):
        rho = np.sum(f, axis=0)
        ux = ((f[1] + f[5] + f[8]) - (f[3] + f[6] + f[7])) / np.maximum(rho, 1e-6)
        uy = ((f[2] + f[5] + f[6]) - (f[4] + f[7] + f[8])) / np.maximum(rho, 1e-6)
        feq = _feq_2d(rho, ux, uy)
        f_post = f - omega * (f - feq)
        f_next = np.empty_like(f)
        for i in range(9):
            rolled = np.roll(np.roll(f_post[i], int(_CY2[i]), axis=0), int(_CX2[i]), axis=1)
            src_solid = np.roll(np.roll(solid, int(_CY2[i]), axis=0), int(_CX2[i]), axis=1)
            f_next[i] = np.where(src_solid, f_post[int(_OPP2[i])], rolled)
        # Keep outer channel boundaries frozen to isolate the local airfoil morph acoustic wave.
        f_next[:, 0, :] = f[:, 0, :]
        f_next[:, -1, :] = f[:, -1, :]
        f_next[:, :, 0] = f[:, :, 0]
        f_next[:, :, -1] = f[:, :, -1]
        f_next[:, solid] = f[:, solid]
        f = f_next
        rho_new = np.sum(f, axis=0)
        trace.append(float(np.max(np.abs(rho_new[eval_zone] - rho_ref[eval_zone]))))
    return trace


def _refill_2d_numpy(
    rho: NDArray[np.float64],
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    old_mask: NDArray[np.uint8],
    new_mask: NDArray[np.uint8],
    rho0: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    r_out, u_out, v_out = rho.copy(), ux.copy(), uy.copy()
    exposed = (old_mask != 0) & (new_mask == 0)
    persist = (old_mask == 0) & (new_mask == 0)
    ny, nx = old_mask.shape
    ys, xs = np.nonzero(exposed)
    for y, x in zip(ys, xs, strict=True):
        sr = sx = sy = 0.0
        cnt = 0
        for i in range(1, 9):
            nby, nbx = int(y + _CY2[i]), int(x + _CX2[i])
            if 0 <= nby < ny and 0 <= nbx < nx and persist[nby, nbx]:
                sr += rho[nby, nbx]
                sx += ux[nby, nbx]
                sy += uy[nby, nbx]
                cnt += 1
        if cnt > 0:
            r_out[y, x], u_out[y, x], v_out[y, x] = sr / cnt, sx / cnt, sy / cnt
        else:
            r_out[y, x], u_out[y, x], v_out[y, x] = rho0, 0.0, 0.0
    solid = new_mask != 0
    r_out[solid], u_out[solid], v_out[solid] = rho0, 0.0, 0.0
    return r_out, u_out, v_out


def run_refill_pressure_spike_benchmark(
    backend: str = "cpu",
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Compare v0.8b hot-start neighborhood Refill vs. v0.7 zero-init on 2D airfoil & 3D wing.

    Uses ChannelNoSlip wind-tunnel flow (nonzero streamwise pressure gradient so local rho != rho0)
    to measure both immediate t=0 monopole density shock and post-morph acoustic peak |drho|.
    """
    # --- 1. 2D NACA0014 Airfoil Morph (AoA 4 deg -> 8 deg) ---
    nx2, ny2, chord2 = (64, 32, 14.0) if smoke else (160, 64, 32.0)
    u2, re2 = 0.06, 100.0
    nu2 = u2 * chord2 / re2
    warmup2 = 80 if smoke else 500
    n_post = 6 if smoke else 15

    xp2, yp2 = 0.30 * nx2, 0.5 * (ny2 - 1)
    m2_old = naca4_mask(nx2, ny2, chord2, xp2, yp2, params=AirfoilParams(t=0.14, alpha_deg=4.0))
    m2_new = naca4_mask(nx2, ny2, chord2, xp2, yp2, params=AirfoilParams(t=0.14, alpha_deg=8.0))
    cfg2 = SolverConfig(
        nx=nx2, ny=ny2, nu=nu2, u_inlet=u2, rho0=1.0,
        collision=CollisionModel.TRT, boundary=BoundaryCondition.ChannelNoSlip,
    )
    s2 = create_solver(backend, cfg2)
    s2.set_obstacle_mask(m2_old)
    s2.reset()
    s2.step(warmup2)
    rho_pre = s2.density().astype(np.float64).copy()
    ux_pre = s2.velocity_x().astype(np.float64).copy()
    uy_pre = s2.velocity_y().astype(np.float64).copy()

    # Exact v0.8b C++ solver hot-start Refill trace on newly exposed cells.
    s2.set_obstacle_mask(m2_new)
    rho_ref_2d = s2.density().astype(np.float64).copy()
    exposed_2d = (m2_old != 0) & (m2_new == 0)
    cpp_refill_trace = [0.0]
    for _ in range(n_post):
        s2.step(1)
        r_now = s2.density().astype(np.float64)
        cpp_refill_trace.append(float(np.max(np.abs(r_now[exposed_2d] - rho_ref_2d[exposed_2d]))))

    # Controlled comparison from identical pre-morph flow: v0.7 Zero-Init vs. v0.8b Refill.
    r_z, u_z, v_z = rho_pre.copy(), ux_pre.copy(), uy_pre.copy()
    r_z[exposed_2d | (m2_new != 0)] = 1.0
    u_z[exposed_2d | (m2_new != 0)] = 0.0
    v_z[exposed_2d | (m2_new != 0)] = 0.0
    r_r, u_r, v_r = _refill_2d_numpy(rho_pre, ux_pre, uy_pre, m2_old, m2_new, rho0=1.0)
    zero_trace_2d = _sim_2d_post_morph_drho(
        r_z, u_z, v_z, r_r, m2_new, exposed_2d, nu2, n_post
    )
    refill_trace_2d = _sim_2d_post_morph_drho(
        r_r, u_r, v_r, r_r, m2_new, exposed_2d, nu2, n_post
    )

    peak_zero_2d = float(max(zero_trace_2d))
    peak_refill_2d = float(max(refill_trace_2d))
    drop_2d_pct = 100.0 * (peak_zero_2d - peak_refill_2d) / max(peak_zero_2d, 1e-12)

    # --- 2. 3D Finite-Span Wing Morph (AoA 4 deg -> 8 deg) ---
    nx3, ny3, nz3 = (36, 20, 20) if smoke else (96, 48, 48)
    c3, span3 = (8.0, 10.0) if smoke else (18.0, 26.0)
    u3, re3 = 0.08, 100.0
    nu3 = u3 * c3 / re3
    warmup3 = 60 if smoke else 250
    xp3, yp3 = 0.28 * nx3, 0.5 * (ny3 - 1)
    m3_old, _ = wing3d_mask(nx3, ny3, nz3, c3, span3, xp3, yp3, params=Wing3DParams(alpha_deg=4.0))
    m3_new, _ = wing3d_mask(nx3, ny3, nz3, c3, span3, xp3, yp3, params=Wing3DParams(alpha_deg=8.0))
    cfg3 = SolverConfig(
        nx=nx3, ny=ny3, nz=nz3, nu=nu3, u_inlet=u3, rho0=1.0,
        collision=CollisionModel.TRT, boundary=BoundaryCondition.ChannelNoSlip,
    )
    s3 = create_solver(backend, cfg3)
    s3.set_obstacle_mask(m3_old)
    s3.reset()
    s3.step(warmup3)
    rho3_pre = s3.density().astype(np.float64).copy()
    ux3_pre = s3.velocity_x().astype(np.float64).copy()
    uy3_pre = s3.velocity_y().astype(np.float64).copy()
    uz3_pre = s3.velocity_z().astype(np.float64).copy()

    s3.set_obstacle_mask(m3_new)
    rho3_refill = s3.density().astype(np.float64).copy()
    s3.step(1)
    rho3_step1 = s3.density().astype(np.float64).copy()

    exposed_3d = (m3_old != 0) & (m3_new == 0)
    t0_zero_3d = float(np.max(np.abs(1.0 - rho3_refill[exposed_3d])))
    rms_zero_3d = float(np.sqrt(np.mean((1.0 - rho3_refill[exposed_3d]) ** 2)))
    diff_3d = rho3_step1[exposed_3d] - rho3_refill[exposed_3d]
    peak_refill_3d_cpp = float(np.max(np.abs(diff_3d)))
    rms_refill_3d_cpp = float(np.sqrt(np.mean(diff_3d**2)))

    ez, ey, ex = np.nonzero(exposed_3d)
    t1_zero_3d = 0.0
    for z, y, x in zip(ez, ey, ex, strict=True):
        rho_in_z = _W3[0] * 1.0
        for i in range(1, 19):
            sz, sy, sx = int(z - _CZ3[i]), int(y - _CY3[i]), int(x - _CX3[i])
            if 0 <= sz < nz3 and 0 <= sy < ny3 and 0 <= sx < nx3 and m3_new[sz, sy, sx] == 0:
                if exposed_3d[sz, sy, sx]:
                    r_nb_z, vx_z, vy_z, vz_z = 1.0, 0.0, 0.0, 0.0
                else:
                    r_nb_z = rho3_pre[sz, sy, sx]
                    vx_z, vy_z, vz_z = ux3_pre[sz, sy, sx], uy3_pre[sz, sy, sx], uz3_pre[sz, sy, sx]
                cu_z = _CX3[i] * vx_z + _CY3[i] * vy_z + _CZ3[i] * vz_z
                usq_nb_z = vx_z * vx_z + vy_z * vy_z + vz_z * vz_z
                rho_in_z += _W3[i] * r_nb_z * (
                    1.0 - 1.5 * usq_nb_z + 3.0 * cu_z + 4.5 * cu_z * cu_z
                )
            else:
                rho_in_z += _W3[i] * 1.0
        t1_zero_3d = max(t1_zero_3d, abs(rho_in_z - rho3_refill[z, y, x]))

    peak_zero_3d = max(t0_zero_3d, t1_zero_3d)
    drop_3d_peak_pct = 100.0 * (peak_zero_3d - peak_refill_3d_cpp) / max(peak_zero_3d, 1e-12)
    drop_3d_rms_pct = 100.0 * (rms_zero_3d - rms_refill_3d_cpp) / max(rms_zero_3d, 1e-12)
    return {
        "airfoil_2d": {
            "grid": [nx2, ny2],
            "n_exposed_cells": int(np.sum(exposed_2d)),
            "zero_init_drho_trace": zero_trace_2d,
            "refill_drho_trace": refill_trace_2d,
            "cpp_refill_drho_trace": cpp_refill_trace,
            "step0_zero_init_max_drho": float(zero_trace_2d[0]),
            "step1_zero_init_max_drho": float(zero_trace_2d[1]),
            "step1_refill_max_drho": float(refill_trace_2d[1]),
            "step1_cpp_refill_max_drho": float(cpp_refill_trace[1]),
            "peak_zero_init_max_drho": peak_zero_2d,
            "peak_refill_max_drho": peak_refill_2d,
            "peak_cpp_refill_max_drho": float(max(cpp_refill_trace)),
            "spike_reduction_pct": float(drop_2d_pct),
        },
        "wing_3d": {
            "grid": [nx3, ny3, nz3],
            "n_exposed_cells": int(np.sum(exposed_3d)),
            "step0_zero_init_max_drho": t0_zero_3d,
            "step1_zero_init_max_drho": t1_zero_3d,
            "peak_zero_init_max_drho": peak_zero_3d,
            "peak_refill_max_drho": peak_refill_3d_cpp,
            "rms_zero_init_drho": rms_zero_3d,
            "rms_refill_drho": rms_refill_3d_cpp,
            "spike_reduction_pct": float(drop_3d_peak_pct),
            "rms_reduction_pct": float(drop_3d_rms_pct),
        },
    }
