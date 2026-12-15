"""Watertight canonical Ahmed-proportion fastback body + 4 stilts STL preset generator."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from aero_rl._mesh_core import TriangleMesh

# Canonical Ahmed et al. (1984) proportions (meters), default 25-deg high-drag C-pillar vortex.
FASTBACK_L = 1.044
FASTBACK_W = 0.389
FASTBACK_H = 0.288
FASTBACK_G = 0.050
FASTBACK_RF = 0.100
FASTBACK_LS = 0.222
FASTBACK_STILT_D = 0.036


def _rounded_rect_ring(
    half_w: float,
    y_bot: float,
    y_top: float,
    corner_r: float,
    n_top: int = 12,
    n_side: int = 10,
    n_arc: int = 4,
) -> NDArray[np.float64]:
    r = min(max(corner_r, 0.0), half_w - 1e-6, 0.5 * (y_top - y_bot) - 1e-6)
    z_in = half_w - r
    yt_in, yb_in = y_top - r, y_bot + r
    pts: list[tuple[float, float]] = []

    def add_seg(y0: float, z0: float, y1: float, z1: float, n: int) -> None:
        for k in range(n):
            t = k / n
            pts.append((y0 + t * (y1 - y0), z0 + t * (z1 - z0)))

    def add_arc(cy: float, cz: float, a0: float, a1: float) -> None:
        for k in range(n_arc):
            a = a0 + (a1 - a0) * (k / n_arc)
            pts.append((cy + r * math.cos(a), cz + r * math.sin(a)))

    add_seg(y_top, -z_in, y_top, +z_in, n_top)
    add_arc(yt_in, +z_in, 0.0, 0.5 * math.pi)
    add_seg(yt_in, +half_w, yb_in, +half_w, n_side)
    add_arc(yb_in, +z_in, 0.5 * math.pi, math.pi)
    add_seg(y_bot, +z_in, y_bot, -z_in, n_top)
    add_arc(yb_in, -z_in, math.pi, 1.5 * math.pi)
    add_seg(yb_in, -half_w, yt_in, -half_w, n_side)
    add_arc(yt_in, -z_in, 1.5 * math.pi, 2.0 * math.pi)
    return np.asarray(pts, dtype=np.float64)


def _cap_ring(
    x_val: float, ring_yz: NDArray[np.float64], outward_plus_x: bool
) -> list[list[list[float]]]:
    yc = 0.5 * (float(ring_yz[:, 0].min()) + float(ring_yz[:, 0].max()))
    center = [x_val, yc, 0.0]
    mid_yz = 0.5 * ring_yz + np.array([0.5 * yc, 0.0])
    n_p = ring_yz.shape[0]
    tris: list[list[list[float]]] = []
    for j in range(n_p):
        jn = (j + 1) % n_p
        a_out = [x_val, float(ring_yz[j, 0]), float(ring_yz[j, 1])]
        b_out = [x_val, float(ring_yz[jn, 0]), float(ring_yz[jn, 1])]
        a_mid = [x_val, float(mid_yz[j, 0]), float(mid_yz[j, 1])]
        b_mid = [x_val, float(mid_yz[jn, 0]), float(mid_yz[jn, 1])]
        if outward_plus_x:
            tris.extend(([center, a_mid, b_mid], [a_mid, a_out, b_out], [a_mid, b_out, b_mid]))
        else:
            tris.extend(([center, b_mid, a_mid], [a_mid, b_out, a_out], [a_mid, b_mid, b_out]))
    return tris


def _cylinder_mesh(
    xc: float, zc: float, y_bot: float, y_top: float, radius: float, n_seg: int = 20
) -> TriangleMesh:
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    xs = xc + radius * np.cos(angles)
    zs = zc + radius * np.sin(angles)
    c_bot, c_top = [xc, y_bot, zc], [xc, y_top, zc]
    tris: list[list[list[float]]] = []
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        a, b = [float(xs[j]), y_bot, float(zs[j])], [float(xs[jn]), y_bot, float(zs[jn])]
        c, d = [float(xs[j]), y_top, float(zs[j])], [float(xs[jn]), y_top, float(zs[jn])]
        tris.extend(([a, c, d], [a, d, b], [c_bot, a, b], [c_top, d, c]))
    return TriangleMesh.from_triangles(np.asarray(tris, dtype=np.float64))


def _loft_rings(rings: list[tuple[float, NDArray[np.float64]]]) -> TriangleMesh:
    tris: list[list[list[float]]] = []
    tris.extend(_cap_ring(rings[0][0], rings[0][1], outward_plus_x=False))
    for i in range(len(rings) - 1):
        x0, r0 = rings[i]
        x1, r1 = rings[i + 1]
        n_p = r0.shape[0]
        for j in range(n_p):
            jn = (j + 1) % n_p
            a = [x0, float(r0[j, 0]), float(r0[j, 1])]
            b = [x0, float(r0[jn, 0]), float(r0[jn, 1])]
            c = [x1, float(r1[j, 0]), float(r1[j, 1])]
            d = [x1, float(r1[jn, 0]), float(r1[jn, 1])]
            tris.extend(([a, b, d], [a, d, c]))
    tris.extend(_cap_ring(rings[-1][0], rings[-1][1], outward_plus_x=True))
    return TriangleMesh.from_triangles(np.asarray(tris, dtype=np.float64))


def make_fastback_body_meshes(
    slant_deg: float = 25.0,
    *,
    stilt_diameter: float = FASTBACK_STILT_D,
    stilt_embed: float = 0.085,
) -> tuple[TriangleMesh, TriangleMesh]:
    """Build watertight Ahmed-proportion fastback body (id=1) + 4 stilts (id=2) STL preset."""
    if not np.isfinite(slant_deg) or not (0.0 <= slant_deg <= 60.0):
        raise ValueError(f"slant_deg must be in [0, 60], got {slant_deg}.")
    if stilt_diameter <= 0.0 or stilt_embed <= 0.0:
        raise ValueError("stilt_diameter and stilt_embed must be strictly positive.")

    phi = math.radians(float(slant_deg))
    x_slant = FASTBACK_L - FASTBACK_LS * math.cos(phi)
    y_roof = FASTBACK_G + FASTBACK_H
    half_w = 0.5 * FASTBACK_W

    nose_thetas = np.linspace(0.0, 0.5 * math.pi, 10)
    x_stations = np.concatenate(
        [
            FASTBACK_RF * (1.0 - np.cos(nose_thetas)),
            np.linspace(FASTBACK_RF, x_slant, 16)[1:],
            np.linspace(x_slant, FASTBACK_L, 12)[1:],
        ]
    )
    rings: list[tuple[float, NDArray[np.float64]]] = []
    for x in x_stations:
        xv = float(x)
        if xv < FASTBACK_RF - 1e-12:
            cos_t = max(0.0, min(1.0, 1.0 - xv / FASTBACK_RF))
            sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
            inset = FASTBACK_RF * (1.0 - sin_t)
            hw, yb, yt = half_w - inset, FASTBACK_G + inset, y_roof - inset
            rc = 0.5 * FASTBACK_RF * (2.0 * sin_t * cos_t)
        elif xv <= x_slant + 1e-12:
            hw, yb, yt, rc = half_w, FASTBACK_G, y_roof, 0.0
        else:
            hw, yb, rc = half_w, FASTBACK_G, 0.0
            yt = y_roof - (xv - x_slant) * math.tan(phi)
        rings.append((xv, _rounded_rect_ring(hw, yb, yt, rc)))

    body_mesh = _loft_rings(rings)
    # Embed stilts securely into underbody & inset from flanks so diffuser/boat-tail stays clean.
    r_s = 0.5 * float(stilt_diameter)
    z_s = half_w - 0.066
    y_top = FASTBACK_G + min(float(stilt_embed), 0.35 * FASTBACK_H)
    stilts_mesh = TriangleMesh.merge(
        [
            _cylinder_mesh(xs, zs, 0.0, y_top, r_s)
            for xs in (0.200, 0.814)
            for zs in (-z_s, +z_s)
        ]
    )
    return body_mesh, stilts_mesh
