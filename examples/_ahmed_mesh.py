"""Watertight multi-part Ahmed Body (Ahmed et al. 1984) STL mesh generator.

Canonical proportions (meters): L=1.044, W=0.389, H=0.288, G=0.050, Rf=0.100, Ls=0.222.
Produces two closed, strictly outward-wound, z-mirror-symmetric TriangleMesh parts:
  - main body shell (body_id = 1): rounded front nose + flat mid-body + subdivided rear slant;
  - four cylindrical stilts (body_id = 2): ground-contacting legs slightly embedded into underbody.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from aero_rl import TriangleMesh

AHMED_L = 1.044
AHMED_W = 0.389
AHMED_H = 0.288
AHMED_G = 0.050
AHMED_RF = 0.100
AHMED_LS = 0.222
AHMED_STILT_D = 0.036  # Slightly thickened from 0.030 for clean >=2.8-cell lattice resolution.


def _rounded_rect_ring(
    half_w: float,
    y_bot: float,
    y_top: float,
    corner_r: float,
    n_top: int = 12,
    n_side: int = 10,
    n_arc: int = 4,
) -> NDArray[np.float64]:
    """Return (P, 2) (y, z) loop traversed clockwise looking along +x (strictly z-symmetric)."""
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

    # Traverse top (-z->+z), right (+y->-y), bottom (+z->-z), left (-y->+y) with corner arcs.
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
    """Build a 2-ring concentric watertight cap (no long center slivers) with outward winding."""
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
            tris.append([center, a_mid, b_mid])
            tris.append([a_mid, a_out, b_out])
            tris.append([a_mid, b_out, b_mid])
        else:
            tris.append([center, b_mid, a_mid])
            tris.append([a_mid, b_out, a_out])
            tris.append([a_mid, b_mid, b_out])
    return tris


def _build_cylinder_mesh(
    xc: float, zc: float, y_bot: float, y_top: float, radius: float, n_seg: int = 20
) -> TriangleMesh:
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    xs = xc + radius * np.cos(angles)
    zs = zc + radius * np.sin(angles)
    c_bot, c_top = [xc, y_bot, zc], [xc, y_top, zc]
    tris: list[list[list[float]]] = []
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        a = [float(xs[j]), y_bot, float(zs[j])]
        b = [float(xs[jn]), y_bot, float(zs[jn])]
        c = [float(xs[j]), y_top, float(zs[j])]
        d = [float(xs[jn]), y_top, float(zs[jn])]
        tris.append([a, c, d])
        tris.append([a, d, b])
        tris.append([c_bot, a, b])
        tris.append([c_top, d, c])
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
            tris.append([a, b, d])
            tris.append([a, d, c])
    tris.extend(_cap_ring(rings[-1][0], rings[-1][1], outward_plus_x=True))
    return TriangleMesh.from_triangles(np.asarray(tris, dtype=np.float64))


def build_ahmed_body_meshes(
    slant_deg: float, *, stilt_diameter: float = AHMED_STILT_D
) -> tuple[TriangleMesh, TriangleMesh]:
    """Build watertight canonical Ahmed Body main shell (id=1) and 4 cylindrical stilts (id=2)."""
    phi = math.radians(slant_deg)
    x_slant = AHMED_L - AHMED_LS * math.cos(phi)
    y_roof = AHMED_G + AHMED_H
    half_w = 0.5 * AHMED_W

    nose_thetas = np.linspace(0.0, 0.5 * math.pi, 10)
    x_stations = np.concatenate(
        [
            AHMED_RF * (1.0 - np.cos(nose_thetas)),
            np.linspace(AHMED_RF, x_slant, 14)[1:],
            np.linspace(x_slant, AHMED_L, 11)[1:],
        ]
    )

    rings: list[tuple[float, NDArray[np.float64]]] = []
    for x in x_stations:
        xv = float(x)
        if xv < AHMED_RF - 1e-12:
            cos_t = max(0.0, min(1.0, 1.0 - xv / AHMED_RF))
            sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
            inset = AHMED_RF * (1.0 - sin_t)
            hw, yb, yt = half_w - inset, AHMED_G + inset, y_roof - inset
            rc = 0.5 * AHMED_RF * (2.0 * sin_t * cos_t)
        elif xv <= x_slant + 1e-12:
            hw, yb, yt, rc = half_w, AHMED_G, y_roof, 0.0
        else:
            hw, yb, rc = half_w, AHMED_G, 0.0
            yt = y_roof - (xv - x_slant) * math.tan(phi)
        rings.append((xv, _rounded_rect_ring(hw, yb, yt, rc)))

    body_mesh = _loft_rings(rings)
    # 4 cylindrical stilts embedded slightly (+0.015) into the flat underbody for gap-free union.
    r_s = 0.5 * stilt_diameter
    z_s = half_w - 0.0465
    stilts_mesh = TriangleMesh.merge(
        [
            _build_cylinder_mesh(xs, zs, 0.0, AHMED_G + 0.015, r_s)
            for xs in (0.200, 0.814)
            for zs in (-z_s, +z_s)
        ]
    )
    if body_mesh.volume <= 0.0 or stilts_mesh.volume <= 0.0:
        raise RuntimeError("Generated Ahmed Body STL meshes must have positive outward volume.")
    return body_mesh, stilts_mesh
