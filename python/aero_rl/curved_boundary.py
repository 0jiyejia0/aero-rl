"""Zero-dependency sub-grid wall distance q extraction for 2D/3D Bouzidi (2001) curved boundaries.

Uses only Python stdlib + NumPy. Direction indices match aero-rl's C++ D2Q9 / D3Q19 tables:
  - 2D D2Q9:  fluid_cells (K, 2) as (y, x), dirs (K,) uint8 in [1..8],  q (K,) float32 in (0, 1]
  - 3D D3Q19: fluid_cells (K, 3) as (z, y, x), dirs (K,) uint8 in [1..18], q (K,) float32 in (0, 1]
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from aero_rl._curved_mesh import (
    _PAIR_CHUNK_SIZE,
    build_triangle_hash_csr,
    expand_3d_box_bins,
    moller_trumbore_chunk,
)
from aero_rl._mesh_core import TriangleMesh
from aero_rl.cst import cst_curved_links
from aero_rl.geometry import AirfoilParams, _naca4_camber_line, _naca4_half_thickness
from aero_rl.geometry_3d import DEFAULT_WING_THICKNESS, WING_CAMBER_POS, Wing3DParams

# Exact D2Q9 & D3Q19 discrete velocity tables matching src/core/validation.hpp.
_CX2 = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.intp)
_CY2 = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.intp)

_CX3 = np.array(
    [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0], dtype=np.intp
)
_CY3 = np.array(
    [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1], dtype=np.intp
)
_CZ3 = np.array(
    [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1], dtype=np.intp
)


def _validate_q_params(q_min: float, default_q: float) -> None:
    if not np.isfinite(q_min) or not (0.0 < q_min <= 1.0):
        raise ValueError(f"q_min must be finite and in (0, 1], got {q_min}.")
    if not np.isfinite(default_q) or not (0.0 < default_q <= 1.0):
        raise ValueError(f"default_q must be finite and in (0, 1], got {default_q}.")


def _find_fluid_to_solid_links_2d(
    mask: NDArray[np.uint8], *, periodic: bool = False
) -> tuple[NDArray[np.intp], NDArray[np.uint8]]:
    """Enumerate all D2Q9 fluid->solid links as (coords (K, 2) [y, x], dirs (K,) uint8)."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D obstacle mask (ny, nx), got shape {mask.shape}.")
    ny, nx = mask.shape
    solid = mask != 0
    fluid = ~solid
    ys_list: list[NDArray[np.intp]] = []
    xs_list: list[NDArray[np.intp]] = []
    ds_list: list[NDArray[np.uint8]] = []

    for d in range(1, 9):
        dx, dy = int(_CX2[d]), int(_CY2[d])
        if periodic:
            nb_solid = np.roll(solid, shift=(-dy, -dx), axis=(0, 1))
            iy, ix = np.nonzero(fluid & nb_solid)
        else:
            x0, x1 = max(0, -dx), nx - max(0, dx)
            y0, y1 = max(0, -dy), ny - max(0, dy)
            hit = fluid[y0:y1, x0:x1] & solid[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            iy, ix = np.nonzero(hit)
            iy = iy + y0
            ix = ix + x0
        if iy.size > 0:
            ys_list.append(iy.astype(np.intp, copy=False))
            xs_list.append(ix.astype(np.intp, copy=False))
            ds_list.append(np.full(iy.size, d, dtype=np.uint8))

    if not ys_list:
        return np.empty((0, 2), dtype=np.intp), np.empty(0, dtype=np.uint8)
    coords = np.column_stack([np.concatenate(ys_list), np.concatenate(xs_list)])
    return np.ascontiguousarray(coords, dtype=np.intp), np.concatenate(ds_list)


def _find_fluid_to_solid_links_3d(
    mask: NDArray[np.uint8], *, periodic: bool = False
) -> tuple[NDArray[np.intp], NDArray[np.uint8]]:
    """Enumerate all D3Q19 fluid->solid links as (coords (K, 3) [z, y, x], dirs (K,) uint8)."""
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D obstacle mask (nz, ny, nx), got shape {mask.shape}.")
    nz, ny, nx = mask.shape
    solid = mask != 0
    fluid = ~solid
    zs_list: list[NDArray[np.intp]] = []
    ys_list: list[NDArray[np.intp]] = []
    xs_list: list[NDArray[np.intp]] = []
    ds_list: list[NDArray[np.uint8]] = []

    for d in range(1, 19):
        dx, dy, dz = int(_CX3[d]), int(_CY3[d]), int(_CZ3[d])
        if periodic:
            nb_solid = np.roll(solid, shift=(-dz, -dy, -dx), axis=(0, 1, 2))
            iz, iy, ix = np.nonzero(fluid & nb_solid)
        else:
            x0, x1 = max(0, -dx), nx - max(0, dx)
            y0, y1 = max(0, -dy), ny - max(0, dy)
            z0, z1 = max(0, -dz), nz - max(0, dz)
            hit = (
                fluid[z0:z1, y0:y1, x0:x1]
                & solid[z0 + dz : z1 + dz, y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            )
            iz, iy, ix = np.nonzero(hit)
            iz = iz + z0
            iy = iy + y0
            ix = ix + x0
        if iz.size > 0:
            zs_list.append(iz.astype(np.intp, copy=False))
            ys_list.append(iy.astype(np.intp, copy=False))
            xs_list.append(ix.astype(np.intp, copy=False))
            ds_list.append(np.full(iz.size, d, dtype=np.uint8))

    if not zs_list:
        return np.empty((0, 3), dtype=np.intp), np.empty(0, dtype=np.uint8)
    coords = np.column_stack(
        [np.concatenate(zs_list), np.concatenate(ys_list), np.concatenate(xs_list)]
    )
    return np.ascontiguousarray(coords, dtype=np.intp), np.concatenate(ds_list)


def _solve_quadratic_q(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
    q_min: float,
    default_q: float,
) -> NDArray[np.float32]:
    """Return smallest root in [0, 1] of a*q^2 + b*q + c = 0 (handles both external & internal)."""
    disc = b * b - 4.0 * a * c
    has_root = (a > 0.0) & (disc >= -1e-9)
    sqrt_d = np.sqrt(np.maximum(disc, 0.0))
    inv_2a = np.where(a > 0.0, 0.5 / np.where(a > 0.0, a, 1.0), 0.0)
    t1 = (-b - sqrt_d) * inv_2a
    t2 = (-b + sqrt_d) * inv_2a

    tol = 1e-6
    ok1 = has_root & (t1 >= -tol) & (t1 <= 1.0 + tol)
    ok2 = has_root & (t2 >= -tol) & (t2 <= 1.0 + tol)
    q = np.full(a.shape, float(default_q), dtype=np.float64)
    q = np.where(ok2, np.clip(t2, q_min, 1.0), q)
    q = np.where(ok1, np.clip(t1, q_min, 1.0), q)
    return np.ascontiguousarray(q, dtype=np.float32)


def cylinder_curved_links(
    mask: NDArray[np.uint8],
    cx: float,
    cy: float,
    radius: float,
    *,
    q_min: float = 1e-3,
    default_q: float = 0.5,
    periodic: bool = False,
) -> tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]]:
    """Compute exact analytical Bouzidi wall distances q for a 2D circle / cylinder mask."""
    _validate_q_params(q_min, default_q)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"Cylinder radius must be finite and > 0, got {radius}.")
    coords, dirs = _find_fluid_to_solid_links_2d(mask, periodic=periodic)
    if coords.shape[0] == 0:
        return coords, dirs, np.empty(0, dtype=np.float32)

    ox = coords[:, 1].astype(np.float64) - float(cx)
    oy = coords[:, 0].astype(np.float64) - float(cy)
    dx = _CX2[dirs].astype(np.float64)
    dy = _CY2[dirs].astype(np.float64)
    a = dx * dx + dy * dy
    b = 2.0 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - float(radius) * float(radius)
    return coords, dirs, _solve_quadratic_q(a, b, c, q_min, default_q)


def sphere_curved_links(
    mask: NDArray[np.uint8],
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    *,
    q_min: float = 1e-3,
    default_q: float = 0.5,
    periodic: bool = False,
) -> tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]]:
    """Compute exact analytical Bouzidi wall distances q for a 3D sphere mask."""
    _validate_q_params(q_min, default_q)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"Sphere radius must be finite and > 0, got {radius}.")
    coords, dirs = _find_fluid_to_solid_links_3d(mask, periodic=periodic)
    if coords.shape[0] == 0:
        return coords, dirs, np.empty(0, dtype=np.float32)

    ox = coords[:, 2].astype(np.float64) - float(cx)
    oy = coords[:, 1].astype(np.float64) - float(cy)
    oz = coords[:, 0].astype(np.float64) - float(cz)
    dx = _CX3[dirs].astype(np.float64)
    dy = _CY3[dirs].astype(np.float64)
    dz = _CZ3[dirs].astype(np.float64)
    a = dx * dx + dy * dy + dz * dz
    b = 2.0 * (ox * dx + oy * dy + oz * dz)
    c = ox * ox + oy * oy + oz * oz - float(radius) * float(radius)
    return coords, dirs, _solve_quadratic_q(a, b, c, q_min, default_q)


def box_channel_curved_links(
    mask: NDArray[np.uint8],
    y_bot: float,
    y_top: float,
    *,
    q_min: float = 1e-3,
    default_q: float = 0.5,
    periodic: bool = False,
) -> tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]]:
    """Compute exact Bouzidi wall distances q for horizontal planar walls at y = y_bot, y_top."""
    _validate_q_params(q_min, default_q)
    if not (np.isfinite(y_bot) and np.isfinite(y_top)) or y_top <= y_bot:
        raise ValueError(f"Expected finite y_bot < y_top, got ({y_bot}, {y_top}).")

    if mask.ndim == 2:
        coords, dirs = _find_fluid_to_solid_links_2d(mask, periodic=periodic)
        if coords.shape[0] == 0:
            return coords, dirs, np.empty(0, dtype=np.float32)
        yf = coords[:, 0].astype(np.float64)
        dy = _CY2[dirs].astype(np.float64)
    elif mask.ndim == 3:
        coords, dirs = _find_fluid_to_solid_links_3d(mask, periodic=periodic)
        if coords.shape[0] == 0:
            return coords, dirs, np.empty(0, dtype=np.float32)
        yf = coords[:, 1].astype(np.float64)
        dy = _CY3[dirs].astype(np.float64)
    else:
        raise ValueError(f"Expected 2D or 3D mask, got ndim={mask.ndim}.")

    tol = 1e-6
    q = np.full(coords.shape[0], float(default_q), dtype=np.float64)
    down = dy < 0.0
    q_down = (float(y_bot) - yf) / np.where(down, dy, -1.0)
    ok_down = down & (q_down >= -tol) & (q_down <= 1.0 + tol)
    q = np.where(ok_down, np.clip(q_down, q_min, 1.0), q)

    up = dy > 0.0
    q_up = (float(y_top) - yf) / np.where(up, dy, 1.0)
    ok_up = up & (q_up >= -tol) & (q_up <= 1.0 + tol)
    q = np.where(ok_up, np.clip(q_up, q_min, 1.0), q)
    return coords, dirs, np.ascontiguousarray(q, dtype=np.float32)


def _naca4_inside(
    x_bar: NDArray[np.float64],
    y_bar: NDArray[np.float64],
    m: float,
    p: float,
    t: float,
) -> NDArray[np.bool_]:
    """Exact NACA 4-digit interior predicate matching geometry.naca4_mask."""
    x_clamped = np.clip(x_bar, 0.0, 1.0)
    y_t = _naca4_half_thickness(x_clamped, t)
    y_c = _naca4_camber_line(x_clamped, m, p)
    return (x_bar >= 0.0) & (x_bar <= 1.0) & (np.abs(y_bar - y_c) <= y_t)


def naca4_curved_links(
    mask: NDArray[np.uint8],
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams | None = None,
    *,
    q_min: float = 1e-3,
    default_q: float = 0.5,
    periodic: bool = False,
) -> tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]]:
    """Compute exact sub-grid Bouzidi wall distances q for a 2D NACA 4-digit airfoil mask.

    Reuses aero_rl.geometry._naca4_camber_line / _naca4_half_thickness (single source of truth)
    and runs 40 rounds of vectorized bisection (~1e-12 precision) across all fluid->solid links,
    avoiding leading-edge sqrt(x_bar) derivative singularities and sharp trailing-edge issues.
    """
    _validate_q_params(q_min, default_q)
    if not np.isfinite(chord) or chord <= 0.0:
        raise ValueError(f"Chord must be finite and > 0, got {chord}.")
    if not (np.isfinite(x_pivot) and np.isfinite(y_pivot)):
        raise ValueError(f"Pivot coordinates must be finite, got ({x_pivot}, {y_pivot}).")
    params = AirfoilParams() if params is None else params
    params.validate()

    coords, dirs = _find_fluid_to_solid_links_2d(mask, periodic=periodic)
    if coords.shape[0] == 0:
        return coords, dirs, np.empty(0, dtype=np.float32)

    # Rotate link origins and lattice direction vectors once into airfoil chord coordinates.
    inv_c = 1.0 / float(chord)
    alpha = np.deg2rad(params.alpha_deg)
    cos_a = float(np.cos(alpha))
    sin_a = float(np.sin(alpha))

    ox = coords[:, 1].astype(np.float64) - float(x_pivot)
    oy = coords[:, 0].astype(np.float64) - float(y_pivot)
    dx = _CX2[dirs].astype(np.float64)
    dy = _CY2[dirs].astype(np.float64)

    x_bar0 = (0.25 * float(chord) + ox * cos_a - oy * sin_a) * inv_c
    y_bar0 = (ox * sin_a + oy * cos_a) * inv_c
    dx_bar = (dx * cos_a - dy * sin_a) * inv_c
    dy_bar = (dx * sin_a + dy * cos_a) * inv_c

    in0 = _naca4_inside(x_bar0, y_bar0, params.m, params.p, params.t)
    in1 = _naca4_inside(x_bar0 + dx_bar, y_bar0 + dy_bar, params.m, params.p, params.t)
    bracketed = (~in0) & in1

    q_out = np.full(coords.shape[0], float(default_q), dtype=np.float64)
    if np.any(bracketed):
        xb0 = x_bar0[bracketed]
        yb0 = y_bar0[bracketed]
        dxb = dx_bar[bracketed]
        dyb = dy_bar[bracketed]
        lo = np.zeros(xb0.shape, dtype=np.float64)
        hi = np.ones(xb0.shape, dtype=np.float64)
        # 40 bisection iterations shrink every bracket to 2^-40 (~9.1e-13).
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            in_mid = _naca4_inside(
                xb0 + mid * dxb, yb0 + mid * dyb, params.m, params.p, params.t
            )
            hi = np.where(in_mid, mid, hi)
            lo = np.where(in_mid, lo, mid)
        q_out[bracketed] = np.clip(0.5 * (lo + hi), q_min, 1.0)

    return coords, dirs, np.ascontiguousarray(q_out, dtype=np.float32)


def _wing3d_inside(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    *,
    mean_chord: float,
    span: float,
    x_pivot: float,
    y_pivot: float,
    z_center: float,
    params: Wing3DParams,
    thickness: float,
    sweep_deg: float,
) -> NDArray[np.bool_]:
    """Exact 3D finite-span NACA4 wing interior predicate matching geometry_3d.wing3d_mask."""
    half_span = 0.5 * span
    abs_dz = np.abs(z - z_center)
    in_span = abs_dz <= half_span
    s = np.clip(abs_dz / half_span, 0.0, 1.0)
    c_root = (2.0 * mean_chord) / (1.0 + params.taper_ratio)
    chord_z = c_root * (1.0 - (1.0 - params.taper_ratio) * s)
    x_qc_z = x_pivot + abs_dz * float(np.tan(np.deg2rad(sweep_deg)))
    alpha_z = np.deg2rad(params.alpha_deg + params.twist_deg * s)
    cos_a = np.cos(alpha_z)
    sin_a = np.sin(alpha_z)
    dx = x - x_qc_z
    dy = y - y_pivot
    x_bar = (0.25 * chord_z + dx * cos_a - dy * sin_a) / chord_z
    y_bar = (dx * sin_a + dy * cos_a) / chord_z
    return in_span & _naca4_inside(x_bar, y_bar, params.m, WING_CAMBER_POS, thickness)


def wing3d_curved_links(
    mask: NDArray[np.uint8],
    mean_chord: float,
    span: float,
    x_pivot: float,
    y_pivot: float,
    params: Wing3DParams | None = None,
    *,
    z_center: float | None = None,
    thickness: float = DEFAULT_WING_THICKNESS,
    sweep_deg: float = 0.0,
    q_min: float = 1e-3,
    default_q: float = 0.5,
    periodic: bool = False,
) -> tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]]:
    """Compute exact 3D Bouzidi sub-grid wall distances q for a finite-span wing via bisection."""
    _validate_q_params(q_min, default_q)
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask (nz, ny, nx), got shape {mask.shape}.")
    if not (np.isfinite(mean_chord) and mean_chord > 0.0 and np.isfinite(span) and span > 0.0):
        raise ValueError(f"mean_chord and span must be finite and > 0, got ({mean_chord}, {span}).")
    zc = 0.5 * (mask.shape[0] - 1) if z_center is None else float(z_center)
    if not (np.isfinite(x_pivot) and np.isfinite(y_pivot) and np.isfinite(zc)):
        raise ValueError("Wing pivot coordinates must be finite.")
    p = Wing3DParams() if params is None else params
    p.validate()

    coords, dirs = _find_fluid_to_solid_links_3d(mask, periodic=periodic)
    if coords.shape[0] == 0:
        return coords, dirs, np.empty(0, dtype=np.float32)

    x0 = coords[:, 2].astype(np.float64)
    y0 = coords[:, 1].astype(np.float64)
    z0 = coords[:, 0].astype(np.float64)
    dx = _CX3[dirs].astype(np.float64)
    dy = _CY3[dirs].astype(np.float64)
    dz = _CZ3[dirs].astype(np.float64)
    kw = dict(
        mean_chord=float(mean_chord), span=float(span), x_pivot=float(x_pivot),
        y_pivot=float(y_pivot), z_center=zc, params=p,
        thickness=float(thickness), sweep_deg=float(sweep_deg),
    )
    in0 = _wing3d_inside(x0, y0, z0, **kw)
    in1 = _wing3d_inside(x0 + dx, y0 + dy, z0 + dz, **kw)
    bracketed = (~in0) & in1

    q_out = np.full(coords.shape[0], float(default_q), dtype=np.float64)
    if np.any(bracketed):
        bx, by, bz = x0[bracketed], y0[bracketed], z0[bracketed]
        bdx, bdy, bdz = dx[bracketed], dy[bracketed], dz[bracketed]
        lo = np.zeros(bx.shape, dtype=np.float64)
        hi = np.ones(bx.shape, dtype=np.float64)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            in_mid = _wing3d_inside(bx + mid * bdx, by + mid * bdy, bz + mid * bdz, **kw)
            hi = np.where(in_mid, mid, hi)
            lo = np.where(in_mid, lo, mid)
        q_out[bracketed] = np.clip(0.5 * (lo + hi), q_min, 1.0)
    return coords, dirs, np.ascontiguousarray(q_out, dtype=np.float32)


def mesh_curved_links(
    mesh: TriangleMesh,
    mask: NDArray[np.uint8],
    *,
    q_min: float = 1e-3,
    default_q: float = 0.5,
    periodic: bool = False,
    cell_size: float = 4.0,
) -> tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]]:
    """Extract exact sub-grid Bouzidi wall distances q from a 3D TriangleMesh via spatial hash."""
    _validate_q_params(q_min, default_q)
    if not np.isfinite(cell_size) or cell_size < 1.0:
        raise ValueError(f"cell_size must be finite and >= 1.0, got {cell_size}.")
    coords, dirs = _find_fluid_to_solid_links_3d(mask, periodic=periodic)
    n_links = int(coords.shape[0])
    if n_links == 0:
        return coords, dirs, np.empty(0, dtype=np.float32)

    orig = np.column_stack(
        [
            coords[:, 2].astype(np.float64),
            coords[:, 1].astype(np.float64),
            coords[:, 0].astype(np.float64),
        ]
    )
    ray_dir = np.column_stack(
        [
            _CX3[dirs].astype(np.float64),
            _CY3[dirs].astype(np.float64),
            _CZ3[dirs].astype(np.float64),
        ]
    )
    p_end = orig + ray_dir
    seg_min = np.minimum(orig, p_end)
    seg_max = np.maximum(orig, p_end)

    grid_origin = np.floor(seg_min.min(axis=0))
    span = np.ceil(seg_max.max(axis=0)) - grid_origin + 1.0
    nbx = max(1, int(np.ceil(float(span[0]) / cell_size)))
    nby = max(1, int(np.ceil(float(span[1]) / cell_size)))
    nbz = max(1, int(np.ceil(float(span[2]) / cell_size)))

    verts = mesh.vertices
    starts, counts, tri_sorted = build_triangle_hash_csr(
        verts, grid_origin, nbx, nby, nbz, cell_size
    )
    q_best = np.full(n_links, 2.0, dtype=np.float64)
    if tri_sorted.size == 0:
        q_best.fill(float(default_q))
        return coords, dirs, np.ascontiguousarray(q_best, dtype=np.float32)

    inv_h = 1.0 / cell_size
    lbx0 = np.clip(np.floor((seg_min[:, 0] - grid_origin[0]) * inv_h).astype(np.intp), 0, nbx - 1)
    lby0 = np.clip(np.floor((seg_min[:, 1] - grid_origin[1]) * inv_h).astype(np.intp), 0, nby - 1)
    lbz0 = np.clip(np.floor((seg_min[:, 2] - grid_origin[2]) * inv_h).astype(np.intp), 0, nbz - 1)
    lbx1 = np.clip(np.floor((seg_max[:, 0] - grid_origin[0]) * inv_h).astype(np.intp), 0, nbx - 1)
    lby1 = np.clip(np.floor((seg_max[:, 1] - grid_origin[1]) * inv_h).astype(np.intp), 0, nby - 1)
    lbz1 = np.clip(np.floor((seg_max[:, 2] - grid_origin[2]) * inv_h).astype(np.intp), 0, nbz - 1)

    lb_link, lb_bin = expand_3d_box_bins(lbx0, lbx1, lby0, lby1, lbz0, lbz1, nbx, nby)
    lb_cnt = counts[lb_bin]
    nonempty = lb_cnt > 0
    if np.any(nonempty):
        lb_link = lb_link[nonempty]
        lb_bin = lb_bin[nonempty]
        lb_cnt = lb_cnt[nonempty]
        lb_start = starts[lb_bin]

        v0 = verts[:, 0]
        e1 = verts[:, 1] - v0
        e2 = verts[:, 2] - v0

        cum_cnt = np.cumsum(lb_cnt)
        chunk_start = 0
        while chunk_start < lb_link.size:
            base = int(cum_cnt[chunk_start - 1]) if chunk_start > 0 else 0
            chunk_end = int(np.searchsorted(cum_cnt, base + _PAIR_CHUNK_SIZE, side="right"))
            chunk_end = max(chunk_end, chunk_start + 1)

            c_link = lb_link[chunk_start:chunk_end]
            c_cnt = lb_cnt[chunk_start:chunk_end]
            c_start = lb_start[chunk_start:chunk_end]
            total = int(c_cnt.sum())
            offs = np.cumsum(c_cnt) - c_cnt
            local = np.arange(total, dtype=np.intp) - np.repeat(offs, c_cnt)
            pair_links = np.repeat(c_link, c_cnt)
            pair_tris = tri_sorted[np.repeat(c_start, c_cnt) + local]
            moller_trumbore_chunk(orig, ray_dir, v0, e1, e2, pair_links, pair_tris, q_min, q_best)
            chunk_start = chunk_end

    q_out = np.where(q_best <= 1.0, q_best, float(default_q))
    return coords, dirs, np.ascontiguousarray(q_out, dtype=np.float32)


__all__ = [
    "box_channel_curved_links",
    "cst_curved_links",
    "cylinder_curved_links",
    "mesh_curved_links",
    "naca4_curved_links",
    "sphere_curved_links",
    "wing3d_curved_links",
]
