"""Zero-dependency sub-grid wall distance q extraction for 2D/3D Bouzidi (2001) curved boundaries.

Uses only Python stdlib + NumPy. Direction indices match aero-rl's C++ D2Q9 / D3Q19 tables:
  - 2D D2Q9:  fluid_cells (K, 2) as (y, x), dirs (K,) uint8 in [1..8],  q (K,) float32 in (0, 1]
  - 3D D3Q19: fluid_cells (K, 3) as (z, y, x), dirs (K,) uint8 in [1..18], q (K,) float32 in (0, 1]
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from aero_rl._mesh_core import TriangleMesh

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

_PAIR_CHUNK_SIZE = 500_000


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


def _expand_3d_box_bins(
    bx0: NDArray[np.intp],
    bx1: NDArray[np.intp],
    by0: NDArray[np.intp],
    by1: NDArray[np.intp],
    bz0: NDArray[np.intp],
    bz1: NDArray[np.intp],
    nbx: int,
    nby: int,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Expand per-item 3D coarse-bin AABBs into flat (item_idx, bin_id) index arrays."""
    sx = bx1 - bx0 + 1
    sy = by1 - by0 + 1
    sz = bz1 - bz0 + 1
    cnt = sx * sy * sz
    total = int(cnt.sum())
    if total == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

    item_idx = np.repeat(np.arange(cnt.size, dtype=np.intp), cnt)
    offs = np.cumsum(cnt) - cnt
    local = np.arange(total, dtype=np.intp) - np.repeat(offs, cnt)
    sx_r = np.repeat(sx, cnt)
    sy_r = np.repeat(sy, cnt)
    ix = np.repeat(bx0, cnt) + (local % sx_r)
    rem = local // sx_r
    iy = np.repeat(by0, cnt) + (rem % sy_r)
    iz = np.repeat(bz0, cnt) + (rem // sy_r)
    bin_id = (iz * nby + iy) * nbx + ix
    return item_idx, bin_id


def _build_triangle_hash_csr(
    verts: NDArray[np.float64],
    origin: NDArray[np.float64],
    nbx: int,
    nby: int,
    nbz: int,
    cell_size: float,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]:
    """Build CSR coarse-grid spatial hash mapping each bin_id -> overlapping triangle indices."""
    n_bins = nbx * nby * nbz
    inv_h = 1.0 / cell_size
    pad = 1e-5
    t_min = verts.min(axis=1)
    t_max = verts.max(axis=1)

    bx0 = np.floor((t_min[:, 0] - origin[0] - pad) * inv_h).astype(np.intp)
    by0 = np.floor((t_min[:, 1] - origin[1] - pad) * inv_h).astype(np.intp)
    bz0 = np.floor((t_min[:, 2] - origin[2] - pad) * inv_h).astype(np.intp)
    bx1 = np.floor((t_max[:, 0] - origin[0] + pad) * inv_h).astype(np.intp)
    by1 = np.floor((t_max[:, 1] - origin[1] + pad) * inv_h).astype(np.intp)
    bz1 = np.floor((t_max[:, 2] - origin[2] + pad) * inv_h).astype(np.intp)

    overlap = (
        (bx1 >= 0) & (bx0 < nbx) & (by1 >= 0) & (by0 < nby) & (bz1 >= 0) & (bz0 < nbz)
    )
    active = np.nonzero(overlap)[0]
    if active.size == 0:
        empty = np.zeros(n_bins, dtype=np.intp)
        return empty, empty, np.empty(0, dtype=np.intp)

    bx0 = np.clip(bx0[active], 0, nbx - 1)
    by0 = np.clip(by0[active], 0, nby - 1)
    bz0 = np.clip(bz0[active], 0, nbz - 1)
    bx1 = np.clip(bx1[active], 0, nbx - 1)
    by1 = np.clip(by1[active], 0, nby - 1)
    bz1 = np.clip(bz1[active], 0, nbz - 1)

    local_tri, bin_id = _expand_3d_box_bins(bx0, bx1, by0, by1, bz0, bz1, nbx, nby)
    tri_idx = active[local_tri]
    order = np.argsort(bin_id, kind="mergesort")
    bin_sorted = bin_id[order]
    tri_sorted = tri_idx[order]

    counts = np.bincount(bin_sorted, minlength=n_bins).astype(np.intp)
    starts = np.cumsum(counts) - counts
    return starts, counts, tri_sorted


def _moller_trumbore_chunk(
    orig: NDArray[np.float64],
    ray_dir: NDArray[np.float64],
    v0: NDArray[np.float64],
    e1: NDArray[np.float64],
    e2: NDArray[np.float64],
    link_ids: NDArray[np.intp],
    tri_ids: NDArray[np.intp],
    q_min: float,
    q_best: NDArray[np.float64],
) -> None:
    """Evaluate vectorized double-sided Moller-Trumbore intersections for one pair chunk."""
    o = orig[link_ids]
    d = ray_dir[link_ids]
    tv0 = v0[tri_ids]
    te1 = e1[tri_ids]
    te2 = e2[tri_ids]

    pvec = np.cross(d, te2)
    det = np.einsum("ij,ij->i", te1, pvec)
    valid = np.abs(det) > 1e-12
    if not np.any(valid):
        return

    o, d = o[valid], d[valid]
    tv0, te1, te2 = tv0[valid], te1[valid], te2[valid]
    pvec = pvec[valid]
    inv_det = 1.0 / det[valid]
    l_sub = link_ids[valid]

    tvec = o - tv0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    tol = 1e-6
    keep_u = (u >= -tol) & (u <= 1.0 + tol)
    if not np.any(keep_u):
        return

    tvec, te1, te2 = tvec[keep_u], te1[keep_u], te2[keep_u]
    d, inv_det, u, l_sub = d[keep_u], inv_det[keep_u], u[keep_u], l_sub[keep_u]
    qvec = np.cross(tvec, te1)
    v = np.einsum("ij,ij->i", d, qvec) * inv_det
    t = np.einsum("ij,ij->i", te2, qvec) * inv_det
    hit = (v >= -tol) & (u + v <= 1.0 + tol) & (t >= -tol) & (t <= 1.0 + tol)
    if np.any(hit):
        np.minimum.at(q_best, l_sub[hit], np.clip(t[hit], q_min, 1.0))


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
    starts, counts, tri_sorted = _build_triangle_hash_csr(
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

    lb_link, lb_bin = _expand_3d_box_bins(lbx0, lbx1, lby0, lby1, lbz0, lbz1, nbx, nby)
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
            _moller_trumbore_chunk(orig, ray_dir, v0, e1, e2, pair_links, pair_tris, q_min, q_best)
            chunk_start = chunk_end

    q_out = np.where(q_best <= 1.0, q_best, float(default_q))
    return coords, dirs, np.ascontiguousarray(q_out, dtype=np.float32)


__all__ = [
    "box_channel_curved_links",
    "cylinder_curved_links",
    "mesh_curved_links",
    "sphere_curved_links",
]
