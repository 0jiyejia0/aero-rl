"""Internal 3D spatial-hash CSR and vectorized Moller-Trumbore helpers for mesh_curved_links."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_PAIR_CHUNK_SIZE = 500_000


def expand_3d_box_bins(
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


def build_triangle_hash_csr(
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

    local_tri, bin_id = expand_3d_box_bins(bx0, bx1, by0, by1, bz0, bz1, nbx, nby)
    tri_idx = active[local_tri]
    order = np.argsort(bin_id, kind="mergesort")
    bin_sorted = bin_id[order]
    tri_sorted = tri_idx[order]

    counts = np.bincount(bin_sorted, minlength=n_bins).astype(np.intp)
    starts = np.cumsum(counts) - counts
    return starts, counts, tri_sorted


def moller_trumbore_chunk(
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
