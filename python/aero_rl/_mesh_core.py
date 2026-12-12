"""Internal STL I/O, TriangleMesh geometry, transforms, and 2D silhouette projection."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_BINARY_STL_DTYPE = np.dtype(
    [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")]
)
_DEGENERATE_CROSS_EPS = 1e-15


def _rotation_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> NDArray[np.float64]:
    """Build 3x3 rotation matrix R = R_yaw(y) @ R_pitch(z) @ R_roll(x).

    Conventions:
      - roll_deg: right-hand rotation about +x.
      - pitch_deg: aerospace nose-up (+pitch lifts -x nose toward +y, matching wing3d_mask).
      - yaw_deg: right-hand rotation about +y.
    """
    rr, rp, ry = np.deg2rad([roll_deg, pitch_deg, yaw_deg])
    cr, sr = float(np.cos(rr)), float(np.sin(rr))
    cp, sp = float(np.cos(rp)), float(np.sin(rp))
    cy, sy = float(np.cos(ry)), float(np.sin(ry))

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    rz = np.array([[cp, sp, 0.0], [-sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    return ry_m @ rz @ rx


def _clean_triangles(
    vertices: NDArray[np.float64], raw_normals: NDArray[np.float64] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 3 or verts.shape[1:] != (3, 3) or verts.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, 3, 3) triangle vertices, got {verts.shape}.")
    if not np.all(np.isfinite(verts)):
        raise ValueError("Mesh contains non-finite (NaN/Inf) vertex coordinates.")

    cross = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    cross_norm = np.linalg.norm(cross, axis=1)
    valid = cross_norm > _DEGENERATE_CROSS_EPS
    if not np.any(valid):
        raise ValueError("Mesh contains only degenerate zero-area triangles.")

    verts_v = np.ascontiguousarray(verts[valid], dtype=np.float64)
    geom_n = cross[valid] / cross_norm[valid, None]
    if raw_normals is None:
        return verts_v, np.ascontiguousarray(geom_n, dtype=np.float64)

    rn = np.asarray(raw_normals, dtype=np.float64)
    if rn.shape != (verts.shape[0], 3):
        raise ValueError(f"Expected normals shape ({verts.shape[0]}, 3), got {rn.shape}.")
    rn_v = rn[valid]
    rn_norm = np.linalg.norm(rn_v, axis=1)
    good = np.all(np.isfinite(rn_v), axis=1) & (rn_norm > 1e-12)
    normals = geom_n.copy()
    normals[good] = rn_v[good] / rn_norm[good, None]
    return verts_v, np.ascontiguousarray(normals, dtype=np.float64)


def _rasterize_2d_union_area(tris_2d: NDArray[np.float64], resolution: int) -> float:
    """Compute exact 2D silhouette union area of projected triangles via zero-loop scanlines."""
    if resolution < 16:
        raise ValueError(f"Projected area resolution must be >= 16, got {resolution}.")
    u_min, v_min = float(tris_2d[:, :, 0].min()), float(tris_2d[:, :, 1].min())
    u_max, v_max = float(tris_2d[:, :, 0].max()), float(tris_2d[:, :, 1].max())
    span_u, span_v = u_max - u_min, v_max - v_min
    if span_u <= 1e-15 or span_v <= 1e-15:
        return 0.0

    # Drop triangles that are edge-on along the projection axis.
    e1 = tris_2d[:, 1] - tris_2d[:, 0]
    e2 = tris_2d[:, 2] - tris_2d[:, 0]
    non_deg = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-14 * span_u * span_v
    if not np.any(non_deg):
        return 0.0
    t = tris_2d[non_deg]

    # Sort each triangle's 3 vertices by v ascending: v0 <= v1 <= v2 with v0 < v2.
    order = np.argsort(t[:, :, 1], axis=1)
    idx = np.arange(t.shape[0])[:, None]
    ts = t[idx, order]
    u0, v0 = ts[:, 0, 0], ts[:, 0, 1]
    u1, v1 = ts[:, 1, 0], ts[:, 1, 1]
    u2, v2 = ts[:, 2, 0], ts[:, 2, 1]

    step_u, step_v = span_u / resolution, span_v / resolution
    u_grid = u_min + (np.arange(resolution, dtype=np.float64) + 0.5) * step_u
    v_grid = v_min + (np.arange(resolution, dtype=np.float64) + 0.5) * step_v

    iv_lo = np.searchsorted(v_grid, v0, side="left")
    iv_hi = np.searchsorted(v_grid, v2, side="right")
    counts = np.maximum(0, iv_hi - iv_lo)
    total = int(counts.sum())
    if total == 0:
        return 0.0

    tri_i = np.repeat(np.arange(ts.shape[0]), counts)
    offsets = np.cumsum(counts) - counts
    iv = np.repeat(iv_lo, counts) + (np.arange(total) - np.repeat(offsets, counts))
    vg = v_grid[iv]

    v0_i, v1_i, v2_i = v0[tri_i], v1[tri_i], v2[tri_i]
    u0_i, u1_i, u2_i = u0[tri_i], u1[tri_i], u2[tri_i]
    u_long = u0_i + (vg - v0_i) / (v2_i - v0_i) * (u2_i - u0_i)
    use_lower = (vg < v1_i) | (v1_i == v2_i)
    denom = np.where(use_lower, v1_i - v0_i, v2_i - v1_i)
    u_short = np.where(
        use_lower,
        u0_i + (vg - v0_i) / denom * (u1_i - u0_i),
        u1_i + (vg - v1_i) / denom * (u2_i - u1_i),
    )

    u_left = np.minimum(u_long, u_short)
    u_right = np.maximum(u_long, u_short)
    iu_lo = np.searchsorted(u_grid, u_left, side="left")
    iu_hi = np.searchsorted(u_grid, u_right, side="right")
    keep = iu_lo < iu_hi
    if not np.any(keep):
        return 0.0

    diff = np.zeros((resolution, resolution + 1), dtype=np.int32)
    np.add.at(diff, (iv[keep], iu_lo[keep]), 1)
    np.add.at(diff, (iv[keep], iu_hi[keep]), -1)
    covered = np.cumsum(diff[:, :-1], axis=1) > 0
    return float(covered.sum()) * step_u * step_v


@dataclass(frozen=True, slots=True)
class TriangleMesh:
    """Immutable triangle soup mesh in float64 with pre-validated normals and bounding box."""

    vertices: NDArray[np.float64]  # (N, 3, 3)
    normals: NDArray[np.float64]  # (N, 3) unit outward normals
    bounds_min: NDArray[np.float64]  # (3,)
    bounds_max: NDArray[np.float64]  # (3,)

    @classmethod
    def from_triangles(
        cls, vertices: NDArray[np.float64], normals: NDArray[np.float64] | None = None
    ) -> TriangleMesh:
        verts, norms = _clean_triangles(vertices, normals)
        bmin = verts.reshape(-1, 3).min(axis=0)
        bmax = verts.reshape(-1, 3).max(axis=0)
        for arr in (verts, norms, bmin, bmax):
            arr.setflags(write=False)
        return cls(vertices=verts, normals=norms, bounds_min=bmin, bounds_max=bmax)

    @classmethod
    def merge(cls, meshes: Sequence[TriangleMesh]) -> TriangleMesh:
        if not meshes:
            raise ValueError("Cannot merge an empty sequence of meshes.")
        verts = np.concatenate([m.vertices for m in meshes], axis=0)
        norms = np.concatenate([m.normals for m in meshes], axis=0)
        return cls.from_triangles(verts, norms)

    @property
    def n_triangles(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def centroids(self) -> NDArray[np.float64]:
        return np.mean(self.vertices, axis=1)

    @property
    def areas(self) -> NDArray[np.float64]:
        cross = np.cross(
            self.vertices[:, 1] - self.vertices[:, 0],
            self.vertices[:, 2] - self.vertices[:, 0],
        )
        return 0.5 * np.linalg.norm(cross, axis=1)

    @property
    def volume(self) -> float:
        """Signed enclosed volume via divergence theorem (positive for outward-wound closed STL)."""
        v0, v1, v2 = self.vertices[:, 0], self.vertices[:, 1], self.vertices[:, 2]
        return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)

    def transform(
        self,
        *,
        scale: float | tuple[float, float, float] = 1.0,
        rotate_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> TriangleMesh:
        """Return a new mesh scaled, rotated (roll, pitch, yaw) about origin, then translated."""
        s = (
            np.array([scale, scale, scale], dtype=np.float64)
            if isinstance(scale, int | float)
            else np.asarray(scale, dtype=np.float64)
        )
        if s.shape != (3,) or not np.all(np.isfinite(s)) or np.any(s <= 0.0):
            raise ValueError(f"Scale must be strictly positive and finite, got {scale}.")
        rot = _rotation_matrix(*rotate_deg)
        orig = np.asarray(origin, dtype=np.float64)
        tr = np.asarray(translate, dtype=np.float64)
        if not (np.all(np.isfinite(orig)) and np.all(np.isfinite(tr))):
            raise ValueError("Transform origin and translate must be finite.")

        shifted = (self.vertices - orig[None, None, :]) * s[None, None, :]
        new_verts = np.einsum("ij,nkj->nki", rot, shifted) + orig[None, None, :] + tr[None, None, :]
        # Normals transform by inverse-transpose of linear map: R @ diag(1/s) @ n.
        new_norms = np.einsum("ij,nj->ni", rot, self.normals / s[None, :])
        return TriangleMesh.from_triangles(new_verts, new_norms)

    def projected_area(self, axis: str | int = "x", *, resolution: int = 512) -> float:
        """Non-overlapping silhouette area projected along 'x' (frontal), 'y' (plan), or 'z'."""
        axis_map = {"x": 0, "y": 1, "z": 2, 0: 0, 1: 1, 2: 2}
        if axis not in axis_map:
            raise ValueError(f"axis must be one of 'x'/'y'/'z' or 0/1/2, got {axis!r}.")
        ax = axis_map[axis]
        keep_axes = [i for i in range(3) if i != ax]
        return _rasterize_2d_union_area(self.vertices[:, :, keep_axes], resolution)


def _parse_ascii_stl(raw: bytes) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")

    verts: list[list[float]] = []
    norms: list[list[float]] = []
    cur_norm = [0.0, 0.0, 0.0]
    tri: list[list[float]] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        head = parts[0].lower()
        if head == "facet" and len(parts) >= 5 and parts[1].lower() == "normal":
            cur_norm = [float(parts[2]), float(parts[3]), float(parts[4])]
            tri = []
        elif head == "vertex" and len(parts) >= 4:
            tri.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif head == "endfacet":
            if len(tri) != 3:
                raise ValueError(f"Malformed ASCII STL facet with {len(tri)} vertices.")
            verts.extend(tri)
            norms.append(cur_norm)
            tri = []
    if not norms:
        raise ValueError("Failed to parse any valid facets from ASCII STL.")
    return (
        np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3),
        np.asarray(norms, dtype=np.float64),
    )


def load_stl(path: str | Path) -> TriangleMesh:
    """Load Binary or ASCII STL file without relying on a naive 'solid' header prefix check."""
    data = Path(path).read_bytes()
    if len(data) < 15:
        raise ValueError(f"STL file {path} is too small ({len(data)} bytes).")

    # Binary STL exact byte-size test takes strict precedence over ASCII 'solid' header text.
    if len(data) >= 84:
        n_tris = int(struct.unpack_from("<I", data, 80)[0])
        if 84 + 50 * n_tris == len(data):
            if n_tris == 0:
                raise ValueError(f"Binary STL {path} contains 0 triangles.")
            records = np.frombuffer(data, dtype=_BINARY_STL_DTYPE, count=n_tris, offset=84)
            return TriangleMesh.from_triangles(
                records["vertices"].astype(np.float64),
                records["normal"].astype(np.float64),
            )

    verts, norms = _parse_ascii_stl(data)
    return TriangleMesh.from_triangles(verts, norms)


def save_stl_binary(
    mesh: TriangleMesh, path: str | Path, *, header: str = "aero-rl binary STL"
) -> Path:
    """Write a TriangleMesh to standard little-endian Binary STL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr_bytes = header.encode("ascii", errors="replace")[:80].ljust(80, b"\x00")
    records = np.zeros(mesh.n_triangles, dtype=_BINARY_STL_DTYPE)
    records["normal"] = mesh.normals.astype("<f4")
    records["vertices"] = mesh.vertices.astype("<f4")
    with out_path.open("wb") as fh:
        fh.write(hdr_bytes)
        fh.write(struct.pack("<I", mesh.n_triangles))
        fh.write(records.tobytes())
    return out_path


def _rasterize_axis_triangles(
    occ: NDArray[np.bool_],
    sub: NDArray[np.float64],
    d: int,
    dims: tuple[int, int, int],
) -> None:
    """Rasterize triangles with dominant normal along axis d onto their 2D integer plane."""
    u_ax, v_ax = (d + 1) % 3, (d + 2) % 3
    nu, nv, nd = dims[u_ax], dims[v_ax], dims[d]
    p0, p1, p2 = sub[:, 0], sub[:, 1], sub[:, 2]
    u0, v0, w0 = p0[:, u_ax], p0[:, v_ax], p0[:, d]
    du1, dv1, dw1 = p1[:, u_ax] - u0, p1[:, v_ax] - v0, p1[:, d] - w0
    du2, dv2, dw2 = p2[:, u_ax] - u0, p2[:, v_ax] - v0, p2[:, d] - w0
    denom = du1 * dv2 - du2 * dv1
    valid = np.abs(denom) > 1e-12
    if not np.any(valid):
        return
    u0, v0, w0 = u0[valid], v0[valid], w0[valid]
    du1, dv1, dw1 = du1[valid], dv1[valid], dw1[valid]
    du2, dv2, dw2 = du2[valid], dv2[valid], dw2[valid]
    denom = denom[valid]

    u_lo = np.maximum(0, np.ceil(np.minimum(np.minimum(u0, u0 + du1), u0 + du2) - 0.5).astype(int))
    u_hi = np.minimum(
        nu - 1, np.floor(np.maximum(np.maximum(u0, u0 + du1), u0 + du2) + 0.5).astype(int)
    )
    v_lo = np.maximum(0, np.ceil(np.minimum(np.minimum(v0, v0 + dv1), v0 + dv2) - 0.5).astype(int))
    v_hi = np.minimum(
        nv - 1, np.floor(np.maximum(np.maximum(v0, v0 + dv1), v0 + dv2) + 0.5).astype(int)
    )
    cu, cv = np.maximum(0, u_hi - u_lo + 1), np.maximum(0, v_hi - v_lo + 1)
    cnt = cu * cv
    idx_k = np.nonzero(cnt > 0)[0]
    if idx_k.size == 0:
        return

    # Process in bounded chunks so huge planar triangles never spike peak memory.
    chunk_start = 0
    cum_cnt = np.cumsum(cnt[idx_k])
    while chunk_start < idx_k.size:
        base = int(cum_cnt[chunk_start - 1]) if chunk_start > 0 else 0
        chunk_end = int(np.searchsorted(cum_cnt, base + 500_000, side="right"))
        chunk_end = max(chunk_end, chunk_start + 1)
        ci = idx_k[chunk_start:chunk_end]
        cc = cnt[ci]
        total = int(cc.sum())
        tri_rep = np.repeat(ci, cc)
        offs = np.cumsum(cc) - cc
        local = np.arange(total) - np.repeat(offs, cc)
        cv_rep = np.repeat(cv[ci], cc)
        iu = np.repeat(u_lo[ci], cc) + (local // cv_rep)
        iv = np.repeat(v_lo[ci], cc) + (local % cv_rep)
        ru, rv = iu - u0[tri_rep], iv - v0[tri_rep]
        inv_d = 1.0 / denom[tri_rep]
        a = (ru * dv2[tri_rep] - rv * du2[tri_rep]) * inv_d
        b = (du1[tri_rep] * rv - dv1[tri_rep] * ru) * inv_d
        hit = (a >= -1e-4) & (b >= -1e-4) & (a + b <= 1.0 + 1e-4)
        if np.any(hit):
            ti = tri_rep[hit]
            iw = np.rint(w0[ti] + a[hit] * dw1[ti] + b[hit] * dw2[ti]).astype(np.intp)
            in_d = (iw >= 0) & (iw < nd)
            coords: list[NDArray[np.intp]] = [iw, iw, iw]
            coords[u_ax] = iu[hit][in_d]
            coords[v_ax] = iv[hit][in_d]
            coords[d] = iw[in_d]
            occ[coords[2], coords[1], coords[0]] = True
        chunk_start = chunk_end


def _rasterize_surface_voxels(mesh: TriangleMesh, nx: int, ny: int, nz: int) -> NDArray[np.bool_]:
    """Vectorized triangle surface voxelization preserving thin (<1 voxel) aerodynamic shells."""
    occ = np.zeros((nz, ny, nx), dtype=bool)
    verts = mesh.vertices
    dims = (nx, ny, nz)

    # Pass 1: stamp vertices, edge midpoints, and centroids (instant coverage for sub-voxel tris).
    pts = np.concatenate(
        [
            verts[:, 0],
            verts[:, 1],
            verts[:, 2],
            0.5 * (verts[:, 0] + verts[:, 1]),
            0.5 * (verts[:, 1] + verts[:, 2]),
            0.5 * (verts[:, 2] + verts[:, 0]),
            verts.mean(axis=1),
        ],
        axis=0,
    )
    ix = np.rint(pts[:, 0]).astype(np.intp)
    iy = np.rint(pts[:, 1]).astype(np.intp)
    iz = np.rint(pts[:, 2]).astype(np.intp)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
    occ[iz[ok], iy[ok], ix[ok]] = True

    # Pass 2: sample long edges at <= 0.5-voxel steps so thin ribbons/needles never drop cells.
    e_a = np.concatenate([verts[:, 0], verts[:, 1], verts[:, 2]], axis=0)
    e_b = np.concatenate([verts[:, 1], verts[:, 2], verts[:, 0]], axis=0)
    e_len = np.linalg.norm(e_b - e_a, axis=1)
    long_e = np.nonzero(e_len > 1.0)[0]
    if long_e.size > 0:
        n_seg = np.ceil(e_len[long_e] / 0.5).astype(np.intp)
        ea, eb = e_a[long_e], e_b[long_e]
        total_e = int(n_seg.sum())
        e_rep = np.repeat(np.arange(long_e.size), n_seg)
        offs = np.cumsum(n_seg) - n_seg
        t = ((np.arange(total_e) - np.repeat(offs, n_seg)) + 0.5) / np.repeat(n_seg, n_seg)
        ep = ea[e_rep] + t[:, None] * (eb[e_rep] - ea[e_rep])
        ex, ey, ez = (
            np.rint(ep[:, 0]).astype(np.intp),
            np.rint(ep[:, 1]).astype(np.intp),
            np.rint(ep[:, 2]).astype(np.intp),
        )
        ok_e = (ex >= 0) & (ex < nx) & (ey >= 0) & (ey < ny) & (ez >= 0) & (ez < nz)
        occ[ez[ok_e], ey[ok_e], ex[ok_e]] = True

    # Pass 3: dominant-axis 2D plane rasterization for triangles spanning > 0.75 voxels.
    big = (verts.max(axis=1) - verts.min(axis=1)).max(axis=1) > 0.75
    if np.any(big):
        tv = verts[big]
        dom = np.argmax(np.abs(mesh.normals[big]), axis=1)
        for d in range(3):
            sel = dom == d
            if np.any(sel):
                _rasterize_axis_triangles(occ, tv[sel], d, dims)
    return occ
