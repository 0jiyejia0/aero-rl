"""Zero-dependency 3D STL CAD import, vectorized scanline voxelization, and surface Cp sampling.

Uses only Python stdlib + NumPy. Coordinate convention matches aero-rl 3D solvers:
  +x: streamwise (inlet -> outlet), +y: vertical up (ground at y = 0), +z: spanwise (x cross y).
Voxel arrays use C-contiguous shape (nz, ny, nx) with uint8 body labels in [1, 255] (0 = fluid).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from aero_rl._mesh_core import (
    TriangleMesh,
    _rasterize_surface_voxels,
    load_stl,
    save_stl_binary,
)
from aero_rl.curved_boundary import mesh_curved_links

# Deterministic incommensurable sub-voxel perturbations eliminate edge/vertex ray grazing.
_EPS_Y = 1.372913e-5
_EPS_Z = 2.7182818e-5


@dataclass(frozen=True, slots=True)
class TunnelPlacement:
    """Result of placing a CAD mesh in a 3D wind-tunnel grid, with rigid reuse via .apply()."""

    mesh: TriangleMesh
    scale: float
    rotate_deg: tuple[float, float, float]
    pivot: tuple[float, float, float]
    translate: tuple[float, float, float]
    ref_point: tuple[float, float, float]
    frontal_area: float
    planform_area: float
    blockage_ratio: float

    def apply(self, other: TriangleMesh) -> TriangleMesh:
        """Apply the exact same rigid scale/rotate/translate transform to a sibling part mesh."""
        return other.transform(
            scale=self.scale,
            rotate_deg=self.rotate_deg,
            translate=self.translate,
            origin=self.pivot,
        )


def _voxelize_slice(
    tv: NDArray[np.float64],
    zr: float,
    y_rays: NDArray[np.float64],
    nx: int,
    ny: int,
) -> NDArray[np.bool_] | None:
    above = tv[:, :, 2] > zr
    n_above = above.sum(axis=1)
    valid = (n_above == 1) | (n_above == 2)
    if not np.any(valid):
        return None
    tv, above, n_above = tv[valid], above[valid], n_above[valid]

    # Identify the unique vertex separated by plane z = zr from the other two vertices.
    solo_mask = np.where(n_above[:, None] == 1, above, ~above)
    solo_i = np.argmax(solo_mask, axis=1)
    p1_i = (solo_i + 1) % 3
    p2_i = (solo_i + 2) % 3
    rows = np.arange(tv.shape[0])
    v_s, v_1, v_2 = tv[rows, solo_i], tv[rows, p1_i], tv[rows, p2_i]

    t1 = (zr - v_s[:, 2]) / (v_1[:, 2] - v_s[:, 2])
    t2 = (zr - v_s[:, 2]) / (v_2[:, 2] - v_s[:, 2])
    xa, ya = v_s[:, 0] + t1 * (v_1[:, 0] - v_s[:, 0]), v_s[:, 1] + t1 * (v_1[:, 1] - v_s[:, 1])
    xb, yb = v_s[:, 0] + t2 * (v_2[:, 0] - v_s[:, 0]), v_s[:, 1] + t2 * (v_2[:, 1] - v_s[:, 1])

    swap = ya > yb
    x0, y0 = np.where(swap, xb, xa), np.where(swap, yb, ya)
    x1, y1 = np.where(swap, xa, xb), np.where(swap, ya, yb)
    iy_lo = np.searchsorted(y_rays, y0, side="left")
    iy_hi = np.searchsorted(y_rays, y1, side="left")
    counts = np.maximum(0, iy_hi - iy_lo)
    total = int(counts.sum())
    if total == 0:
        return None

    seg_i = np.repeat(np.arange(x0.size), counts)
    offsets = np.cumsum(counts) - counts
    iy_hit = np.repeat(iy_lo, counts) + (np.arange(total) - np.repeat(offsets, counts))
    t_y = (y_rays[iy_hit] - y0[seg_i]) / (y1[seg_i] - y0[seg_i])
    x_hit = x0[seg_i] + t_y * (x1[seg_i] - x0[seg_i])
    ix_hit = np.ceil(x_hit).astype(np.intp)
    in_range = ix_hit < nx
    if not np.any(in_range):
        return None

    parity = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(parity, (iy_hit[in_range], np.maximum(0, ix_hit[in_range])), 1)
    return (np.cumsum(parity, axis=1) & 1).astype(bool)


def _voxelize_bool(mesh: TriangleMesh, nx: int, ny: int, nz: int) -> NDArray[np.bool_]:
    """Vectorized z-slice scanline +x ray-casting returning (nz, ny, nx) bool occupancy."""
    verts = mesh.vertices
    tri_z_min = verts[:, :, 2].min(axis=1)
    tri_z_max = verts[:, :, 2].max(axis=1)
    cz = 0.5 * (nz - 1)
    z_idx = np.arange(nz, dtype=np.float64)
    # Mirror-symmetric z perturbation preserves exact z-symmetry of symmetric CAD meshes.
    z_rays = np.where(z_idx < cz, z_idx - _EPS_Z, z_idx + _EPS_Z)
    y_rays = np.arange(ny, dtype=np.float64) + _EPS_Y

    inside = np.zeros((nz, ny, nx), dtype=bool)
    z_lo = max(0, int(np.floor(float(mesh.bounds_min[2]))))
    z_hi = min(nz - 1, int(np.ceil(float(mesh.bounds_max[2]))))

    for iz in range(z_lo, z_hi + 1):
        zr = float(z_rays[iz])
        cand = (tri_z_min <= zr) & (tri_z_max > zr)
        if not np.any(cand):
            continue
        sl = _voxelize_slice(verts[cand], zr, y_rays, nx, ny)
        if sl is not None:
            inside[iz] = sl
    return inside


def _voxelize_3axis_interior(mesh: TriangleMesh, nx: int, ny: int, nz: int) -> NDArray[np.bool_]:
    """3-axis (+x/+y/+z) parity majority vote rejects open-seam ray streaks on real CAD STLs."""
    occ_x = _voxelize_bool(mesh, nx, ny, nz)

    vy = np.ascontiguousarray(mesh.vertices[:, :, [1, 2, 0]])
    ny_n = np.ascontiguousarray(mesh.normals[:, [1, 2, 0]])
    my = TriangleMesh(vy, ny_n, vy.min(axis=(0, 1)), vy.max(axis=(0, 1)))
    occ_y = _voxelize_bool(my, ny, nz, nx).transpose(1, 2, 0)

    vz = np.ascontiguousarray(mesh.vertices[:, :, [2, 0, 1]])
    nz_n = np.ascontiguousarray(mesh.normals[:, [2, 0, 1]])
    mz = TriangleMesh(vz, nz_n, vz.min(axis=(0, 1)), vz.max(axis=(0, 1)))
    occ_z = _voxelize_bool(mz, nz, nx, ny).transpose(2, 0, 1)

    votes = occ_x.astype(np.uint8) + occ_y.astype(np.uint8) + occ_z.astype(np.uint8)
    return votes >= 2


def _voxelize_occupancy(
    mesh: TriangleMesh, nx: int, ny: int, nz: int, include_surface: bool
) -> NDArray[np.bool_]:
    if not include_surface:
        return _voxelize_bool(mesh, nx, ny, nz)
    return _voxelize_3axis_interior(mesh, nx, ny, nz) | _rasterize_surface_voxels(mesh, nx, ny, nz)


def _validate_voxel_args(
    nx: int, ny: int, nz: int, body_id: int, margin: int, allow_ground_touch: bool
) -> None:
    if nx < 4 or ny < 4 or nz < 4:
        raise ValueError(f"3D grid must satisfy nx, ny, nz >= 4, got ({nx}, {ny}, {nz}).")
    if not isinstance(body_id, int | np.integer) or not (1 <= int(body_id) <= 255):
        raise ValueError(f"body_id must be an integer in [1, 255], got {body_id!r}.")
    min_dim = min(nx, nz, ny if not allow_ground_touch else 2 * ny)
    too_wide = (not allow_ground_touch) and (2 * margin >= min(nx, ny, nz))
    if margin < 0 or too_wide or margin >= min_dim:
        raise ValueError(f"Invalid boundary margin {margin} for grid ({nx}, {ny}, {nz}).")


def _check_voxel_margins(mask: NDArray[np.uint8], margin: int, allow_ground_touch: bool) -> None:
    if not mask.any():
        raise ValueError("Voxelized 3D obstacle mask is empty; check mesh scale or position.")
    if margin == 0:
        return
    violates = (
        mask[:margin, :, :].any()
        or mask[-margin:, :, :].any()
        or mask[:, -margin:, :].any()
        or mask[:, :, :margin].any()
        or mask[:, :, -margin:].any()
        or ((not allow_ground_touch) and mask[:, :margin, :].any())
    )
    if violates:
        faces = "5 non-ground faces" if allow_ground_touch else "all 6 faces"
        raise ValueError(f"Voxelized obstacle violates outer domain margin ({margin} on {faces}).")


def voxelize_mesh(
    mesh: TriangleMesh,
    nx: int,
    ny: int,
    nz: int,
    *,
    body_id: int = 1,
    margin: int = 1,
    allow_ground_touch: bool = False,
    include_surface: bool = False,
) -> NDArray[np.uint8]:
    """Voxelize a TriangleMesh into a C-contiguous (nz, ny, nx) uint8 mask.

    When ``include_surface=True``, combines 3-axis parity majority interior filling with
    vectorized triangle surface rasterization so thin (<1 voxel) aerodynamic shells (e.g.
    F1 wings, endplates, Halo) and slightly non-watertight CAD meshes are captured cleanly.
    """
    _validate_voxel_args(nx, ny, nz, body_id, margin, allow_ground_touch)
    occ = _voxelize_occupancy(mesh, nx, ny, nz, include_surface)
    mask = np.zeros((nz, ny, nx), dtype=np.uint8)
    mask[occ] = np.uint8(body_id)
    _check_voxel_margins(mask, margin, allow_ground_touch)
    return mask


def voxelize_assembly(
    parts: Sequence[tuple[TriangleMesh, int]],
    nx: int,
    ny: int,
    nz: int,
    *,
    margin: int = 1,
    allow_ground_touch: bool = False,
    include_surface: bool = False,
) -> NDArray[np.uint8]:
    """Voxelize multi-part (mesh, body_id) assembly into a single uint8 mask (painter's order)."""
    if not parts:
        raise ValueError("parts must contain at least one (TriangleMesh, body_id) entry.")
    mask = np.zeros((nz, ny, nx), dtype=np.uint8)
    for mesh, body_id in parts:
        _validate_voxel_args(nx, ny, nz, body_id, margin, allow_ground_touch)
        occ = _voxelize_occupancy(mesh, nx, ny, nz, include_surface)
        mask[occ] = np.uint8(body_id)
    _check_voxel_margins(mask, margin, allow_ground_touch)
    return mask


def place_mesh_in_tunnel(
    mesh: TriangleMesh,
    nx: int,
    ny: int,
    nz: int,
    *,
    target_length: float | None = None,
    target_blockage: float | None = None,
    rotate_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    x_front: float | None = None,
    ground_clearance: float | None = None,
    y_center: float | None = None,
    z_center: float | None = None,
) -> TunnelPlacement:
    """Scale, orient, and place a CAD mesh inside a 3D wind-tunnel lattice."""
    if nx < 4 or ny < 4 or nz < 4:
        raise ValueError(f"3D grid must satisfy nx, ny, nz >= 4, got ({nx}, {ny}, {nz}).")
    if target_length is not None and target_blockage is not None:
        raise ValueError("Specify at most one of target_length or target_blockage.")

    pivot_arr = 0.5 * (mesh.bounds_min + mesh.bounds_max)
    pivot = (float(pivot_arr[0]), float(pivot_arr[1]), float(pivot_arr[2]))
    rotated = mesh.transform(rotate_deg=rotate_deg, origin=pivot)

    if target_length is not None:
        if not np.isfinite(target_length) or target_length <= 0.0:
            raise ValueError(f"target_length must be finite and > 0, got {target_length}.")
        raw_len = float(rotated.bounds_max[0] - rotated.bounds_min[0])
        if raw_len <= 1e-12:
            raise ValueError("Mesh has zero x-extent; cannot scale by target_length.")
        scale = float(target_length) / raw_len
    elif target_blockage is not None:
        if not np.isfinite(target_blockage) or not (0.0 < target_blockage < 0.8):
            raise ValueError(f"target_blockage must be in (0, 0.8), got {target_blockage}.")
        raw_front = rotated.projected_area("x")
        if raw_front <= 1e-12:
            raise ValueError("Mesh has zero frontal area; cannot scale by target_blockage.")
        scale = float(np.sqrt(target_blockage * ny * nz / raw_front))
    else:
        scale = 1.0

    scaled = mesh.transform(scale=scale, rotate_deg=rotate_deg, origin=pivot)
    tx = (0.22 * nx if x_front is None else float(x_front)) - float(scaled.bounds_min[0])
    if ground_clearance is not None:
        ty = float(ground_clearance) - float(scaled.bounds_min[1])
    else:
        yc = 0.5 * (ny - 1) if y_center is None else float(y_center)
        ty = yc - 0.5 * float(scaled.bounds_min[1] + scaled.bounds_max[1])
    zc = 0.5 * (nz - 1) if z_center is None else float(z_center)
    tz = zc - 0.5 * float(scaled.bounds_min[2] + scaled.bounds_max[2])

    placed = mesh.transform(
        scale=scale, rotate_deg=rotate_deg, translate=(tx, ty, tz), origin=pivot
    )
    ref = 0.5 * (placed.bounds_min + placed.bounds_max)
    frontal = placed.projected_area("x")
    planform = placed.projected_area("y")
    return TunnelPlacement(
        mesh=placed,
        scale=scale,
        rotate_deg=(float(rotate_deg[0]), float(rotate_deg[1]), float(rotate_deg[2])),
        pivot=pivot,
        translate=(tx, ty, tz),
        ref_point=(float(ref[0]), float(ref[1]), float(ref[2])),
        frontal_area=frontal,
        planform_area=planform,
        blockage_ratio=frontal / float(ny * nz),
    )


def _trilinear_fluid_rho(
    pts: NDArray[np.float64], rho: NDArray[np.float32], fluid: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    nz, ny, nx = rho.shape
    px = np.clip(pts[:, 0], 0.0, float(nx - 1))
    py = np.clip(pts[:, 1], 0.0, float(ny - 1))
    pz = np.clip(pts[:, 2], 0.0, float(nz - 1))

    x0 = np.minimum(np.floor(px).astype(np.intp), nx - 2)
    y0 = np.minimum(np.floor(py).astype(np.intp), ny - 2)
    z0 = np.minimum(np.floor(pz).astype(np.intp), nz - 2)
    fx, fy, fz = px - x0, py - y0, pz - z0

    num = np.zeros(pts.shape[0], dtype=np.float64)
    den = np.zeros(pts.shape[0], dtype=np.float64)
    for dz, wz in ((0, 1.0 - fz), (1, fz)):
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                w = wz * wy * wx * fluid[z0 + dz, y0 + dy, x0 + dx]
                num += w * rho[z0 + dz, y0 + dy, x0 + dx]
                den += w
    return num, den


def sample_surface_cp(
    mesh: TriangleMesh,
    rho: NDArray[np.float32],
    mask: NDArray[np.uint8],
    *,
    rho0: float = 1.0,
    u_inlet: float = 0.08,
    offset_cells: float = 1.35,
) -> NDArray[np.float32]:
    """Sample fluid-weighted pressure coefficient Cp on every triangle face of a smooth STL mesh."""
    if rho.ndim != 3 or mask.shape != rho.shape:
        raise ValueError(
            f"Expected matching 3D (nz, ny, nx) rho & mask, got {rho.shape}, {mask.shape}."
        )
    if rho0 <= 0.0 or u_inlet <= 0.0 or offset_cells <= 0.0:
        raise ValueError("rho0, u_inlet, and offset_cells must be strictly positive.")

    fluid = mask == 0
    centroids = mesh.centroids
    normals = mesh.normals
    rho_surf = np.full(mesh.n_triangles, float(rho0), dtype=np.float64)
    unresolved = np.ones(mesh.n_triangles, dtype=bool)

    for step in range(5):
        if not np.any(unresolved):
            break
        idx = np.nonzero(unresolved)[0]
        dist = offset_cells + 0.75 * step
        pts = centroids[idx] + dist * normals[idx]
        num, den = _trilinear_fluid_rho(pts, rho, fluid)
        ok = den > 1e-6
        if np.any(ok):
            rho_surf[idx[ok]] = num[ok] / den[ok]
            unresolved[idx[ok]] = False

    q_inf = 0.5 * float(rho0) * float(u_inlet) * float(u_inlet)
    cp = ((rho_surf - float(rho0)) / 3.0) / q_inf
    return np.ascontiguousarray(cp, dtype=np.float32)


__all__ = [
    "TriangleMesh",
    "TunnelPlacement",
    "load_stl",
    "mesh_curved_links",
    "place_mesh_in_tunnel",
    "sample_surface_cp",
    "save_stl_binary",
    "voxelize_assembly",
    "voxelize_mesh",
]
