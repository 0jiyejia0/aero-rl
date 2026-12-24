"""Zero-dependency 3D Free-Form Deformation (Bernstein & Local B-Spline) and fastback CAD preset.

Uses only Python stdlib + NumPy. Implements tensor-product Bernstein and Clamped Uniform B-Spline
FFD in displacement form (exact identity at zero displacement, exact zero motion outside the FFD
box, strict knot-interval local support for B-Spline), precomputed basis binding for sub-ms STL
mesh updates, C0/C1 control-plane anchoring, strict z-mirror symmetry, and fold/volume guards.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rl._fastback_mesh import make_fastback_body_meshes
from aero_rl._ffd_basis import (
    _AXIS_LABELS,
    FFDBasis,
    _bernstein_basis_1d,  # noqa: F401 (re-exported for backward compatibility)
    as_vec3,
    bspline_knots_clamped,
    eval_ffd_basis_1d,
    normalize_active_axes,
    normalize_fixed_indices,
    resolve_basis_and_degrees,
)
from aero_rl._mesh_core import TriangleMesh

_BOX_TOL = 1e-12
_DIRECT_BASIS_MAX_CP = 256


@dataclass(frozen=True, slots=True)
class _BoundFFD:
    """Precomputed Bernstein evaluation cache bound to a fixed base TriangleMesh."""

    base_mesh: TriangleMesh
    ref_normals: NDArray[np.float64]
    inside_idx: NDArray[np.intp]
    basis_matrix: NDArray[np.float64] | None
    bx: NDArray[np.float64] | None
    by: NDArray[np.float64] | None
    bz: NDArray[np.float64] | None
    require_positive_volume: bool
    min_normal_dot: float

    def deform(
        self, displacements: NDArray[np.float64], *, check_valid: bool = True
    ) -> tuple[TriangleMesh, NDArray[np.float64]]:
        """Apply (nx_cp, ny_cp, nz_cp, 3) displacements and return (mesh, per_face_disp_mag)."""
        n_tris = self.base_mesh.n_triangles
        base_verts = self.base_mesh.vertices
        if self.inside_idx.size == 0 or not np.any(displacements):
            return self.base_mesh, np.zeros(n_tris, dtype=np.float64)

        if self.basis_matrix is not None:
            delta_in = self.basis_matrix @ displacements.reshape(-1, 3)
        else:
            assert self.bx is not None and self.by is not None and self.bz is not None
            # Factored 3-step contraction keeps peak memory O(M * ny * nz) for huge lattices.
            t1 = np.einsum("mi,ijkl->mjkl", self.bx, displacements)
            t2 = np.einsum("mj,mjkl->mkl", self.by, t1)
            delta_in = np.einsum("mk,mkl->ml", self.bz, t2)

        new_flat = base_verts.reshape(-1, 3).copy()
        new_flat[self.inside_idx] += delta_in
        new_verts = new_flat.reshape(n_tris, 3, 3)

        # Recompute exact outward geometric normals from deformed triangles.
        new_mesh = TriangleMesh.from_triangles(new_verts, normals=None)
        if check_valid:
            if new_mesh.n_triangles != n_tris:
                raise ValueError(
                    f"FFD produced {n_tris - new_mesh.n_triangles} degenerate zero-area triangles."
                )
            if self.require_positive_volume and new_mesh.volume <= 0.0:
                raise ValueError(
                    f"FFD inverted closed mesh volume (volume={new_mesh.volume:.6g} <= 0)."
                )
            dots = np.einsum("ij,ij->i", new_mesh.normals, self.ref_normals)
            min_dot = float(dots.min())
            if min_dot <= self.min_normal_dot:
                raise ValueError(
                    f"FFD folded mesh surface (min normal dot={min_dot:.4f} <= "
                    f"{self.min_normal_dot:.4f})."
                )

        v_disp = np.zeros(3 * n_tris, dtype=np.float64)
        v_disp[self.inside_idx] = np.linalg.norm(delta_in, axis=1)
        face_disp = np.ascontiguousarray(v_disp.reshape(n_tris, 3).mean(axis=1), dtype=np.float64)
        return new_mesh, face_disp


class FFDLattice3D:
    """Tensor-product Bernstein or Clamped B-Spline 3D FFD lattice on a local bounding box."""

    def __init__(
        self,
        box_min: ArrayLike,
        box_max: ArrayLike,
        n_cp: tuple[int, int, int] = (4, 3, 3),
        *,
        basis: FFDBasis = "bernstein",
        degree: int | tuple[int, int, int] | None = None,
    ) -> None:
        bmin = as_vec3(box_min, "box_min")
        bmax = as_vec3(box_max, "box_max")
        if np.any(bmax <= bmin):
            raise ValueError(f"box_max must be strictly > box_min on all axes: {bmin} vs {bmax}.")
        if len(n_cp) != 3 or any(
            isinstance(n, bool) or not isinstance(n, int | np.integer) or int(n) < 2 for n in n_cp
        ):
            raise ValueError(f"n_cp must be 3 integers >= 2, got {n_cp!r}.")

        bmin.setflags(write=False)
        bmax.setflags(write=False)
        span = np.ascontiguousarray(bmax - bmin, dtype=np.float64)
        span.setflags(write=False)
        self._box_min = bmin
        self._box_max = bmax
        self._span = span
        self._n_cp = (int(n_cp[0]), int(n_cp[1]), int(n_cp[2]))
        self._basis, self._degree = resolve_basis_and_degrees(self._n_cp, basis, degree)
        self._cached_mesh: TriangleMesh | None = None
        self._cached_bound: _BoundFFD | None = None

    @property
    def box_min(self) -> NDArray[np.float64]:
        return self._box_min

    @property
    def box_max(self) -> NDArray[np.float64]:
        return self._box_max

    @property
    def span(self) -> NDArray[np.float64]:
        return self._span

    @property
    def n_cp(self) -> tuple[int, int, int]:
        return self._n_cp

    @property
    def basis(self) -> FFDBasis:
        return self._basis

    @property
    def degree(self) -> tuple[int, int, int]:
        return self._degree

    def knot_vectors(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return read-only clamped knot vectors along (x, y, z) on [0, 1]."""
        return (
            bspline_knots_clamped(self._n_cp[0], self._degree[0]),
            bspline_knots_clamped(self._n_cp[1], self._degree[1]),
            bspline_knots_clamped(self._n_cp[2], self._degree[2]),
        )

    def control_points(self, displacements: ArrayLike | None = None) -> NDArray[np.float64]:
        """Return (nx_cp, ny_cp, nz_cp, 3) lattice control-point coordinates in world space."""
        nx_c, ny_c, nz_c = self._n_cp
        xs = np.linspace(self._box_min[0], self._box_max[0], nx_c, dtype=np.float64)
        ys = np.linspace(self._box_min[1], self._box_max[1], ny_c, dtype=np.float64)
        zs = np.linspace(self._box_min[2], self._box_max[2], nz_c, dtype=np.float64)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.stack([gx, gy, gz], axis=-1)
        if displacements is not None:
            pts = pts + self._validate_displacements(displacements)
        return np.ascontiguousarray(pts, dtype=np.float64)

    def _validate_displacements(self, displacements: ArrayLike) -> NDArray[np.float64]:
        disp = np.asarray(displacements, dtype=np.float64)
        expected = (*self._n_cp, 3)
        if disp.shape != expected:
            raise ValueError(f"Expected displacements shape {expected}, got {disp.shape}.")
        if not np.all(np.isfinite(disp)):
            raise ValueError("FFD displacements contain non-finite (NaN/Inf) values.")
        return np.ascontiguousarray(disp, dtype=np.float64)

    def local_coords(self, points: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Map (N, 3) points to local (s, t, u) and return (stu, inside_mask)."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected points shape (N, 3), got {pts.shape}.")
        stu = (pts - self._box_min[None, :]) / self._span[None, :]
        inside = np.all((stu >= -_BOX_TOL) & (stu <= 1.0 + _BOX_TOL), axis=1)
        return stu, inside

    def deform_points(self, points: ArrayLike, displacements: ArrayLike) -> NDArray[np.float64]:
        """Deform (..., 3) points; vertices outside [box_min, box_max] stay bit-level unchanged."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim < 2 or pts.shape[-1] != 3:
            raise ValueError(f"Expected points with trailing dim 3, got shape {pts.shape}.")
        disp = self._validate_displacements(displacements)
        orig_shape = pts.shape
        flat = pts.reshape(-1, 3).copy()
        if not np.any(disp) or flat.shape[0] == 0:
            return flat.reshape(orig_shape)

        stu, inside = self.local_coords(flat)
        if not np.any(inside):
            return flat.reshape(orig_shape)

        stu_in = np.clip(stu[inside], 0.0, 1.0)
        bx = eval_ffd_basis_1d(stu_in[:, 0], self._n_cp[0], self._basis, self._degree[0])
        by = eval_ffd_basis_1d(stu_in[:, 1], self._n_cp[1], self._basis, self._degree[1])
        bz = eval_ffd_basis_1d(stu_in[:, 2], self._n_cp[2], self._basis, self._degree[2])
        t1 = np.einsum("mi,ijkl->mjkl", bx, disp)
        t2 = np.einsum("mj,mjkl->mkl", by, t1)
        flat[inside] += np.einsum("mk,mkl->ml", bz, t2)
        return flat.reshape(orig_shape)

    def bind(
        self,
        mesh: TriangleMesh,
        *,
        check_volume: bool | None = None,
        min_normal_dot: float = 0.0,
    ) -> _BoundFFD:
        """Precompute and cache Bernstein weights for inside vertices of a fixed TriangleMesh."""
        flat = mesh.vertices.reshape(-1, 3)
        stu, inside = self.local_coords(flat)
        inside_idx = np.nonzero(inside)[0].astype(np.intp, copy=False)

        basis_matrix: NDArray[np.float64] | None = None
        bx: NDArray[np.float64] | None = None
        by: NDArray[np.float64] | None = None
        bz: NDArray[np.float64] | None = None
        if inside_idx.size > 0:
            stu_in = np.clip(stu[inside_idx], 0.0, 1.0)
            bx = eval_ffd_basis_1d(stu_in[:, 0], self._n_cp[0], self._basis, self._degree[0])
            by = eval_ffd_basis_1d(stu_in[:, 1], self._n_cp[1], self._basis, self._degree[1])
            bz = eval_ffd_basis_1d(stu_in[:, 2], self._n_cp[2], self._basis, self._degree[2])
            k_cp = self._n_cp[0] * self._n_cp[1] * self._n_cp[2]
            if k_cp <= _DIRECT_BASIS_MAX_CP:
                # Flatten tensor-product weights for a single BLAS dgemm per deformation.
                w = bx[:, :, None, None] * by[:, None, :, None] * bz[:, None, None, :]
                basis_matrix = np.ascontiguousarray(w.reshape(inside_idx.size, k_cp))
                bx = by = bz = None

        ref_normals = TriangleMesh.from_triangles(mesh.vertices, normals=None).normals
        req_vol = (mesh.volume > 0.0) if check_volume is None else bool(check_volume)
        return _BoundFFD(
            base_mesh=mesh,
            ref_normals=ref_normals,
            inside_idx=inside_idx,
            basis_matrix=basis_matrix,
            bx=bx,
            by=by,
            bz=bz,
            require_positive_volume=req_vol,
            min_normal_dot=float(min_normal_dot),
        )

    def deform_mesh(
        self,
        mesh: TriangleMesh,
        displacements: ArrayLike,
        *,
        check_valid: bool = True,
        check_volume: bool | None = None,
        min_normal_dot: float = 0.0,
    ) -> TriangleMesh:
        """Deform a TriangleMesh using cached precomputed Bernstein weights."""
        disp = self._validate_displacements(displacements)
        req_vol = (mesh.volume > 0.0) if check_volume is None else bool(check_volume)
        bound = self._cached_bound
        if (
            self._cached_mesh is not mesh
            or bound is None
            or bound.require_positive_volume != req_vol
            or bound.min_normal_dot != float(min_normal_dot)
        ):
            bound = self.bind(mesh, check_volume=req_vol, min_normal_dot=min_normal_dot)
            self._cached_mesh = mesh
            self._cached_bound = bound
        deformed, _ = bound.deform(disp, check_valid=check_valid)
        return deformed


class FFDParameterization:
    """Low-dimensional normalized [-1, 1]^D FFD design space with C0/C1 and z-symmetry rules."""

    def __init__(
        self,
        lattice: FFDLattice3D,
        base_mesh: TriangleMesh,
        *,
        max_disp: float | tuple[float, float, float],
        fixed_i: Sequence[int] = (),
        fixed_j: Sequence[int] = (),
        fixed_k: Sequence[int] = (),
        active_axes: Sequence[int | str] = (0, 1, 2),
        z_symmetric: bool = True,
        active_mask: NDArray[np.bool_] | None = None,
        check_volume: bool | None = None,
        min_normal_dot: float = 0.0,
    ) -> None:
        self._lattice = lattice
        self._base_mesh = base_mesh
        self._z_symmetric = bool(z_symmetric)
        self._active_axes = normalize_active_axes(active_axes)
        if isinstance(max_disp, int | float | np.floating | np.integer):
            md = np.full(3, float(max_disp), dtype=np.float64)
        else:
            md = as_vec3(max_disp, "max_disp")
        if np.any(md < 0.0):
            raise ValueError(f"max_disp entries must be >= 0, got {md}.")
        md.setflags(write=False)
        self._max_disp = md

        nx_c, ny_c, nz_c = lattice.n_cp
        fix_i = normalize_fixed_indices(fixed_i, nx_c, "fixed_i")
        fix_j = normalize_fixed_indices(fixed_j, ny_c, "fixed_j")
        fix_k = normalize_fixed_indices(fixed_k, nz_c, "fixed_k")
        if self._z_symmetric:
            # Mirror fixed_k so z-symmetry can never be violated by asymmetric anchoring.
            fix_k |= {nz_c - 1 - k for k in list(fix_k)}

        mask_4d = self._normalize_active_mask(active_mask, (nx_c, ny_c, nz_c))
        entries, names = self._build_dof_table(fix_i, fix_j, fix_k, mask_4d)
        if not entries:
            raise ValueError("FFDParameterization has 0 free parameters; relax fixed planes/axes.")

        self._param_names = tuple(names)
        self._n_params = len(entries)
        n_total = nx_c * ny_c * nz_c * 3
        mat = np.zeros((n_total, self._n_params), dtype=np.float64)
        for col, group in enumerate(entries):
            for i, j, k, ax, scale in group:
                row = (((i * ny_c + j) * nz_c + k) * 3) + ax
                mat[row, col] = scale
        mat.setflags(write=False)
        self._map_matrix = mat
        self._bound = lattice.bind(
            base_mesh, check_volume=check_volume, min_normal_dot=min_normal_dot
        )

    @staticmethod
    def _normalize_active_mask(
        active_mask: NDArray[np.bool_] | None, n_cp: tuple[int, int, int]
    ) -> NDArray[np.bool_] | None:
        if active_mask is None:
            return None
        m = np.asarray(active_mask, dtype=bool)
        if m.shape == n_cp:
            return np.broadcast_to(m[..., None], (*n_cp, 3)).copy()
        if m.shape == (*n_cp, 3):
            return m.copy()
        raise ValueError(f"active_mask must have shape {n_cp} or {(*n_cp, 3)}, got {m.shape}.")

    def _build_dof_table(
        self,
        fix_i: set[int],
        fix_j: set[int],
        fix_k: set[int],
        mask_4d: NDArray[np.bool_] | None,
    ) -> tuple[list[list[tuple[int, int, int, int, float]]], list[str]]:
        nx_c, ny_c, nz_c = self._lattice.n_cp
        k_iter = range((nz_c + 1) // 2) if self._z_symmetric else range(nz_c)
        entries: list[list[tuple[int, int, int, int, float]]] = []
        names: list[str] = []

        for i in range(nx_c):
            if i in fix_i:
                continue
            for j in range(ny_c):
                if j in fix_j:
                    continue
                for k in k_iter:
                    if k in fix_k:
                        continue
                    k_mir = (nz_c - 1 - k) if self._z_symmetric else k
                    for ax in self._active_axes:
                        scale = float(self._max_disp[ax])
                        if scale <= 0.0:
                            continue
                        if mask_4d is not None and not (
                            mask_4d[i, j, k, ax] and mask_4d[i, j, k_mir, ax]
                        ):
                            continue
                        if self._z_symmetric and k == k_mir:
                            # Center symmetry plane must have strictly zero spanwise motion.
                            if ax == 2:
                                continue
                            entries.append([(i, j, k, ax, scale)])
                            names.append(f"i{i}_j{j}_k{k}_d{_AXIS_LABELS[ax]}")
                        elif self._z_symmetric:
                            # Positive dz expands outward (+z moves +, -z moves -); negative tapers.
                            sign_lo = -1.0 if ax == 2 else 1.0
                            entries.append(
                                [(i, j, k, ax, sign_lo * scale), (i, j, k_mir, ax, scale)]
                            )
                            names.append(f"i{i}_j{j}_k{k}m{k_mir}_d{_AXIS_LABELS[ax]}")
                        else:
                            entries.append([(i, j, k, ax, scale)])
                            names.append(f"i{i}_j{j}_k{k}_d{_AXIS_LABELS[ax]}")
        return entries, names

    @property
    def lattice(self) -> FFDLattice3D:
        return self._lattice

    @property
    def base_mesh(self) -> TriangleMesh:
        return self._base_mesh

    @property
    def n_params(self) -> int:
        return self._n_params

    @property
    def param_names(self) -> tuple[str, ...]:
        return self._param_names

    @property
    def z_symmetric(self) -> bool:
        return self._z_symmetric

    @property
    def max_disp(self) -> NDArray[np.float64]:
        return self._max_disp

    def params_to_displacements(self, params: ArrayLike) -> NDArray[np.float64]:
        """Map normalized design vector z in [-1, 1]^D to (nx_cp, ny_cp, nz_cp, 3) displacements."""
        z = np.asarray(params, dtype=np.float64)
        if z.shape != (self._n_params,):
            raise ValueError(f"Expected params shape ({self._n_params},), got {z.shape}.")
        if not np.all(np.isfinite(z)):
            raise ValueError("FFD params must be finite.")
        z_clipped = np.clip(z, -1.0, 1.0)
        flat = self._map_matrix @ z_clipped
        return np.ascontiguousarray(flat.reshape(*self._lattice.n_cp, 3), dtype=np.float64)

    def control_points(self, params: ArrayLike | None = None) -> NDArray[np.float64]:
        """Return (nx_cp, ny_cp, nz_cp, 3) world coordinates of deformed FFD control lattice."""
        disp = None if params is None else self.params_to_displacements(params)
        return self._lattice.control_points(disp)

    def deform(
        self, params: ArrayLike, *, check_valid: bool = True
    ) -> tuple[TriangleMesh, NDArray[np.float64]]:
        """Deform base_mesh for design vector z and return (new_mesh, face_disp_mag)."""
        disp = self.params_to_displacements(params)
        return self._bound.deform(disp, check_valid=check_valid)


def make_default_rear_ffd(
    body_mesh: TriangleMesh,
    *,
    rear_fraction: float = 0.50,
    n_cp: tuple[int, int, int] | None = None,
    basis: FFDBasis = "bernstein",
    degree: int | tuple[int, int, int] | None = None,
    dy_fraction: float = 0.24,
    dz_fraction: float = 0.24,
    dx_fraction: float = 0.0,
) -> FFDParameterization:
    """Build a C1-continuous, z-symmetric rear-body FFD (8D Bernstein or 16D local B-Spline)."""
    if not (0.15 <= rear_fraction <= 0.90):
        raise ValueError(f"rear_fraction must be in [0.15, 0.90], got {rear_fraction}.")
    if dx_fraction < 0.0:
        raise ValueError(f"dx_fraction must be >= 0, got {dx_fraction}.")
    if n_cp is None:
        resolved_n_cp = (6, 2, 2) if basis == "bspline" else (4, 2, 2)
    else:
        resolved_n_cp = n_cp
    resolved_degree = (
        (2, 1, 1)
        if (basis == "bspline" and degree is None and resolved_n_cp == (6, 2, 2))
        else degree
    )

    bmin, bmax = body_mesh.bounds_min, body_mesh.bounds_max
    ext = bmax - bmin
    if np.any(ext <= 1e-12):
        raise ValueError("body_mesh has degenerate zero extent along at least one axis.")

    # Start box cleanly aft of the mid-body with small outer padding so surface vertices lie inside.
    x_start = float(bmax[0] - rear_fraction * ext[0])
    box_min = (x_start, float(bmin[1] - 0.01 * ext[1]), float(bmin[2] - 0.01 * ext[2]))
    box_max = (
        float(bmax[0] + 0.01 * ext[0]),
        float(bmax[1] + 0.01 * ext[1]),
        float(bmax[2] + 0.01 * ext[2]),
    )
    lattice = FFDLattice3D(
        box_min, box_max, n_cp=resolved_n_cp, basis=basis, degree=resolved_degree
    )
    fixed_i = (0, 1) if resolved_n_cp[0] >= 3 else (0,)
    max_disp = (
        float(dx_fraction * ext[0]),
        float(dy_fraction * ext[1]),
        float(dz_fraction * 0.5 * ext[2]),
    )
    if dx_fraction > 0.0:
        # Activate trailing-edge dx only on the aftmost plane (i = -1) to streamline/boat-tail.
        active_mask = np.ones((*resolved_n_cp, 3), dtype=bool)
        active_mask[:-1, :, :, 0] = False
        return FFDParameterization(
            lattice,
            body_mesh,
            max_disp=max_disp,
            fixed_i=fixed_i,
            active_axes=("x", "y", "z"),
            z_symmetric=True,
            active_mask=active_mask,
        )
    return FFDParameterization(
        lattice,
        body_mesh,
        max_disp=max_disp,
        fixed_i=fixed_i,
        active_axes=("y", "z"),
        z_symmetric=True,
    )


__all__ = [
    "FFDLattice3D",
    "FFDParameterization",
    "make_default_rear_ffd",
    "make_fastback_body_meshes",
]
