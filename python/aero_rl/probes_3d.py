"""Reusable zero-copy 3D flow field probes for 3D active flow control environments."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

ProbeField3D = Literal["pressure", "ux", "uy", "uz"]
_VALID_FIELDS_3D: tuple[ProbeField3D, ...] = ("pressure", "ux", "uy", "uz")


def _validate_probe_coords_3d(
    coords: NDArray[np.integer] | Sequence[tuple[int, int, int]],
    nx: int,
    ny: int,
    nz: int,
    mask: NDArray[np.uint8] | None,
) -> NDArray[np.intp]:
    arr = np.asarray(coords)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1:
        raise ValueError(
            f"coords must be a non-empty (M, 3) array of (z, y, x) indices, got shape {arr.shape}."
        )
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"coords must have integer dtype, got {arr.dtype}.")

    int_coords = np.ascontiguousarray(arr, dtype=np.intp)
    zs, ys, xs = int_coords[:, 0], int_coords[:, 1], int_coords[:, 2]
    if (
        (zs < 0).any()
        or (zs >= nz).any()
        or (ys < 0).any()
        or (ys >= ny).any()
        or (xs < 0).any()
        or (xs >= nx).any()
    ):
        raise ValueError(
            f"All 3D probes must lie within z in [0, {nz}), y in [0, {ny}), x in [0, {nx})."
        )

    if mask is not None:
        if mask.shape != (nz, ny, nx):
            raise ValueError(f"mask shape {mask.shape} does not match 3D grid {(nz, ny, nx)}.")
        solid_count = int(np.count_nonzero(mask[zs, ys, xs] != 0))
        if solid_count > 0:
            raise ValueError(f"{solid_count} 3D probe(s) fall on solid obstacle cells (mask != 0).")

    int_coords.setflags(write=False)
    return int_coords


def _validate_probe_fields_3d(fields: Sequence[ProbeField3D]) -> tuple[ProbeField3D, ...]:
    field_tuple = tuple(fields)
    if not field_tuple:
        raise ValueError("fields must be a non-empty sequence of 3D probe channel names.")
    seen: set[str] = set()
    for name in field_tuple:
        if name not in _VALID_FIELDS_3D:
            raise ValueError(
                f"Unknown 3D probe field {name!r}; valid fields are {_VALID_FIELDS_3D}."
            )
        if name in seen:
            raise ValueError(f"Duplicate 3D probe field {name!r} is not allowed.")
        seen.add(name)
    return field_tuple


class ProbeArray3D:
    """Zero-copy dimensionless sampler at fixed 3D fluid coordinates (z, y, x)."""

    def __init__(
        self,
        coords: NDArray[np.integer] | Sequence[tuple[int, int, int]],
        nx: int,
        ny: int,
        nz: int,
        mask: NDArray[np.uint8] | None = None,
        fields: Sequence[ProbeField3D] = ("pressure", "ux", "uy", "uz"),
        rho0: float = 1.0,
        u_inlet: float = 0.08,
    ) -> None:
        if nx < 2 or ny < 2 or nz < 2:
            raise ValueError(f"3D grid dimensions must be >= 2, got ({nx}, {ny}, {nz}).")
        if not (np.isfinite(rho0) and rho0 > 0.0):
            raise ValueError(f"rho0 must be finite and > 0, got {rho0}.")
        if not (np.isfinite(u_inlet) and u_inlet > 0.0):
            raise ValueError(f"u_inlet must be finite and > 0, got {u_inlet}.")

        self._fields = _validate_probe_fields_3d(fields)
        self._coords = _validate_probe_coords_3d(coords, nx, ny, nz, mask)
        self._zs = self._coords[:, 0]
        self._ys = self._coords[:, 1]
        self._xs = self._coords[:, 2]
        self._nx, self._ny, self._nz = int(nx), int(ny), int(nz)
        self._rho0 = np.float32(rho0)
        # Pressure coefficient: p' / q_inf where p' = (rho - rho0) / 3 and q_inf = 0.5 * rho0 * U^2.
        self._pressure_scale = np.float32(2.0 / (3.0 * rho0 * u_inlet * u_inlet))
        self._inv_u = np.float32(1.0 / u_inlet)

    @property
    def coords(self) -> NDArray[np.intp]:
        return self._coords

    @property
    def zs(self) -> NDArray[np.intp]:
        return self._zs

    @property
    def ys(self) -> NDArray[np.intp]:
        return self._ys

    @property
    def xs(self) -> NDArray[np.intp]:
        return self._xs

    @property
    def fields(self) -> tuple[ProbeField3D, ...]:
        return self._fields

    @property
    def n_probes(self) -> int:
        return int(self._coords.shape[0])

    @property
    def n_channels(self) -> int:
        return len(self._fields)

    @property
    def n_features(self) -> int:
        return self.n_probes * self.n_channels

    def sample(
        self,
        rho: NDArray[np.floating],
        ux: NDArray[np.floating],
        uy: NDArray[np.floating],
        uz: NDArray[np.floating],
    ) -> NDArray[np.float32]:
        """Sample dimensionless probe readings directly from zero-copy (nz, ny, nx) field views.

        Returns a channel-major 1D float32 array of length len(fields) * n_probes.
        """
        expected = (self._nz, self._ny, self._nx)
        if (
            rho.shape != expected
            or ux.shape != expected
            or uy.shape != expected
            or uz.shape != expected
        ):
            raise ValueError(
                f"Expected 3D field shapes {expected}, got rho={rho.shape}, "
                f"ux={ux.shape}, uy={uy.shape}, uz={uz.shape}."
            )

        m = self.n_probes
        zs, ys, xs = self._zs, self._ys, self._xs
        out = np.empty(self.n_features, dtype=np.float32)
        for ch_idx, field in enumerate(self._fields):
            sl = slice(ch_idx * m, (ch_idx + 1) * m)
            if field == "pressure":
                out[sl] = (rho[zs, ys, xs] - self._rho0) * self._pressure_scale
            elif field == "ux":
                out[sl] = ux[zs, ys, xs] * self._inv_u
            elif field == "uy":
                out[sl] = uy[zs, ys, xs] * self._inv_u
            else:
                out[sl] = uz[zs, ys, xs] * self._inv_u
        return out

    def sample_solver(self, solver: object) -> NDArray[np.float32]:
        """Convenience wrapper sampling zero-copy views from a 3D ISolver instance."""
        return self.sample(
            solver.density(),  # type: ignore[attr-defined]
            solver.velocity_x(),  # type: ignore[attr-defined]
            solver.velocity_y(),  # type: ignore[attr-defined]
            solver.velocity_z(),  # type: ignore[attr-defined]
        )


def sphere_wake_probes(
    nx: int,
    ny: int,
    nz: int,
    cx: float,
    cy: float,
    cz: float,
    diameter: float,
    mask: NDArray[np.uint8] | None = None,
    margin: int = 1,
    x_max: int | None = None,
    near_x_ratios: Sequence[float] = (-0.25, 0.25, 0.65),
    near_yz_ratios: Sequence[tuple[float, float]] = ((0.60, 0.25), (0.25, 0.60)),
    wake_x_ratios: Sequence[float] = (1.0, 1.75, 2.5, 3.5, 4.5),
    wake_yz_ratios: Sequence[tuple[float, float]] = ((0.35, 0.35), (0.80, 0.30), (0.30, 0.80)),
) -> NDArray[np.intp]:
    """Generate a 4-fold y/z mirror-symmetric near-wall + wake 3D probe layout around a sphere.

    Probes are emitted in atomic 4-fold mirror quartets:
        [(+z, +y, x), (+z, -y, x), (-z, +y, x), (-z, -y, x)]
    so symmetric centered grids (`cy = 0.5*(ny-1)`, `cz = 0.5*(nz-1)`) yield bit-exact pitch (y)
    and yaw (z) antisymmetric features with exact 90-degree rotational equivariance.
    """
    if nx < 4 or ny < 4 or nz < 4:
        raise ValueError(f"3D grid must be at least 4x4x4, got ({nx}, {ny}, {nz}).")
    if not (np.isfinite(diameter) and diameter > 0.0):
        raise ValueError(f"diameter must be finite and > 0, got {diameter}.")
    if margin < 0 or 2 * margin >= min(nx, ny, nz):
        raise ValueError(f"Invalid margin {margin} for 3D grid ({nx}, {ny}, {nz}).")
    if mask is not None and mask.shape != (nz, ny, nx):
        raise ValueError(f"mask shape {mask.shape} does not match 3D grid {(nz, ny, nx)}.")

    x_hi = nx - margin if x_max is None else min(nx - margin, int(x_max) + 1)
    y_hi_lim = ny - margin
    z_hi_lim = nz - margin
    if x_hi <= margin:
        raise ValueError(f"x_max={x_max} leaves no valid interior x columns with margin={margin}.")

    specs = (
        [(xr, dy, dz) for xr in near_x_ratios for dy, dz in near_yz_ratios]
        + [(xr, dy, dz) for xr in wake_x_ratios for dy, dz in wake_yz_ratios]
    )

    seen: set[tuple[int, int, int]] = set()
    kept: list[tuple[int, int, int]] = []
    for xr, dy_r, dz_r in specs:
        px = int(round(cx + float(xr) * float(diameter)))
        if not (margin <= px < x_hi):
            continue
        py_hi = int(round(cy + float(dy_r) * float(diameter)))
        py_lo = int(round(2.0 * cy - py_hi))
        pz_hi = int(round(cz + float(dz_r) * float(diameter)))
        pz_lo = int(round(2.0 * cz - pz_hi))
        if not (py_hi > py_lo and pz_hi > pz_lo):
            continue

        quartet = (
            (pz_hi, py_hi, px),
            (pz_hi, py_lo, px),
            (pz_lo, py_hi, px),
            (pz_lo, py_lo, px),
        )
        valid = True
        for pz, py, x_c in quartet:
            if not (margin <= pz < z_hi_lim and margin <= py < y_hi_lim):
                valid = False
                break
            if mask is not None and mask[pz, py, x_c] != 0:
                valid = False
                break
            if (pz, py, x_c) in seen:
                valid = False
                break
        if valid:
            seen.update(quartet)
            kept.extend(quartet)

    if not kept:
        raise ValueError("No valid 3D fluid probe quartets generated for the specified geometry.")
    return np.array(kept, dtype=np.intp)
