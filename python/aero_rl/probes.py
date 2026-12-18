"""Reusable zero-copy flow field probes and sliding history buffers for AFC environments."""

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

ProbeField = Literal["pressure", "ux", "uy", "vorticity"]
_VALID_FIELDS: tuple[ProbeField, ...] = ("pressure", "ux", "uy", "vorticity")


def _validate_probe_coords(
    coords: NDArray[np.integer] | Sequence[tuple[int, int]],
    nx: int,
    ny: int,
    margin: int,
    mask: NDArray[np.uint8] | None,
) -> NDArray[np.intp]:
    arr = np.asarray(coords)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
        raise ValueError(
            f"coords must be a non-empty (M, 2) array of (y, x) indices, got shape {arr.shape}."
        )
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"coords must have integer dtype, got {arr.dtype}.")

    int_coords = np.ascontiguousarray(arr, dtype=np.intp)
    ys = int_coords[:, 0]
    xs = int_coords[:, 1]
    if (
        (ys < margin).any()
        or (ys >= ny - margin).any()
        or (xs < margin).any()
        or (xs >= nx - margin).any()
    ):
        raise ValueError(
            f"All probes must lie within y in [{margin}, {ny - margin}) and "
            f"x in [{margin}, {nx - margin}); margin={margin} required by selected fields."
        )

    if mask is not None:
        if mask.shape != (ny, nx):
            raise ValueError(f"mask shape {mask.shape} does not match grid {(ny, nx)}.")
        solid_count = int(np.count_nonzero(mask[ys, xs] != 0))
        if solid_count > 0:
            raise ValueError(f"{solid_count} probe(s) fall on solid obstacle cells (mask != 0).")

    int_coords.setflags(write=False)
    return int_coords


def _validate_probe_fields(fields: Sequence[ProbeField]) -> tuple[ProbeField, ...]:
    field_tuple = tuple(fields)
    if not field_tuple:
        raise ValueError("fields must be a non-empty sequence of probe channel names.")
    seen: set[str] = set()
    for name in field_tuple:
        if name not in _VALID_FIELDS:
            raise ValueError(f"Unknown probe field {name!r}; valid fields are {_VALID_FIELDS}.")
        if name in seen:
            raise ValueError(f"Duplicate probe field {name!r} is not allowed.")
        seen.add(name)
    return field_tuple


class ProbeArray:
    """Zero-copy dimensionless sampler at fixed 2D fluid coordinates (y, x)."""

    def __init__(
        self,
        coords: NDArray[np.integer] | Sequence[tuple[int, int]],
        nx: int,
        ny: int,
        mask: NDArray[np.uint8] | None = None,
        fields: Sequence[ProbeField] = ("pressure", "ux", "uy"),
        rho0: float = 1.0,
        u_inlet: float = 0.08,
        char_length: float = 1.0,
    ) -> None:
        if nx < 2 or ny < 2:
            raise ValueError(f"Grid dimensions must be >= 2, got nx={nx}, ny={ny}.")
        if not (np.isfinite(rho0) and rho0 > 0.0):
            raise ValueError(f"rho0 must be finite and > 0, got {rho0}.")
        if not (np.isfinite(u_inlet) and u_inlet > 0.0):
            raise ValueError(f"u_inlet must be finite and > 0, got {u_inlet}.")
        if not (np.isfinite(char_length) and char_length > 0.0):
            raise ValueError(f"char_length must be finite and > 0, got {char_length}.")

        self._fields = _validate_probe_fields(fields)
        margin = 1 if "vorticity" in self._fields else 0
        self._coords = _validate_probe_coords(coords, nx, ny, margin, mask)
        self._ys = self._coords[:, 0]
        self._xs = self._coords[:, 1]
        self._nx = int(nx)
        self._ny = int(ny)
        self._rho0 = np.float32(rho0)
        # Pressure coefficient: p' / q_inf where p' = (rho - rho0) / 3 and q_inf = 0.5 * rho0 * U^2.
        self._pressure_scale = np.float32(2.0 / (3.0 * rho0 * u_inlet * u_inlet))
        self._inv_u = np.float32(1.0 / u_inlet)
        # Central-difference vorticity includes 0.5 factor and scales by char_length / u_inlet.
        self._vort_scale = np.float32(0.5 * char_length / u_inlet)

    @property
    def coords(self) -> NDArray[np.intp]:
        return self._coords

    @property
    def ys(self) -> NDArray[np.intp]:
        return self._ys

    @property
    def xs(self) -> NDArray[np.intp]:
        return self._xs

    @property
    def fields(self) -> tuple[ProbeField, ...]:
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
    ) -> NDArray[np.float32]:
        """Sample dimensionless probe readings directly from zero-copy (ny, nx) field views.

        Returns a channel-major 1D float32 array of length len(fields) * n_probes.
        """
        expected = (self._ny, self._nx)
        if rho.shape != expected or ux.shape != expected or uy.shape != expected:
            raise ValueError(
                f"Expected field shapes {expected}, got rho={rho.shape}, "
                f"ux={ux.shape}, uy={uy.shape}."
            )

        m = self.n_probes
        ys, xs = self._ys, self._xs
        out = np.empty(self.n_features, dtype=np.float32)
        for ch_idx, field in enumerate(self._fields):
            sl = slice(ch_idx * m, (ch_idx + 1) * m)
            if field == "pressure":
                out[sl] = (rho[ys, xs] - self._rho0) * self._pressure_scale
            elif field == "ux":
                out[sl] = ux[ys, xs] * self._inv_u
            elif field == "uy":
                out[sl] = uy[ys, xs] * self._inv_u
            else:
                duy_2 = uy[ys, xs + 1] - uy[ys, xs - 1]
                dux_2 = ux[ys + 1, xs] - ux[ys - 1, xs]
                out[sl] = (duy_2 - dux_2) * self._vort_scale
        return out

    def sample_solver(self, solver: object) -> NDArray[np.float32]:
        """Convenience wrapper sampling zero-copy views from a 2D ISolver instance."""
        return self.sample(solver.density(), solver.velocity_x(), solver.velocity_y())  # type: ignore[attr-defined]


def cylinder_wake_probes(
    nx: int,
    ny: int,
    cx: float,
    cy: float,
    diameter: float,
    mask: NDArray[np.uint8] | None = None,
    margin: int = 1,
    x_max: int | None = None,
    ring_radii_ratios: Sequence[float] = (0.65, 0.95),
    ring_angles_deg: Sequence[float] = (20.0, 45.0, 70.0, 110.0, 135.0, 160.0),
    wake_x_ratios: Sequence[float] = (0.75, 1.25, 1.75, 2.5, 3.5, 4.5, 6.0),
    wake_y_ratios: Sequence[float] = (0.25, 0.65, 1.15),
) -> NDArray[np.intp]:
    """Generate a mirror-symmetric near-wall + wake probe layout around a 2D cylinder.

    Points are emitted in top/bottom mirror pairs around `cy` so symmetric grids
    (`cy = 0.5 * (ny - 1)`) yield bit-exact up/down pairing for antisymmetric control features.
    """
    if nx < 3 or ny < 3:
        raise ValueError(f"Grid must be at least 3x3, got ({nx}, {ny}).")
    if not (np.isfinite(diameter) and diameter > 0.0):
        raise ValueError(f"diameter must be finite and > 0, got {diameter}.")
    if margin < 0 or 2 * margin >= min(nx, ny):
        raise ValueError(f"Invalid margin {margin} for grid ({nx}, {ny}).")
    if mask is not None and mask.shape != (ny, nx):
        raise ValueError(f"mask shape {mask.shape} does not match grid {(ny, nx)}.")

    x_hi = nx - margin if x_max is None else min(nx - margin, int(x_max) + 1)
    y_hi = ny - margin
    if x_hi <= margin:
        raise ValueError(f"x_max={x_max} leaves no valid interior x columns with margin={margin}.")

    candidates: list[tuple[int, int]] = []
    for ratio in ring_radii_ratios:
        radius = float(ratio) * float(diameter)
        for deg in ring_angles_deg:
            rad = np.deg2rad(float(deg))
            px = int(round(cx + radius * np.cos(rad)))
            py_top = int(round(cy + radius * np.sin(rad)))
            py_bot = int(round(2.0 * cy - py_top))
            candidates.append((py_top, px))
            candidates.append((py_bot, px))

    for xr in wake_x_ratios:
        px = int(round(cx + float(xr) * float(diameter)))
        for yr in wake_y_ratios:
            py_top = int(round(cy + float(yr) * float(diameter)))
            py_bot = int(round(2.0 * cy - py_top))
            candidates.append((py_top, px))
            candidates.append((py_bot, px))

    seen: set[tuple[int, int]] = set()
    kept: list[tuple[int, int]] = []
    for py, px in candidates:
        if not (margin <= py < y_hi and margin <= px < x_hi):
            continue
        if mask is not None and mask[py, px] != 0:
            continue
        pt = (py, px)
        if pt not in seen:
            seen.add(pt)
            kept.append(pt)

    if not kept:
        raise ValueError("No valid fluid probes generated for the specified geometry and grid.")
    return np.array(kept, dtype=np.intp)


def cylinder_surface_probes(
    nx: int,
    ny: int,
    cx: float,
    cy: float,
    diameter: float,
    mask: NDArray[np.uint8],
    *,
    angles_deg: Sequence[float] = (20.0, 45.0, 65.0, 115.0, 135.0, 160.0),
    standoff_cells: float = 0.0,
    margin: int = 1,
    x_max: int | None = None,
) -> NDArray[np.intp]:
    """Place mirror-symmetric surface probes on the first fluid layer outside a 2D cylinder.

    Default polar angles ``(20, 45, 65, 115, 135, 160)`` deg emit 12 top/bottom mirror-paired
    wall-adjacent fluid cells spanning front shoulder to trailing edge while avoiding the
    ``+-90 deg`` synthetic-jet actuator slots.
    """
    if nx < 3 or ny < 3:
        raise ValueError(f"Grid must be at least 3x3, got ({nx}, {ny}).")
    if not (np.isfinite(diameter) and diameter > 0.0):
        raise ValueError(f"diameter must be finite and > 0, got {diameter}.")
    if not (np.isfinite(standoff_cells) and standoff_cells >= 0.0):
        raise ValueError(f"standoff_cells must be finite and >= 0, got {standoff_cells}.")
    if margin < 0 or 2 * margin >= min(nx, ny):
        raise ValueError(f"Invalid margin {margin} for grid ({nx}, {ny}).")
    if mask.shape != (ny, nx):
        raise ValueError(f"mask shape {mask.shape} does not match grid {(ny, nx)}.")

    ang_list = [float(a) for a in angles_deg]
    if not ang_list or any((not np.isfinite(a)) or a < 0.0 or a > 180.0 for a in ang_list):
        raise ValueError("angles_deg must be a non-empty sequence of finite angles in [0, 180].")

    x_hi = nx - margin if x_max is None else min(nx - margin, int(x_max) + 1)
    y_hi = ny - margin
    if x_hi <= margin:
        raise ValueError(f"x_max={x_max} leaves no valid interior x columns with margin={margin}.")

    r0 = 0.5 * float(diameter) + float(standoff_cells)
    radii = r0 + np.arange(25, dtype=np.float64) * 0.2
    seen: set[tuple[int, int]] = set()
    kept: list[tuple[int, int]] = []

    for deg in ang_list:
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        for r in radii:
            px = int(round(cx + r * ca))
            py_top = int(round(cy + r * sa))
            py_bot = int(round(2.0 * cy - py_top))
            in_bounds = (
                margin <= px < x_hi
                and margin <= py_top < y_hi
                and margin <= py_bot < y_hi
            )
            if not in_bounds:
                continue
            if mask[py_top, px] == 0 and mask[py_bot, px] == 0:
                p_top, p_bot = (py_top, px), (py_bot, px)
                if p_top not in seen and (p_bot == p_top or p_bot not in seen):
                    seen.add(p_top)
                    kept.append(p_top)
                    if p_bot != p_top:
                        seen.add(p_bot)
                        kept.append(p_bot)
                break

    if not kept:
        raise ValueError("No valid wall-adjacent fluid probes found for the specified cylinder.")
    return np.array(kept, dtype=np.intp)


class ProbeHistoryBuffer:
    """Fixed-length chronological sliding buffer for probe feature vectors."""

    def __init__(self, n_features: int, history_len: int = 1) -> None:
        if n_features < 1 or history_len < 1:
            raise ValueError(
                f"n_features and history_len must be >= 1, got ({n_features}, {history_len})."
            )
        self._n_features = int(n_features)
        self._history_len = int(history_len)
        self._buf = np.zeros((self._history_len, self._n_features), dtype=np.float32)
        self._initialized = False

    @property
    def history_len(self) -> int:
        return self._history_len

    @property
    def n_features(self) -> int:
        return self._n_features

    @property
    def total_dim(self) -> int:
        return self._history_len * self._n_features

    def _validate_frame(self, frame: NDArray[np.floating]) -> NDArray[np.float32]:
        arr = np.asarray(frame, dtype=np.float32)
        if arr.shape != (self._n_features,):
            raise ValueError(f"Expected frame shape {(self._n_features,)}, got {arr.shape}.")
        return arr

    def reset(self, frame: NDArray[np.floating]) -> NDArray[np.float32]:
        """Tile the initial frame across all history slots to prevent cold-start zero steps."""
        arr = self._validate_frame(frame)
        self._buf[:] = arr
        self._initialized = True
        return self._buf.reshape(-1).copy()

    def push(self, frame: NDArray[np.floating]) -> NDArray[np.float32]:
        """Append the newest frame and return an owned 1D float32 history vector."""
        if not self._initialized:
            return self.reset(frame)
        arr = self._validate_frame(frame)
        if self._history_len > 1:
            self._buf[:-1] = self._buf[1:]
        self._buf[-1] = arr
        return self._buf.reshape(-1).copy()

    def current(self) -> NDArray[np.float32]:
        """Return an owned 1D float32 copy of the current history buffer."""
        if not self._initialized:
            raise RuntimeError("ProbeHistoryBuffer must be reset() before calling current().")
        return self._buf.reshape(-1).copy()


from aero_rl._airfoil_probes import (  # noqa: E402, F401
    airfoil_surface_probes,
    airfoil_wake_probes,
)
