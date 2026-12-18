"""Airfoil surface and wake probe layout generators (pure NumPy)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from aero_rl.geometry import AirfoilParams, _naca4_camber_line, _naca4_half_thickness

_DEFAULT_UPPER_FRACS: tuple[float, ...] = (0.02, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.94)
_DEFAULT_LOWER_FRACS: tuple[float, ...] = (0.06, 0.22, 0.40, 0.58, 0.76, 0.92)
_DEFAULT_WAKE_X_OFFSETS: tuple[float, ...] = (-0.1, 0.15, 0.4, 0.65, 0.9, 1.2, 1.55, 1.95, 2.4)
_DEFAULT_WAKE_Y_OFFSETS: tuple[float, ...] = (-0.45, -0.2, 0.05, 0.3, 0.55, 0.8)


def naca4_surface_points_and_normals(
    x_bar: NDArray[np.float64],
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams,
    *,
    upper: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute world-space surface points (x, y) and outward unit normals (nx, ny) on a NACA4."""
    xb = np.clip(np.asarray(x_bar, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    sign = 1.0 if upper else -1.0
    yc = _naca4_camber_line(xb, params.m, params.p)
    yt = _naca4_half_thickness(xb, params.t)
    yb = yc + sign * yt

    eps = 1e-5
    x_lo = np.clip(xb - eps, 1e-5, 1.0 - 1e-5)
    x_hi = np.clip(xb + eps, 1e-5, 1.0 - 1e-5)
    y_lo = _naca4_camber_line(x_lo, params.m, params.p) + sign * _naca4_half_thickness(
        x_lo, params.t
    )
    y_hi = _naca4_camber_line(x_hi, params.m, params.p) + sign * _naca4_half_thickness(
        x_hi, params.t
    )
    dy_dx = (y_hi - y_lo) / np.maximum(x_hi - x_lo, 1e-9)

    # Local outward normal: (-dy/dx, +1) on upper surface; (+dy/dx, -1) on lower surface.
    norm = np.hypot(dy_dx, 1.0)
    nx_l = (-sign * dy_dx) / norm
    ny_l = sign / norm

    alpha = np.deg2rad(params.alpha_deg)
    cos_a = float(np.cos(alpha))
    sin_a = float(np.sin(alpha))
    # Inverse of geometry.naca4_mask world->local rotation around quarter-chord pivot.
    dx_l = (xb - 0.25) * float(chord)
    dy_l = yb * float(chord)
    xw = float(x_pivot) + dx_l * cos_a + dy_l * sin_a
    yw = float(y_pivot) - dx_l * sin_a + dy_l * cos_a
    nx_w = nx_l * cos_a + ny_l * sin_a
    ny_w = -nx_l * sin_a + ny_l * cos_a
    return xw, yw, nx_w, ny_w


def _validate_airfoil_probe_args(
    nx: int,
    ny: int,
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams | None,
    mask: NDArray[np.uint8],
    margin: int,
    x_max: int | None,
) -> tuple[AirfoilParams, int, int]:
    if nx < 3 or ny < 3:
        raise ValueError(f"Grid must be at least 3x3, got ({nx}, {ny}).")
    if not (np.isfinite(chord) and chord > 0.0):
        raise ValueError(f"chord must be finite and > 0, got {chord}.")
    if not (np.isfinite(x_pivot) and np.isfinite(y_pivot)):
        raise ValueError(f"Pivot must be finite, got ({x_pivot}, {y_pivot}).")
    if margin < 0 or 2 * margin >= min(nx, ny):
        raise ValueError(f"Invalid margin {margin} for grid ({nx}, {ny}).")
    if mask.shape != (ny, nx):
        raise ValueError(f"mask shape {mask.shape} does not match grid {(ny, nx)}.")

    resolved = AirfoilParams() if params is None else params
    resolved.validate()
    x_hi = nx - margin if x_max is None else min(nx - margin, int(x_max) + 1)
    y_hi = ny - margin
    if x_hi <= margin:
        raise ValueError(f"x_max={x_max} leaves no valid interior x columns with margin={margin}.")
    return resolved, x_hi, y_hi


def _build_excluded_fluid_set(
    exclude_coords: NDArray[np.integer] | None, ny: int, nx: int
) -> set[tuple[int, int]]:
    if exclude_coords is None or len(exclude_coords) == 0:
        return set()
    arr = np.asarray(exclude_coords, dtype=np.intp)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"exclude_coords must have shape (K, 2), got {arr.shape}.")
    forbidden: set[tuple[int, int]] = set()
    for ey, ex in arr:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                py, px = int(ey) + dy, int(ex) + dx
                if 0 <= py < ny and 0 <= px < nx:
                    forbidden.add((py, px))
    return forbidden


def _march_surface_side(
    fracs: Sequence[float],
    *,
    upper: bool,
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams,
    mask: NDArray[np.uint8],
    standoff_cells: float,
    margin: int,
    x_hi: int,
    y_hi: int,
    forbidden: set[tuple[int, int]],
    seen: set[tuple[int, int]],
    kept: list[tuple[int, int]],
) -> None:
    if not fracs:
        return
    arr = np.asarray(fracs, dtype=np.float64)
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0) or np.any(arr >= 1.0):
        raise ValueError("Surface probe chord fractions must be finite and strictly in (0, 1).")
    xw, yw, nx_w, ny_w = naca4_surface_points_and_normals(
        arr, chord, x_pivot, y_pivot, params, upper=upper
    )
    dists = float(standoff_cells) + np.arange(40, dtype=np.float64) * 0.25
    for idx in range(arr.size):
        for dist in dists:
            px = int(round(float(xw[idx] + dist * nx_w[idx])))
            py = int(round(float(yw[idx] + dist * ny_w[idx])))
            if not (margin <= px < x_hi and margin <= py < y_hi):
                continue
            if mask[py, px] != 0:
                continue
            pt = (py, px)
            if pt in forbidden:
                continue
            if pt not in seen:
                seen.add(pt)
                kept.append(pt)
            break


def airfoil_surface_probes(
    nx: int,
    ny: int,
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams | None,
    mask: NDArray[np.uint8],
    *,
    upper_x_fracs: Sequence[float] = _DEFAULT_UPPER_FRACS,
    lower_x_fracs: Sequence[float] = _DEFAULT_LOWER_FRACS,
    exclude_coords: NDArray[np.integer] | None = None,
    standoff_cells: float = 0.0,
    margin: int = 1,
    x_max: int | None = None,
) -> NDArray[np.intp]:
    """Place wall-adjacent surface probes along upper (suction) and lower (pressure) NACA surfaces.

    Marches along exact analytical outward normals to find the first fluid cell at each chordwise
    station, skipping cells inside ``mask`` and any fluid cells 8-adjacent to ``exclude_coords``
    (e.g., dual synthetic-jet actuator slots).
    """
    if not (np.isfinite(standoff_cells) and standoff_cells >= 0.0):
        raise ValueError(f"standoff_cells must be finite and >= 0, got {standoff_cells}.")
    resolved, x_hi, y_hi = _validate_airfoil_probe_args(
        nx, ny, chord, x_pivot, y_pivot, params, mask, margin, x_max
    )
    if not upper_x_fracs and not lower_x_fracs:
        raise ValueError("At least one of upper_x_fracs or lower_x_fracs must be non-empty.")

    forbidden = _build_excluded_fluid_set(exclude_coords, ny, nx)
    seen: set[tuple[int, int]] = set()
    kept: list[tuple[int, int]] = []
    _march_surface_side(
        upper_x_fracs,
        upper=True,
        chord=chord,
        x_pivot=x_pivot,
        y_pivot=y_pivot,
        params=resolved,
        mask=mask,
        standoff_cells=standoff_cells,
        margin=margin,
        x_hi=x_hi,
        y_hi=y_hi,
        forbidden=forbidden,
        seen=seen,
        kept=kept,
    )
    _march_surface_side(
        lower_x_fracs,
        upper=False,
        chord=chord,
        x_pivot=x_pivot,
        y_pivot=y_pivot,
        params=resolved,
        mask=mask,
        standoff_cells=standoff_cells,
        margin=margin,
        x_hi=x_hi,
        y_hi=y_hi,
        forbidden=forbidden,
        seen=seen,
        kept=kept,
    )
    if not kept:
        raise ValueError("No valid wall-adjacent fluid probes found for the specified airfoil.")
    return np.array(kept, dtype=np.intp)


def airfoil_wake_probes(
    nx: int,
    ny: int,
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams | None,
    mask: NDArray[np.uint8],
    *,
    x_offsets: Sequence[float] = _DEFAULT_WAKE_X_OFFSETS,
    y_offsets: Sequence[float] = _DEFAULT_WAKE_Y_OFFSETS,
    margin: int = 1,
    x_max: int | None = None,
) -> NDArray[np.intp]:
    """Generate standardized shear-layer and near-wake fluid probes around a 2D airfoil.

    Offsets are measured in chord units relative to the quarter-chord pivot ``(x_pivot, y_pivot)``.
    For negative angles of attack, ``y_offsets`` are mirrored across the pivot so probes continue
    to cover the suction-side separation zone.
    """
    resolved, x_hi, y_hi = _validate_airfoil_probe_args(
        nx, ny, chord, x_pivot, y_pivot, params, mask, margin, x_max
    )
    x_offs = [float(v) for v in x_offsets]
    y_offs = [float(v) for v in y_offsets]
    if not x_offs or not y_offs:
        raise ValueError("x_offsets and y_offsets must be non-empty sequences.")
    if any(not np.isfinite(v) for v in x_offs) or any(not np.isfinite(v) for v in y_offs):
        raise ValueError("x_offsets and y_offsets must contain finite values.")

    y_sign = -1.0 if resolved.alpha_deg < 0.0 else 1.0
    seen: set[tuple[int, int]] = set()
    kept: list[tuple[int, int]] = []
    for dx_c in x_offs:
        px = int(round(x_pivot + dx_c * chord))
        if not (margin <= px < x_hi):
            continue
        for dy_c in y_offs:
            py = int(round(y_pivot + y_sign * dy_c * chord))
            if not (margin <= py < y_hi):
                continue
            if mask[py, px] != 0:
                continue
            pt = (py, px)
            if pt not in seen:
                seen.add(pt)
                kept.append(pt)

    if not kept:
        raise ValueError("No valid fluid wake probes generated for the specified airfoil and grid.")
    return np.array(kept, dtype=np.intp)
