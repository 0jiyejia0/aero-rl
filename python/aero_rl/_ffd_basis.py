"""1D Bernstein & Clamped Uniform B-Spline FFD basis evaluators and validation helpers.

Pure Python stdlib + NumPy (zero external dependencies). Shared by `ffd_3d.py` and `cst.py`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

FFDBasis = Literal["bernstein", "bspline"]

_AXIS_MAP: dict[int | str, int] = {0: 0, 1: 1, 2: 2, "x": 0, "y": 1, "z": 2}
_AXIS_LABELS: tuple[str, str, str] = ("x", "y", "z")


def _bernstein_basis_1d(t: NDArray[np.float64], n_cp: int) -> NDArray[np.float64]:
    """Evaluate all n_cp 1D Bernstein polynomials of degree (n_cp - 1) at points t in [0, 1]."""
    deg = n_cp - 1
    out = np.empty((t.shape[0], n_cp), dtype=np.float64)
    one_m_t = 1.0 - t
    for i in range(n_cp):
        out[:, i] = float(math.comb(deg, i)) * (t**i) * (one_m_t ** (deg - i))
    return out


def bspline_knots_clamped(n_cp: int, degree: int) -> NDArray[np.float64]:
    """Build clamped uniform knot vector of length (n_cp + degree + 1) on [0, 1]."""
    if n_cp < 2:
        raise ValueError(f"n_cp must be >= 2, got {n_cp}.")
    if degree < 1 or degree > n_cp - 1:
        raise ValueError(
            f"B-spline degree must satisfy 1 <= degree <= n_cp - 1 ({n_cp - 1}), got {degree}."
        )
    n_spans = n_cp - degree
    interior = (
        np.arange(1, n_spans, dtype=np.float64) / float(n_spans)
        if n_spans > 1
        else np.empty(0, dtype=np.float64)
    )
    knots = np.concatenate(
        [
            np.zeros(degree + 1, dtype=np.float64),
            interior,
            np.ones(degree + 1, dtype=np.float64),
        ]
    )
    knots.setflags(write=False)
    return knots


def _bspline_basis_1d(t: NDArray[np.float64], n_cp: int, degree: int) -> NDArray[np.float64]:
    """Evaluate all n_cp Clamped Uniform B-spline basis functions via Cox-de Boor recursion.

    Guarantees partition of unity on [0, 1], exact right-endpoint interpolation N_{n-1,p}(1) = 1,
    strict IEEE-zero local support outside [u_i, u_{i+p+1}], and exact reduction to Bernstein
    polynomials when degree == n_cp - 1.
    """
    m = int(t.shape[0])
    if m == 0:
        return np.empty((0, n_cp), dtype=np.float64)
    knots = bspline_knots_clamped(n_cp, degree)
    width = n_cp + degree
    basis = np.zeros((m, width), dtype=np.float64)

    # Degree-0 indicator functions; include t == 1.0 on the final non-degenerate span i = n_cp - 1.
    for i in range(width):
        u0 = float(knots[i])
        u1 = float(knots[i + 1])
        if u1 > u0:
            if i == n_cp - 1:
                basis[:, i] = ((t >= u0) & (t <= u1)).astype(np.float64)
            else:
                basis[:, i] = ((t >= u0) & (t < u1)).astype(np.float64)

    # Vectorized Cox-de Boor elevation from r = 1 .. degree with 0/0 = 0 convention.
    for r in range(1, degree + 1):
        next_w = width - r
        nxt = np.zeros((m, next_w), dtype=np.float64)
        for i in range(next_w):
            d1 = float(knots[i + r] - knots[i])
            if d1 > 0.0:
                nxt[:, i] += ((t - float(knots[i])) / d1) * basis[:, i]
            d2 = float(knots[i + r + 1] - knots[i + 1])
            if d2 > 0.0:
                nxt[:, i] += ((float(knots[i + r + 1]) - t) / d2) * basis[:, i + 1]
        basis = nxt
    return basis


def resolve_basis_and_degrees(
    n_cp: tuple[int, int, int],
    basis: str,
    degree: int | tuple[int, int, int] | None,
) -> tuple[FFDBasis, tuple[int, int, int]]:
    """Validate FFD basis name and resolve per-axis polynomial degrees."""
    if basis not in ("bernstein", "bspline"):
        raise ValueError(f"Unknown FFD basis {basis!r}; expected 'bernstein' or 'bspline'.")

    max_deg = (n_cp[0] - 1, n_cp[1] - 1, n_cp[2] - 1)
    if basis == "bernstein":
        if degree is not None:
            deg_t = _normalize_degree_tuple(degree)
            if deg_t != max_deg:
                raise ValueError(
                    f"Bernstein basis has fixed degree n_cp - 1 = {max_deg}, got {deg_t}."
                )
        return "bernstein", max_deg

    if degree is None:
        deg_t = (min(3, max_deg[0]), min(3, max_deg[1]), min(3, max_deg[2]))
    else:
        deg_t = _normalize_degree_tuple(degree)

    for ax, (d_val, lim) in enumerate(zip(deg_t, max_deg, strict=True)):
        if d_val < 1 or d_val > lim:
            raise ValueError(
                f"B-spline degree on axis {_AXIS_LABELS[ax]} must be in [1, {lim}], got {d_val}."
            )
    return "bspline", deg_t


def _normalize_degree_tuple(degree: int | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(degree, bool):
        raise ValueError(f"degree cannot be bool, got {degree!r}.")
    if isinstance(degree, int | np.integer):
        d = int(degree)
        return (d, d, d)
    if len(degree) != 3 or any(
        isinstance(v, bool) or not isinstance(v, int | np.integer) for v in degree
    ):
        raise ValueError(f"degree must be an int or 3-tuple of ints, got {degree!r}.")
    return (int(degree[0]), int(degree[1]), int(degree[2]))


def eval_ffd_basis_1d(
    t: NDArray[np.float64], n_cp: int, basis: FFDBasis, degree: int
) -> NDArray[np.float64]:
    """Dispatch 1D basis evaluation to Bernstein or Clamped Uniform B-spline."""
    if basis == "bernstein":
        return _bernstein_basis_1d(t, n_cp)
    return _bspline_basis_1d(t, n_cp, degree)


def as_vec3(values: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-element vector, got {values!r}.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def normalize_fixed_indices(indices: Sequence[int], limit: int, name: str) -> set[int]:
    resolved: set[int] = set()
    for raw in indices:
        if isinstance(raw, bool) or not isinstance(raw, int | np.integer):
            raise ValueError(f"{name} indices must be integers, got {raw!r}.")
        idx = int(raw)
        if idx < -limit or idx >= limit:
            raise ValueError(f"{name} index {idx} out of range for size {limit}.")
        resolved.add(idx if idx >= 0 else idx + limit)
    return resolved


def normalize_active_axes(axes: Sequence[int | str]) -> tuple[int, ...]:
    out: list[int] = []
    for raw in axes:
        key = raw.lower() if isinstance(raw, str) else raw
        if key not in _AXIS_MAP:
            raise ValueError(f"Invalid active axis {raw!r}; expected 0/1/2 or 'x'/'y'/'z'.")
        ax = _AXIS_MAP[key]
        if ax not in out:
            out.append(ax)
    if not out:
        raise ValueError("active_axes must contain at least one axis.")
    return tuple(out)
