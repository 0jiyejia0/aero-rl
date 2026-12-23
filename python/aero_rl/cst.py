"""Zero-dependency 2D Class-Shape Transformation (CST, Kulfan 2008) airfoil & Bouzidi extractor.

Uses only Python stdlib + NumPy. Supports arbitrary Bernstein polynomial order n >= 1 with signed
lower-surface weights (enabling both thick symmetric sections and supercritical aft-loaded camber),
cosine-clustered least-squares fitting from NACA 4-digit airfoils, row-major (ny, nx) uint8 mask
generation matching `naca4_mask` pivot/AoA conventions, and 40-round vectorized bisection for
sub-grid Bouzidi wall distances q_i in (0, 1].
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rl._ffd_basis import _bernstein_basis_1d
from aero_rl.geometry import (
    AirfoilParams,
    _check_boundary_margin,
    _naca4_camber_line,
    _naca4_half_thickness,
    _validate_grid_and_margin,
)

# Default order-3 CST weights fitted to NACA 0012 (max contour residual < 3e-4).
_DEFAULT_NACA0012_UPPER: tuple[float, ...] = (0.171737, 0.156338, 0.145689, 0.141984)
_DEFAULT_NACA0012_LOWER: tuple[float, ...] = (-0.171737, -0.156338, -0.145689, -0.141984)

# Cosine-clustered interior chord grid used for fast non-self-intersection & thickness checks.
_CHECK_THETA = np.linspace(0.015, np.pi - 0.015, 199, dtype=np.float64)
_CHECK_X: NDArray[np.float64] = 0.5 * (1.0 - np.cos(_CHECK_THETA))
_CHECK_X.setflags(write=False)


@dataclass(frozen=True, slots=True)
class CSTAirfoilParams:
    """Kulfan (2008) CST airfoil parameters with signed lower-surface Bernstein weights."""

    upper_weights: tuple[float, ...] = _DEFAULT_NACA0012_UPPER
    lower_weights: tuple[float, ...] = _DEFAULT_NACA0012_LOWER
    n1: float = 0.5
    n2: float = 1.0
    te_thickness: float = 0.0
    alpha_deg: float = 0.0

    @property
    def order(self) -> int:
        return len(self.upper_weights) - 1

    @classmethod
    def from_sequences(
        cls,
        upper_weights: Sequence[float] | NDArray[np.floating],
        lower_weights: Sequence[float] | NDArray[np.floating],
        *,
        n1: float = 0.5,
        n2: float = 1.0,
        te_thickness: float = 0.0,
        alpha_deg: float = 0.0,
    ) -> CSTAirfoilParams:
        return cls(
            upper_weights=tuple(float(v) for v in upper_weights),
            lower_weights=tuple(float(v) for v in lower_weights),
            n1=float(n1),
            n2=float(n2),
            te_thickness=float(te_thickness),
            alpha_deg=float(alpha_deg),
        )

    def validate_scalars(self) -> None:
        """Validate structural shapes and scalar ranges without enforcing thickness floor."""
        if len(self.upper_weights) < 2:
            raise ValueError(
                f"CST order must be >= 1 (>= 2 weights), got {len(self.upper_weights)}."
            )
        if len(self.lower_weights) != len(self.upper_weights):
            raise ValueError(
                "upper_weights and lower_weights must have equal length, got "
                f"{len(self.upper_weights)} vs {len(self.lower_weights)}."
            )
        scalars = (
            *self.upper_weights,
            *self.lower_weights,
            self.n1,
            self.n2,
            self.te_thickness,
            self.alpha_deg,
        )
        if not all(np.isfinite(v) for v in scalars):
            raise ValueError(f"CSTAirfoilParams values must be finite, got {self}.")
        if self.n1 <= 0.0 or self.n2 <= 0.0:
            raise ValueError(f"CST class exponents must be > 0, got n1={self.n1}, n2={self.n2}.")
        if self.te_thickness < 0.0 or self.te_thickness > 0.2:
            raise ValueError(f"te_thickness must be in [0.0, 0.2], got {self.te_thickness}.")
        if abs(self.alpha_deg) > 45.0:
            raise ValueError(f"Angle of attack |alpha_deg| must be <= 45, got {self.alpha_deg}.")

    def validate(self, *, min_thickness: float = 0.0) -> None:
        """Validate scalar bounds, strict non-self-intersection, and optional thickness floor."""
        self.validate_scalars()
        surf = cst_surface_coords(_CHECK_X, self)
        if surf.min_interior_thickness < -1e-12:
            raise ValueError(
                "CST airfoil surfaces self-intersect "
                f"(min_interior_thickness={surf.min_interior_thickness:.6g} < 0)."
            )
        if surf.max_thickness < float(min_thickness):
            raise ValueError(
                f"CST max_thickness={surf.max_thickness:.4f} < min_thickness={min_thickness:.4f}."
            )


@dataclass(frozen=True, slots=True)
class CSTSurface:
    """Evaluated CST upper/lower profiles, camber, thickness, and validity diagnostics."""

    x: NDArray[np.float64]
    y_upper: NDArray[np.float64]
    y_lower: NDArray[np.float64]
    camber: NDArray[np.float64]
    thickness: NDArray[np.float64]
    max_thickness: float
    min_interior_thickness: float


def _eval_cst_surfaces(
    x_clamped: NDArray[np.float64], params: CSTAirfoilParams
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate y_upper(x) and y_lower(x) for arbitrary-shape x_clamped in [0, 1]."""
    orig_shape = x_clamped.shape
    x_flat = np.ascontiguousarray(x_clamped.ravel(), dtype=np.float64)
    c_val = (x_flat**params.n1) * ((1.0 - x_flat) ** params.n2)
    b_mat = _bernstein_basis_1d(x_flat, len(params.upper_weights))
    wu = np.asarray(params.upper_weights, dtype=np.float64)
    wl = np.asarray(params.lower_weights, dtype=np.float64)
    half_te = 0.5 * params.te_thickness * x_flat
    y_u = c_val * (b_mat @ wu) + half_te
    y_l = c_val * (b_mat @ wl) - half_te
    return y_u.reshape(orig_shape), y_l.reshape(orig_shape)


def cst_surface_coords(x: ArrayLike, params: CSTAirfoilParams) -> CSTSurface:
    """Evaluate CST upper/lower profiles, camber, and thickness diagnostics on x in [0, 1]."""
    params.validate_scalars()
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1 or x_arr.size == 0 or not np.all(np.isfinite(x_arr)):
        raise ValueError("x must be a non-empty finite 1D array in [0, 1].")
    if float(x_arr.min()) < -1e-12 or float(x_arr.max()) > 1.0 + 1e-12:
        raise ValueError("x coordinates must lie in [0, 1].")
    x_c = np.clip(x_arr, 0.0, 1.0)
    y_u, y_l = _eval_cst_surfaces(x_c, params)
    camber = 0.5 * (y_u + y_l)
    thickness = y_u - y_l
    interior = (x_c > 1e-6) & (x_c < 1.0 - 1e-6)
    min_int = float(thickness[interior].min()) if np.any(interior) else float(thickness.min())
    return CSTSurface(
        x=x_c,
        y_upper=y_u,
        y_lower=y_l,
        camber=camber,
        thickness=thickness,
        max_thickness=float(thickness.max()),
        min_interior_thickness=min_int,
    )


def fit_naca4_to_cst(
    naca: AirfoilParams,
    order: int = 3,
    *,
    n_samples: int = 200,
    n1: float = 0.5,
    n2: float = 1.0,
) -> CSTAirfoilParams:
    """Least-squares fit of a NACA 4-digit airfoil onto Kulfan CST weights (pure NumPy)."""
    naca.validate()
    if isinstance(order, bool) or not isinstance(order, int | np.integer) or int(order) < 1:
        raise ValueError(f"CST order must be an integer >= 1, got {order!r}.")
    if n_samples < int(order) + 4:
        raise ValueError(f"n_samples must be >= order + 4, got {n_samples}.")

    k_pts = np.arange(n_samples, dtype=np.float64)
    # Cosine-clustered interior points resolve leading-edge curvature and trailing-edge closure.
    x = 0.5 * (1.0 - np.cos(np.pi * (k_pts + 0.5) / float(n_samples)))
    y_t = _naca4_half_thickness(x, naca.t)
    y_c = _naca4_camber_line(x, naca.m, naca.p)
    y_u_tgt = y_c + y_t
    y_l_tgt = y_c - y_t

    c_val = (x**n1) * ((1.0 - x) ** n2)
    design = c_val[:, None] * _bernstein_basis_1d(x, int(order) + 1)
    wu, _, _, _ = np.linalg.lstsq(design, y_u_tgt, rcond=None)
    wl, _, _, _ = np.linalg.lstsq(design, y_l_tgt, rcond=None)
    if naca.m == 0.0:
        # Enforce exact bit-level symmetry for symmetric NACA 00xx airfoils.
        w_sym = 0.5 * (wu - wl)
        wu, wl = w_sym, -w_sym

    return CSTAirfoilParams.from_sequences(
        wu, wl, n1=n1, n2=n2, te_thickness=0.0, alpha_deg=naca.alpha_deg
    )


def _cst_inside(
    x_bar: NDArray[np.float64], y_bar: NDArray[np.float64], params: CSTAirfoilParams
) -> NDArray[np.bool_]:
    """Exact CST airfoil interior predicate matching cst_airfoil_mask."""
    in_x = (x_bar >= 0.0) & (x_bar <= 1.0)
    out = np.zeros(x_bar.shape, dtype=bool)
    if not np.any(in_x):
        return out
    y_u, y_l = _eval_cst_surfaces(x_bar[in_x], params)
    yb = y_bar[in_x]
    out[in_x] = (yb >= y_l) & (yb <= y_u)
    return out


def cst_airfoil_mask(
    nx: int,
    ny: int,
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: CSTAirfoilParams | None = None,
    margin: int = 2,
) -> NDArray[np.uint8]:
    """Generate a C-contiguous (ny, nx) uint8 obstacle mask for a 2D CST airfoil.

    Uses the exact same quarter-chord pivot (x_pivot, y_pivot) and +alpha_deg nose-up rotation
    convention as `naca4_mask`.
    """
    _validate_grid_and_margin(nx, ny, margin)
    if not np.isfinite(chord) or chord <= 0.0:
        raise ValueError(f"Chord must be finite and > 0, got {chord}.")
    if not (np.isfinite(x_pivot) and np.isfinite(y_pivot)):
        raise ValueError(f"Pivot coordinates must be finite, got ({x_pivot}, {y_pivot}).")
    params = CSTAirfoilParams() if params is None else params
    params.validate()

    x = np.arange(nx, dtype=np.float64)[None, :]
    y = np.arange(ny, dtype=np.float64)[:, None]
    dx = x - float(x_pivot)
    dy = y - float(y_pivot)

    alpha = np.deg2rad(params.alpha_deg)
    cos_a = float(np.cos(alpha))
    sin_a = float(np.sin(alpha))
    x_bar = (0.25 * float(chord) + dx * cos_a - dy * sin_a) / float(chord)
    y_bar = (dx * sin_a + dy * cos_a) / float(chord)

    inside = _cst_inside(x_bar, y_bar, params)
    mask = np.ascontiguousarray(inside, dtype=np.uint8)
    _check_boundary_margin(mask, margin)
    return mask


def cst_curved_links(
    mask: NDArray[np.uint8],
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: CSTAirfoilParams | None = None,
    *,
    q_min: float = 1e-3,
    default_q: float = 0.5,
    periodic: bool = False,
) -> tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]]:
    """Compute sub-grid Bouzidi wall distances q for a 2D CST airfoil via 40-step bisection."""
    from aero_rl.curved_boundary import (
        _CX2,
        _CY2,
        _find_fluid_to_solid_links_2d,
        _validate_q_params,
    )

    _validate_q_params(q_min, default_q)
    if not np.isfinite(chord) or chord <= 0.0:
        raise ValueError(f"Chord must be finite and > 0, got {chord}.")
    if not (np.isfinite(x_pivot) and np.isfinite(y_pivot)):
        raise ValueError(f"Pivot coordinates must be finite, got ({x_pivot}, {y_pivot}).")
    params = CSTAirfoilParams() if params is None else params
    params.validate()

    coords, dirs = _find_fluid_to_solid_links_2d(mask, periodic=periodic)
    if coords.shape[0] == 0:
        return coords, dirs, np.empty(0, dtype=np.float32)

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

    in0 = _cst_inside(x_bar0, y_bar0, params)
    in1 = _cst_inside(x_bar0 + dx_bar, y_bar0 + dy_bar, params)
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
            in_mid = _cst_inside(xb0 + mid * dxb, yb0 + mid * dyb, params)
            hi = np.where(in_mid, mid, hi)
            lo = np.where(in_mid, lo, mid)
        q_out[bracketed] = np.clip(0.5 * (lo + hi), q_min, 1.0)

    return coords, dirs, np.ascontiguousarray(q_out, dtype=np.float32)


__all__ = [
    "CSTAirfoilParams",
    "CSTSurface",
    "cst_airfoil_mask",
    "cst_curved_links",
    "cst_surface_coords",
    "fit_naca4_to_cst",
]
