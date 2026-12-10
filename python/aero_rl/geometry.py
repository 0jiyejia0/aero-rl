"""Vectorized 2D obstacle geometry generators returning row-major (ny, nx) uint8 masks."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MIN_THICKNESS: float = 0.08
MAX_THICKNESS: float = 0.24
MIN_CAMBER: float = 0.0
MAX_CAMBER: float = 0.08
MIN_CAMBER_POS: float = 0.20
MAX_CAMBER_POS: float = 0.60
MAX_ALPHA_DEG: float = 15.0

MIN_SPLITTER_GAP: float = 0.15
MAX_SPLITTER_GAP: float = 2.50
MIN_SPLITTER_LENGTH: float = 0.50
MAX_SPLITTER_LENGTH: float = 3.00
MAX_SPLITTER_ANGLE_DEG: float = 15.0


@dataclass(frozen=True, slots=True)
class AirfoilParams:
    """Parameters defining a NACA 4-digit airfoil and its angle of attack."""

    m: float = 0.0  # Maximum camber ratio (fraction of chord)
    p: float = 0.4  # Chordwise location of maximum camber
    t: float = 0.12  # Maximum thickness ratio (fraction of chord; NACA 0012 default)
    alpha_deg: float = 0.0  # Angle of attack in degrees (+ pitches nose up toward +y)

    def validate(self) -> None:
        """Validate physical parameter ranges, enforcing minimum thickness safety floor."""
        values = (self.m, self.p, self.t, self.alpha_deg)
        if not all(np.isfinite(v) for v in values):
            raise ValueError(f"AirfoilParams values must be finite, got {self}.")
        if self.t < MIN_THICKNESS or self.t > 0.5:
            raise ValueError(
                f"Relative thickness t must be in [{MIN_THICKNESS}, 0.5], got {self.t}."
            )
        if self.m < 0.0 or self.m > 0.2:
            raise ValueError(f"Maximum camber m must be in [0.0, 0.2], got {self.m}.")
        if self.m > 0.0 and not (0.05 <= self.p <= 0.95):
            raise ValueError(
                f"Camber position p must be in [0.05, 0.95] when m > 0, got {self.p}."
            )
        if abs(self.alpha_deg) > 45.0:
            raise ValueError(f"Angle of attack |alpha_deg| must be <= 45, got {self.alpha_deg}.")


def _validate_grid_and_margin(nx: int, ny: int, margin: int) -> None:
    if nx < 4 or ny < 4:
        raise ValueError(f"Grid dimensions must satisfy nx >= 4 and ny >= 4, got ({nx}, {ny}).")
    if margin < 0 or 2 * margin >= min(nx, ny):
        raise ValueError(f"Invalid boundary margin {margin} for grid ({nx}, {ny}).")


def _check_boundary_margin(mask: NDArray[np.uint8], margin: int) -> None:
    if not mask.any():
        raise ValueError("Generated obstacle mask is empty; increase chord or radius.")
    if margin == 0:
        return
    touches_border = (
        mask[:margin, :].any()
        or mask[-margin:, :].any()
        or mask[:, :margin].any()
        or mask[:, -margin:].any()
    )
    if touches_border:
        raise ValueError(
            f"Obstacle violates outer domain safety margin ({margin} cells from border)."
        )


def _naca4_camber_line(
    x_clamped: NDArray[np.float64], m: float, p: float
) -> NDArray[np.float64] | float:
    if m == 0.0:
        return 0.0
    front = (m / (p * p)) * (2.0 * p * x_clamped - x_clamped * x_clamped)
    rear = (m / ((1.0 - p) ** 2)) * (
        (1.0 - 2.0 * p) + 2.0 * p * x_clamped - x_clamped * x_clamped
    )
    return np.where(x_clamped < p, front, rear)


def _naca4_half_thickness(x_clamped: NDArray[np.float64], t: float) -> NDArray[np.float64]:
    # Standard NACA 4-digit half-thickness with closed trailing-edge coefficient (-0.1036).
    return (
        5.0
        * t
        * (
            0.2969 * np.sqrt(x_clamped)
            - 0.1260 * x_clamped
            - 0.3516 * x_clamped**2
            + 0.2843 * x_clamped**3
            - 0.1036 * x_clamped**4
        )
    )


def naca4_mask(
    nx: int,
    ny: int,
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams | None = None,
    margin: int = 2,
) -> NDArray[np.uint8]:
    """Generate a C-contiguous (ny, nx) uint8 obstacle mask for a NACA 4-digit airfoil.

    The airfoil is pivoted around its quarter-chord point (x_pivot, y_pivot).
    Positive alpha_deg pitches the leading edge upward (+y) for positive lift in +x flow.
    """
    _validate_grid_and_margin(nx, ny, margin)
    if not np.isfinite(chord) or chord <= 0.0:
        raise ValueError(f"Chord must be finite and > 0, got {chord}.")
    params = AirfoilParams() if params is None else params
    params.validate()

    x = np.arange(nx, dtype=np.float64)[None, :]
    y = np.arange(ny, dtype=np.float64)[:, None]
    dx = x - x_pivot
    dy = y - y_pivot

    # Inverse rotation mapping world (dx, dy) into airfoil-local chord coordinates (x_bar, y_bar).
    alpha = np.deg2rad(params.alpha_deg)
    cos_a = float(np.cos(alpha))
    sin_a = float(np.sin(alpha))
    x_bar = (0.25 * chord + dx * cos_a - dy * sin_a) / chord
    y_bar = (dx * sin_a + dy * cos_a) / chord

    x_clamped = np.clip(x_bar, 0.0, 1.0)
    y_t = _naca4_half_thickness(x_clamped, params.t)
    y_c = _naca4_camber_line(x_clamped, params.m, params.p)

    inside = (x_bar >= 0.0) & (x_bar <= 1.0) & (np.abs(y_bar - y_c) <= y_t)
    mask = np.ascontiguousarray(inside, dtype=np.uint8)
    _check_boundary_margin(mask, margin)
    return mask


def cylinder_mask(
    nx: int,
    ny: int,
    cx: float,
    cy: float,
    radius: float,
    margin: int = 2,
) -> NDArray[np.uint8]:
    """Generate a C-contiguous (ny, nx) uint8 obstacle mask for a 2D circular cylinder."""
    _validate_grid_and_margin(nx, ny, margin)
    if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(radius)) or radius <= 0.0:
        raise ValueError(f"Cylinder parameters must be finite with radius > 0, got r={radius}.")

    x = np.arange(nx, dtype=np.float64)[None, :]
    y = np.arange(ny, dtype=np.float64)[:, None]
    inside = (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius
    mask = np.ascontiguousarray(inside, dtype=np.uint8)
    _check_boundary_margin(mask, margin)
    return mask


@dataclass(frozen=True, slots=True)
class SplitterParams:
    """Parameters for a detached downstream splitter plate behind a circular cylinder."""

    gap_ratio: float = 0.5  # Gap from cylinder trailing edge to plate leading edge (units of D)
    length_ratio: float = 1.5  # Splitter plate length (units of D)
    angle_deg: float = 0.0  # Plate tail tilt angle around its leading edge (+ tilts tail toward +y)

    def validate(self) -> None:
        """Validate physical parameter ranges, preventing overlap with the main cylinder."""
        values = (self.gap_ratio, self.length_ratio, self.angle_deg)
        if not all(np.isfinite(v) for v in values):
            raise ValueError(f"SplitterParams values must be finite, got {self}.")
        if not (MIN_SPLITTER_GAP <= self.gap_ratio <= MAX_SPLITTER_GAP):
            raise ValueError(
                f"gap_ratio must be in [{MIN_SPLITTER_GAP}, {MAX_SPLITTER_GAP}], "
                f"got {self.gap_ratio}."
            )
        if not (MIN_SPLITTER_LENGTH <= self.length_ratio <= MAX_SPLITTER_LENGTH):
            raise ValueError(
                f"length_ratio must be in [{MIN_SPLITTER_LENGTH}, {MAX_SPLITTER_LENGTH}], "
                f"got {self.length_ratio}."
            )
        if abs(self.angle_deg) > MAX_SPLITTER_ANGLE_DEG:
            raise ValueError(
                f"|angle_deg| must be <= {MAX_SPLITTER_ANGLE_DEG}, got {self.angle_deg}."
            )


def cylinder_splitter_mask(
    nx: int,
    ny: int,
    cx: float,
    cy: float,
    diameter: float,
    params: SplitterParams | None = None,
    plate_thickness: float | None = None,
    margin: int = 2,
) -> NDArray[np.uint8]:
    """Generate a C-contiguous (ny, nx) uint8 mask: main cylinder + downstream splitter plate.

    Guarantees zero overlap between the main cylinder and splitter plate as well as an
    outer boundary safety margin of at least `margin` lattice cells.
    """
    _validate_grid_and_margin(nx, ny, margin)
    if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(diameter)) or diameter <= 0.0:
        raise ValueError(f"Cylinder parameters must be finite with diameter > 0, got {diameter}.")
    params = SplitterParams() if params is None else params
    params.validate()

    radius = 0.5 * diameter
    raw_t = max(2, round(0.10 * diameter)) if plate_thickness is None else plate_thickness
    thickness = float(raw_t)
    if not np.isfinite(thickness) or thickness < 1.0:
        raise ValueError(f"plate_thickness must be finite and >= 1.0, got {thickness}.")

    x = np.arange(nx, dtype=np.float64)[None, :]
    y = np.arange(ny, dtype=np.float64)[:, None]
    cyl = (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius

    # Transform grid coordinates into plate-local frame pivoted at its leading edge (x_le, cy).
    dx = x - (cx + radius + params.gap_ratio * diameter)
    dy = y - cy
    cos_a, sin_a = float(np.cos(np.deg2rad(params.angle_deg))), float(
        np.sin(np.deg2rad(params.angle_deg))
    )
    xi = dx * cos_a + dy * sin_a
    eta = -dx * sin_a + dy * cos_a

    plate = (xi >= 0.0) & (xi <= params.length_ratio * diameter) & (np.abs(eta) <= 0.5 * thickness)
    if (cyl & plate).any():
        raise ValueError("Splitter plate overlaps the main cylinder; increase gap_ratio.")

    mask = np.ascontiguousarray(cyl | plate, dtype=np.uint8)
    _check_boundary_margin(mask, margin)
    return mask
