"""Vectorized 3D obstacle geometry generators returning C-contiguous (nz, ny, nx) uint8 masks."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MIN_WING_CAMBER: float = 0.0
MAX_WING_CAMBER: float = 0.08
WING_CAMBER_POS: float = 0.40
MAX_WING_ALPHA_DEG: float = 15.0
MAX_WING_TWIST_DEG: float = 10.0
MIN_TAPER_RATIO: float = 0.50
MAX_TAPER_RATIO: float = 1.00
MIN_WING_THICKNESS: float = 0.10
DEFAULT_WING_THICKNESS: float = 0.16


@dataclass(frozen=True, slots=True)
class Wing3DParams:
    """Parameters for a symmetric 3D finite-span NACA wing with linear twist and taper."""

    m: float = 0.0  # Maximum camber ratio (fraction of local chord; p fixed at 0.4)
    alpha_deg: float = 0.0  # Root angle of attack in degrees (+ pitches LE up toward +y)
    twist_deg: float = 0.0  # Root-to-tip linear twist/washout (alpha_tip = alpha + twist)
    taper_ratio: float = 1.0  # Tip-to-root chord ratio lambda = c_tip / c_root

    def validate(self) -> None:
        """Validate finite physical bounds, guarding against thin/broken wingtip voxels."""
        values = (self.m, self.alpha_deg, self.twist_deg, self.taper_ratio)
        if not all(np.isfinite(v) for v in values):
            raise ValueError(f"Wing3DParams values must be finite, got {self}.")
        if not (0.0 <= self.m <= 0.2):
            raise ValueError(f"Maximum camber m must be in [0.0, 0.2], got {self.m}.")
        if abs(self.alpha_deg) > 35.0:
            raise ValueError(f"|alpha_deg| must be <= 35.0, got {self.alpha_deg}.")
        if abs(self.twist_deg) > 25.0:
            raise ValueError(f"|twist_deg| must be <= 25.0, got {self.twist_deg}.")
        if not (MIN_TAPER_RATIO <= self.taper_ratio <= MAX_TAPER_RATIO):
            raise ValueError(
                f"taper_ratio must be in [{MIN_TAPER_RATIO}, {MAX_TAPER_RATIO}], "
                f"got {self.taper_ratio}."
            )


def _validate_grid_and_margin_3d(nx: int, ny: int, nz: int, margin: int) -> None:
    if nx < 4 or ny < 4 or nz < 4:
        raise ValueError(
            f"3D grid dimensions must satisfy nx, ny, nz >= 4, got ({nx}, {ny}, {nz})."
        )
    if margin < 0 or 2 * margin >= min(nx, ny, nz):
        raise ValueError(f"Invalid 3D boundary margin {margin} for grid ({nx}, {ny}, {nz}).")


def _check_boundary_margin_3d(mask: NDArray[np.uint8], margin: int) -> None:
    if not mask.any():
        raise ValueError("Generated 3D obstacle mask is empty; increase dimensions or scale.")
    if margin == 0:
        return
    touches_border = (
        mask[:margin, :, :].any()
        or mask[-margin:, :, :].any()
        or mask[:, :margin, :].any()
        or mask[:, -margin:, :].any()
        or mask[:, :, :margin].any()
        or mask[:, :, -margin:].any()
    )
    if touches_border:
        raise ValueError(
            f"3D obstacle violates outer domain safety margin ({margin} cells from all 6 faces)."
        )


def _naca4_profile(
    x_clamped: NDArray[np.float64], m: float, p: float, t: float
) -> tuple[NDArray[np.float64] | float, NDArray[np.float64]]:
    y_t = (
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
    if m == 0.0:
        return 0.0, y_t
    front = (m / (p * p)) * (2.0 * p * x_clamped - x_clamped * x_clamped)
    rear = (m / ((1.0 - p) ** 2)) * (
        (1.0 - 2.0 * p) + 2.0 * p * x_clamped - x_clamped * x_clamped
    )
    return np.where(x_clamped < p, front, rear), y_t


def sphere_mask(
    nx: int,
    ny: int,
    nz: int,
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    margin: int = 2,
) -> NDArray[np.uint8]:
    """Generate a C-contiguous (nz, ny, nx) uint8 obstacle mask for a 3D sphere."""
    _validate_grid_and_margin_3d(nx, ny, nz, margin)
    vals = (cx, cy, cz, radius)
    if not all(np.isfinite(v) for v in vals) or radius <= 0.0:
        raise ValueError(f"Sphere parameters must be finite with radius > 0, got r={radius}.")

    z = np.arange(nz, dtype=np.float64)[:, None, None]
    y = np.arange(ny, dtype=np.float64)[None, :, None]
    x = np.arange(nx, dtype=np.float64)[None, None, :]
    inside = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= radius * radius
    mask = np.ascontiguousarray(inside, dtype=np.uint8)
    _check_boundary_margin_3d(mask, margin)
    return mask


def _validate_wing_inputs(
    mean_chord: float,
    span: float,
    x_pivot: float,
    y_pivot: float,
    z_center: float,
    thickness: float,
    sweep_deg: float,
) -> None:
    vals = (mean_chord, span, x_pivot, y_pivot, z_center, thickness, sweep_deg)
    if not all(np.isfinite(v) for v in vals):
        raise ValueError("All wing geometric inputs must be finite.")
    if mean_chord <= 0.0 or span <= 0.0:
        raise ValueError(f"mean_chord and span must be > 0, got ({mean_chord}, {span}).")
    if not (MIN_WING_THICKNESS <= thickness <= 0.40):
        raise ValueError(
            f"Relative thickness must be in [{MIN_WING_THICKNESS}, 0.40], got {thickness}."
        )
    if abs(sweep_deg) > 45.0:
        raise ValueError(f"|sweep_deg| must be <= 45.0, got {sweep_deg}.")


def _eval_wing_stations(
    nx: int,
    ny: int,
    chord_z: NDArray[np.float64],
    x_qc_z: NDArray[np.float64],
    alpha_z: NDArray[np.float64],
    y_pivot: float,
    camber: float,
    thickness: float,
) -> NDArray[np.bool_]:
    cos_a = np.cos(alpha_z)[:, None, None]
    sin_a = np.sin(alpha_z)[:, None, None]
    x = np.arange(nx, dtype=np.float64)[None, None, :]
    y = np.arange(ny, dtype=np.float64)[None, :, None]
    dx = x - x_qc_z[:, None, None]
    dy = y - y_pivot
    c3 = chord_z[:, None, None]

    # Inverse rotation mapping world (dx, dy) into wing-local chord coordinates (x_bar, y_bar).
    x_bar = (0.25 * c3 + dx * cos_a - dy * sin_a) / c3
    y_bar = (dx * sin_a + dy * cos_a) / c3
    y_c, y_t = _naca4_profile(np.clip(x_bar, 0.0, 1.0), camber, WING_CAMBER_POS, thickness)
    return (x_bar >= 0.0) & (x_bar <= 1.0) & (np.abs(y_bar - y_c) <= y_t)


def wing3d_mask(
    nx: int,
    ny: int,
    nz: int,
    mean_chord: float,
    span: float,
    x_pivot: float,
    y_pivot: float,
    params: Wing3DParams | None = None,
    *,
    z_center: float | None = None,
    thickness: float = DEFAULT_WING_THICKNESS,
    sweep_deg: float = 0.0,
    margin: int = 2,
) -> tuple[NDArray[np.uint8], float]:
    """Generate a C-contiguous (nz, ny, nx) uint8 mask and exact planform area for a 3D wing.

    Uses constant-area taper parameterization: c_root = 2 * mean_chord / (1 + lambda),
    c_tip = lambda * c_root, keeping nominal planform area S_ref = span * mean_chord invariant
    so RL policies cannot exploit area shrinkage to artificially lower drag.
    """
    _validate_grid_and_margin_3d(nx, ny, nz, margin)
    zc = 0.5 * (nz - 1) if z_center is None else float(z_center)
    _validate_wing_inputs(mean_chord, span, x_pivot, y_pivot, zc, thickness, sweep_deg)
    p = Wing3DParams() if params is None else params
    p.validate()

    half_span = 0.5 * span
    abs_dz = np.abs(np.arange(nz, dtype=np.float64) - zc)
    z_idx = np.nonzero(abs_dz <= half_span)[0]
    if z_idx.size == 0:
        raise ValueError("Wing span covers zero grid planes; increase span or center z_center.")

    # Normalized span coordinate s in [0, 1] is strictly even around z_center -> z-symmetric mask.
    s = abs_dz[z_idx] / half_span
    c_root = (2.0 * mean_chord) / (1.0 + p.taper_ratio)
    chord_z = c_root * (1.0 - (1.0 - p.taper_ratio) * s)
    x_qc_z = x_pivot + abs_dz[z_idx] * float(np.tan(np.deg2rad(sweep_deg)))
    alpha_z = np.deg2rad(p.alpha_deg + p.twist_deg * s)

    inside = _eval_wing_stations(nx, ny, chord_z, x_qc_z, alpha_z, y_pivot, p.m, thickness)
    if not (inside[0].any() and inside[-1].any()):
        raise ValueError("Wingtip voxels detached/empty; increase mean_chord or thickness.")

    mask = np.zeros((nz, ny, nx), dtype=np.uint8)
    mask[z_idx] = inside.astype(np.uint8)
    _check_boundary_margin_3d(mask, margin)
    return mask, float(np.sum(chord_z))
