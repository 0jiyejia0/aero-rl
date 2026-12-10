"""Unit tests for vectorized 2D geometry mask generators."""

import numpy as np
import pytest

from aero_rl.geometry import MIN_THICKNESS, AirfoilParams, cylinder_mask, naca4_mask


def test_naca4_mask_contract_and_symmetry() -> None:
    nx, ny = 160, 64
    mask = naca4_mask(
        nx=nx,
        ny=ny,
        chord=32.0,
        x_pivot=48.0,
        y_pivot=0.5 * (ny - 1),
        params=AirfoilParams(m=0.0, p=0.4, t=0.12, alpha_deg=0.0),
        margin=2,
    )

    assert mask.shape == (ny, nx)
    assert mask.dtype == np.uint8
    assert mask.flags.c_contiguous
    assert set(np.unique(mask).tolist()) == {0, 1}
    # Zero-camber, zero-AoA airfoil centered on (ny - 1)/2 must be bit-for-bit symmetric in y.
    assert np.array_equal(mask, mask[::-1, :])
    assert not mask[:2, :].any() and not mask[-2:, :].any()
    assert not mask[:, :2].any() and not mask[:, -2:].any()


def test_naca4_positive_alpha_and_camber_orientation() -> None:
    nx, ny = 160, 64
    x_pivot, y_pivot = 48.0, 0.5 * (ny - 1)

    pitched = naca4_mask(
        nx, ny, chord=32.0, x_pivot=x_pivot, y_pivot=y_pivot,
        params=AirfoilParams(m=0.0, p=0.4, t=0.12, alpha_deg=12.0),
    )
    ys, xs = np.nonzero(pitched)
    # Positive AoA pitches the leading edge up (+y) and trailing edge down (-y).
    assert ys[xs < x_pivot].mean() > ys[xs > x_pivot].mean()

    cambered = naca4_mask(
        nx, ny, chord=32.0, x_pivot=x_pivot, y_pivot=y_pivot,
        params=AirfoilParams(m=0.06, p=0.4, t=0.12, alpha_deg=0.0),
    )
    ys_camber, _ = np.nonzero(cambered)
    assert ys_camber.mean() > y_pivot


def test_naca4_validation_and_margin_guard() -> None:
    # Thickness below safety lower bound must be rejected to prevent line-collapse cheating.
    with pytest.raises(ValueError, match="thickness"):
        naca4_mask(160, 64, 32.0, 48.0, 31.5, params=AirfoilParams(t=MIN_THICKNESS - 0.02))

    # Violating outer domain boundary margin must raise ValueError.
    with pytest.raises(ValueError, match="margin"):
        naca4_mask(80, 32, 24.0, 6.0, 15.5, params=AirfoilParams(), margin=2)

    with pytest.raises(ValueError):
        naca4_mask(80, 32, -5.0, 24.0, 15.5)


def test_cylinder_mask_contract_and_symmetry() -> None:
    nx, ny = 120, 48
    mask = cylinder_mask(nx=nx, ny=ny, cx=30.0, cy=0.5 * (ny - 1), radius=5.0, margin=2)

    assert mask.shape == (ny, nx)
    assert mask.dtype == np.uint8
    assert mask.flags.c_contiguous
    assert np.array_equal(mask, mask[::-1, :])
    assert mask.sum() > 50

    with pytest.raises(ValueError, match="margin"):
        cylinder_mask(nx=40, ny=20, cx=3.0, cy=10.0, radius=3.0, margin=2)
