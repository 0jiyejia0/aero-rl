"""Internal actuation geometry and force-statistics helpers for AFC environments."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from aero_rl._core import ForceStats

JetProfile = Literal["cosine", "uniform"]


@dataclass(frozen=True, slots=True)
class SyntheticJetSpec:
    """Precomputed mirror-symmetric +-90 deg synthetic-jet cells and unit velocities."""

    top_coords: NDArray[np.intp]
    bot_coords: NDArray[np.intp]
    flat_indices: NDArray[np.int64]
    ux_unit: NDArray[np.float32]
    uy_unit: NDArray[np.float32]


def build_znmf_cylinder_jets(
    mask: NDArray[np.uint8],
    cx: float,
    cy: float,
    half_angle_deg: float,
    v_jet_max: float,
    jet_profile: JetProfile,
) -> SyntheticJetSpec:
    """Identify mirror-symmetric +-90 deg surface jet cells and unit-action ZNMF velocities."""
    ny, nx = mask.shape
    solid = mask != 0
    fluid = ~solid
    has_fluid_nb = (
        fluid[:-2, :-2] | fluid[:-2, 1:-1] | fluid[:-2, 2:]
        | fluid[1:-1, :-2] | fluid[1:-1, 2:]
        | fluid[2:, :-2] | fluid[2:, 1:-1] | fluid[2:, 2:]
    )
    surface = np.zeros_like(solid)
    surface[1:-1, 1:-1] = solid[1:-1, 1:-1] & has_fluid_nb

    ys, xs = np.nonzero(surface)
    theta = np.arctan2(ys.astype(np.float64) - cy, xs.astype(np.float64) - cx)
    half_rad = np.deg2rad(half_angle_deg)
    tol = 1e-9

    top_sel = np.abs(theta - 0.5 * np.pi) <= (half_rad + tol)
    bot_sel = np.abs(theta + 0.5 * np.pi) <= (half_rad + tol)
    top_ys, top_xs, top_theta = ys[top_sel], xs[top_sel], theta[top_sel]
    bot_ys, bot_xs = ys[bot_sel], xs[bot_sel]

    top_order = np.lexsort((top_ys, top_xs))
    bot_order = np.lexsort(((ny - 1) - bot_ys, bot_xs))
    top_ys, top_xs, top_theta = top_ys[top_order], top_xs[top_order], top_theta[top_order]
    bot_ys, bot_xs = bot_ys[bot_order], bot_xs[bot_order]

    if top_ys.size == 0:
        raise ValueError("No surface jet cells found; increase diameter or jet_half_angle_deg.")
    if (
        top_ys.size != bot_ys.size
        or not np.array_equal(top_xs, bot_xs)
        or not np.array_equal(bot_ys, (ny - 1) - top_ys)
    ):
        raise ValueError("Top and bottom +-90 deg jet cells must be exact vertical mirrors.")

    dtheta = np.abs(top_theta - 0.5 * np.pi)
    weights = (
        np.cos(0.5 * np.pi * np.clip(dtheta / half_rad, 0.0, 1.0))
        if jet_profile == "cosine"
        else np.ones_like(dtheta)
    )
    speed = v_jet_max * weights
    # Top cell blows outward (+n_top); mirror bottom cell sucks inward (-n_bot = (-cos, +sin)).
    # Mirror link pairs satisfy c_i . u_top + c_i' . u_bot == 0 identically (exact discrete ZNMF).
    ux_top = (speed * np.cos(top_theta)).astype(np.float32)
    uy_top = (speed * np.sin(top_theta)).astype(np.float32)
    ux_bot = (-ux_top).astype(np.float32)
    uy_bot = uy_top.copy()

    return SyntheticJetSpec(
        top_coords=np.column_stack((top_ys, top_xs)).astype(np.intp),
        bot_coords=np.column_stack((bot_ys, bot_xs)).astype(np.intp),
        flat_indices=np.concatenate((top_ys * nx + top_xs, bot_ys * nx + bot_xs)).astype(np.int64),
        ux_unit=np.concatenate((ux_top, ux_bot)),
        uy_unit=np.concatenate((uy_top, uy_bot)),
    )


def merge_force_stats(chunks: list[ForceStats]) -> tuple[float, float, float]:
    """Exactly combine per-chunk ForceStats via parallel variance merging."""
    total_n = sum(c.sample_count for c in chunks)
    if total_n == 0:
        return 0.0, 0.0, 0.0
    fx_mean = sum(c.sample_count * c.fx_mean for c in chunks) / total_n
    fy_mean = sum(c.sample_count * c.fy_mean for c in chunks) / total_n
    fy_var = (
        sum(
            c.sample_count * (c.fy_rms * c.fy_rms + (c.fy_mean - fy_mean) ** 2)
            for c in chunks
        )
        / total_n
    )
    return float(fx_mean), float(fy_mean), float(np.sqrt(max(0.0, fy_var)))
