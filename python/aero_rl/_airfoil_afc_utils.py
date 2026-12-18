"""Shared DSJA actuation, validation, and aerodynamic helpers for stalled airfoil AFC envs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from aero_rl._afc_utils import JetProfile
from aero_rl._airfoil_probes import (
    airfoil_surface_probes,
    airfoil_wake_probes,
    naca4_surface_points_and_normals,
)
from aero_rl.curved_boundary import (
    _CX2,
    _CY2,
    _find_fluid_to_solid_links_2d,
    naca4_curved_links,
)
from aero_rl.geometry import AirfoilParams, _naca4_camber_line
from aero_rl.probes import ProbeField

ProbeLayout = Literal["wake", "surface"]

# Exact D2Q9 opposite-direction indices and lattice weights matching src/core/validation.hpp.
_OPP2 = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.intp)
_W2 = np.array(
    [
        4.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 36.0,
        1.0 / 36.0,
        1.0 / 36.0,
        1.0 / 36.0,
    ],
    dtype=np.float64,
)

# Probe-verified v0.7b deep-stall NACA 0015 regime defaults.
DEFAULT_STALL_NX = 320
DEFAULT_STALL_NY = 160
DEFAULT_STALL_CHORD = 48.0
DEFAULT_STALL_PARAMS = AirfoilParams(m=0.0, p=0.4, t=0.15, alpha_deg=20.0)
DEFAULT_STALL_REYNOLDS = 1500.0
DEFAULT_STALL_U_INLET = 0.08
DEFAULT_STALL_SMAGORINSKY_CS = 0.15
DEFAULT_STALL_SPONGE_WIDTH = 32
DEFAULT_STALL_SPONGE_STRENGTH = 0.5
DEFAULT_SLOT1_X_RANGE: tuple[float, float] = (0.06, 0.16)
DEFAULT_SLOT2_X_RANGE: tuple[float, float] = (0.20, 0.30)
DEFAULT_MAX_JET_SPEED_RATIO = 1.0
DEFAULT_STALL_WARMUP = 12000
DEFAULT_STALL_BASELINE_WINDOW = 2400
DEFAULT_STALL_SUBSTEPS = 60
DEFAULT_STALL_RAMP_CHUNKS = 3
DEFAULT_STALL_FORCE_STRIDE = 5
DEFAULT_STALL_MAX_STEPS = 80
DEFAULT_STALL_MAX_PHASE = 1000
DEFAULT_W_LIFT = 1.8
DEFAULT_W_DRAG = 2.8
DEFAULT_W_RMS = 0.10
DEFAULT_W_ACT = 0.05
STALL_OBS_BOUND = 20.0
STALL_DIVERGED_PENALTY = -20.0
STALL_REWARD_CLIP = 10.0


@dataclass(frozen=True, slots=True)
class DualSyntheticJetSpec:
    """Precomputed exact discrete-ZNMF dual upper-surface synthetic-jet actuator."""

    slot1_coords: NDArray[np.intp]
    slot2_coords: NDArray[np.intp]
    slot1_normal: tuple[float, float]
    slot2_normal: tuple[float, float]
    flat_indices: NDArray[np.int64]
    ux_unit: NDArray[np.float32]
    uy_unit: NDArray[np.float32]
    balance_ratio: float
    discrete_flux_error: float


def _extract_upper_surface_cells(
    mask: NDArray[np.uint8],
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    solid = mask != 0
    fluid = ~solid
    has_fluid_nb = (
        fluid[:-2, :-2]
        | fluid[:-2, 1:-1]
        | fluid[:-2, 2:]
        | fluid[1:-1, :-2]
        | fluid[1:-1, 2:]
        | fluid[2:, :-2]
        | fluid[2:, 1:-1]
        | fluid[2:, 2:]
    )
    surface = np.zeros_like(solid)
    surface[1:-1, 1:-1] = solid[1:-1, 1:-1] & has_fluid_nb
    ys, xs = np.nonzero(surface)

    alpha = np.deg2rad(params.alpha_deg)
    cos_a = float(np.cos(alpha))
    sin_a = float(np.sin(alpha))
    dx = xs.astype(np.float64) - float(x_pivot)
    dy = ys.astype(np.float64) - float(y_pivot)
    x_bar = (0.25 * float(chord) + dx * cos_a - dy * sin_a) / float(chord)
    y_bar = (dx * sin_a + dy * cos_a) / float(chord)
    yc = _naca4_camber_line(np.clip(x_bar, 0.0, 1.0), params.m, params.p)
    # Suction surface is upper (y_bar >= yc) for alpha >= 0, lower (y_bar <= yc) for alpha < 0.
    is_suction = (y_bar >= yc) if params.alpha_deg >= 0.0 else (y_bar <= yc)
    return ys[is_suction], xs[is_suction], x_bar[is_suction]


def _slot_profile_velocities(
    xb_arr: NDArray[np.float64],
    x_range: tuple[float, float],
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams,
    v_jet_max: float,
    jet_profile: JetProfile,
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[float, float]]:
    mid = 0.5 * (x_range[0] + x_range[1])
    half = 0.5 * (x_range[1] - x_range[0])
    if jet_profile == "cosine":
        weights = np.cos(0.5 * np.pi * np.clip(np.abs(xb_arr - mid) / half, 0.0, 0.95))
    else:
        weights = np.ones_like(xb_arr)
    upper = params.alpha_deg >= 0.0
    _, _, nx_w, ny_w = naca4_surface_points_and_normals(
        xb_arr, chord, x_pivot, y_pivot, params, upper=upper
    )
    mean_nx = float(np.mean(nx_w))
    mean_ny = float(np.mean(ny_w))
    n_len = max(float(np.hypot(mean_nx, mean_ny)), 1e-12)
    return (
        v_jet_max * weights * nx_w,
        v_jet_max * weights * ny_w,
        (mean_nx / n_len, mean_ny / n_len),
    )


def _compute_discrete_link_flux_factors(
    mask: NDArray[np.uint8],
    coords: NDArray[np.intp],
    dirs: NDArray[np.uint8],
    qs: NDArray[np.float32] | None,
    *,
    periodic: bool,
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact per-link (xs_flat, coeff_x, coeff_y) matching C++/CUDA Ladd + Bouzidi."""
    ny, nx = mask.shape
    yf, xf = coords[:, 0], coords[:, 1]
    cx_out, cy_out = _CX2[dirs], _CY2[dirs]
    xs_link = (xf + cx_out) % nx if periodic else (xf + cx_out)
    ys_link = (yf + cy_out) % ny if periodic else (yf + cy_out)
    xs_flat = ys_link * nx + xs_link

    if qs is not None:
        ff_x = xf - cx_out
        ff_y = yf - cy_out
        if periodic:
            ff_x = ff_x % nx
            ff_y = ff_y % ny
            xff_valid = mask[ff_y, ff_x] == 0
        else:
            in_b = (ff_x >= 0) & (ff_x < nx) & (ff_y >= 0) & (ff_y < ny)
            xff_valid = np.zeros(coords.shape[0], dtype=bool)
            xff_valid[in_b] = mask[ff_y[in_b], ff_x[in_b]] == 0
        q64 = qs.astype(np.float64)
        # Mirrors curved.hpp / curved_ops.cuh: inv_2q = 0.5/q for q >= 0.5 with valid xff, else 1.0.
        alpha_q = np.where(xff_valid & (q64 >= 0.5), 0.5 / np.maximum(q64, 0.5), 1.0)
    else:
        alpha_q = np.ones(coords.shape[0], dtype=np.float64)

    dir_in = _OPP2[dirs]
    factor = alpha_q * 6.0 * _W2[dir_in]
    coeff_x = factor * _CX2[dir_in].astype(np.float64)
    coeff_y = factor * _CY2[dir_in].astype(np.float64)
    return xs_flat, coeff_x, coeff_y


def build_znmf_airfoil_dsja(
    mask: NDArray[np.uint8],
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams,
    slot1_x_range: tuple[float, float],
    slot2_x_range: tuple[float, float],
    v_jet_max: float,
    jet_profile: JetProfile = "cosine",
    *,
    use_curved_boundary: bool = True,
    periodic: bool = False,
) -> tuple[
    DualSyntheticJetSpec,
    tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]] | None,
]:
    """Construct an exact discrete-ZNMF dual synthetic jet on the suction surface of a NACA4.

    Balances Slot 2's wall-normal velocity against Slot 1 using the exact per-link Ladd/Bouzidi
    discrete mass-injection factor ``alpha(q)`` so the instantaneous net mass flux injected by
    the paired actuator vanishes identically for any camber, thickness, angle of attack, and
    action ``a_t in [-1, 1]``.
    """
    ny, nx = mask.shape
    ys, xs, x_bar = _extract_upper_surface_cells(mask, chord, x_pivot, y_pivot, params)

    s1_sel = (x_bar >= slot1_x_range[0]) & (x_bar <= slot1_x_range[1])
    s2_sel = (x_bar >= slot2_x_range[0]) & (x_bar <= slot2_x_range[1])
    if np.any(s1_sel & s2_sel):
        raise ValueError("slot1_x_range and slot2_x_range must not share surface cells.")
    s1_ys, s1_xs, s1_xb = ys[s1_sel], xs[s1_sel], x_bar[s1_sel]
    s2_ys, s2_xs, s2_xb = ys[s2_sel], xs[s2_sel], x_bar[s2_sel]
    if s1_ys.size == 0 or s2_ys.size == 0:
        raise ValueError(
            f"Empty DSJA slot (slot1={s1_ys.size}, slot2={s2_ys.size}); "
            "increase chord or widen slot ranges."
        )

    ux1, uy1, n1 = _slot_profile_velocities(
        s1_xb, slot1_x_range, chord, x_pivot, y_pivot, params, v_jet_max, jet_profile
    )
    ux2, uy2, n2 = _slot_profile_velocities(
        s2_xb, slot2_x_range, chord, x_pivot, y_pivot, params, v_jet_max, jet_profile
    )

    if use_curved_boundary:
        coords, dirs, qs = naca4_curved_links(
            mask, chord, x_pivot, y_pivot, params, periodic=periodic
        )
        curved_links: tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]] | None = (
            coords,
            dirs,
            qs,
        )
    else:
        coords, dirs = _find_fluid_to_solid_links_2d(mask, periodic=periodic)
        qs = None
        curved_links = None

    xs_flat, coeff_x, coeff_y = _compute_discrete_link_flux_factors(
        mask, coords, dirs, qs, periodic=periodic
    )

    def _discrete_flux(
        slot_ys: NDArray[np.intp],
        slot_xs: NDArray[np.intp],
        sux: NDArray[np.float64],
        suy: NDArray[np.float64],
    ) -> float:
        umap_x = np.zeros(ny * nx, dtype=np.float64)
        umap_y = np.zeros(ny * nx, dtype=np.float64)
        flat = slot_ys * nx + slot_xs
        umap_x[flat] = sux
        umap_y[flat] = suy
        return float(np.sum(coeff_x * umap_x[xs_flat] + coeff_y * umap_y[xs_flat]))

    q1 = _discrete_flux(s1_ys, s1_xs, ux1, uy1)
    q2 = _discrete_flux(s2_ys, s2_xs, ux2, uy2)
    if abs(q1) < 1e-12 or abs(q2) < 1e-12 or (q1 * q2) <= 0.0:
        raise ValueError(
            f"Degenerate DSJA discrete mass flux (Q1={q1:.3e}, Q2={q2:.3e}); check slot geometry."
        )

    beta = -q1 / q2
    # Cap both slots so peak velocity across either slot never exceeds v_jet_max.
    scale = 1.0 / max(1.0, abs(beta))
    ux1_f = (ux1 * scale).astype(np.float32)
    uy1_f = (uy1 * scale).astype(np.float32)
    ux2_f = (ux2 * beta * scale).astype(np.float32)
    uy2_f = (uy2 * beta * scale).astype(np.float32)

    q_net = _discrete_flux(
        s1_ys, s1_xs, ux1_f.astype(np.float64), uy1_f.astype(np.float64)
    ) + _discrete_flux(s2_ys, s2_xs, ux2_f.astype(np.float64), uy2_f.astype(np.float64))

    spec = DualSyntheticJetSpec(
        slot1_coords=np.column_stack((s1_ys, s1_xs)).astype(np.intp),
        slot2_coords=np.column_stack((s2_ys, s2_xs)).astype(np.intp),
        slot1_normal=n1,
        slot2_normal=n2,
        flat_indices=np.concatenate((s1_ys * nx + s1_xs, s2_ys * nx + s2_xs)).astype(np.int64),
        ux_unit=np.concatenate((ux1_f, ux2_f)),
        uy_unit=np.concatenate((uy1_f, uy2_f)),
        balance_ratio=float(beta),
        discrete_flux_error=float(abs(q_net)),
    )
    return spec, curved_links


def validate_airfoil_afc_args(
    *,
    nx: int,
    ny: int,
    chord: float,
    params: AirfoilParams,
    reynolds: float,
    u_inlet: float,
    smagorinsky_cs: float,
    sponge_width: int,
    sponge_strength: float,
    max_jet_speed_ratio: float,
    slot1_x_range: tuple[float, float],
    slot2_x_range: tuple[float, float],
    jet_profile: str,
    obs_mode: str,
    probe_layout: str,
    obs_noise_std: float,
    history_len: int,
    warmup_steps: int,
    baseline_window: int,
    n_substeps: int,
    ramp_chunks: int,
    force_sample_stride: int,
    max_steps: int,
    max_phase_steps: int,
    w_lift: float,
    w_drag: float,
    w_rms: float,
    w_act: float,
    render_mode: str | None,
) -> None:
    """Validate shared constructor parameters for single and vectorized airfoil AFC envs."""
    params.validate()
    if nx < 32 or ny < 24:
        raise ValueError(f"Grid too small for airfoil AFC: ({nx}, {ny}).")
    if not (np.isfinite(chord) and 8.0 <= chord < 0.7 * min(nx, ny)):
        raise ValueError(f"Invalid chord={chord} for grid ({nx}, {ny}).")
    if not (np.isfinite(reynolds) and reynolds > 0.0):
        raise ValueError(f"reynolds must be finite and > 0, got {reynolds}.")
    if not (np.isfinite(u_inlet) and 0.0 < u_inlet < 0.25):
        raise ValueError(f"u_inlet must be in (0, 0.25) for low-Mach LBM, got {u_inlet}.")
    if not (np.isfinite(smagorinsky_cs) and 0.0 <= smagorinsky_cs <= 0.5):
        raise ValueError(f"smagorinsky_cs must be in [0, 0.5], got {smagorinsky_cs}.")
    if sponge_width < 0 or sponge_width >= nx // 2:
        raise ValueError(f"Invalid sponge_width={sponge_width} for nx={nx}.")
    if not (np.isfinite(sponge_strength) and 0.0 <= sponge_strength <= 1.0):
        raise ValueError(f"sponge_strength must be in [0, 1], got {sponge_strength}.")
    v_jet_max = float(max_jet_speed_ratio) * float(u_inlet)
    if not (np.isfinite(max_jet_speed_ratio) and 0.0 < max_jet_speed_ratio) or v_jet_max >= 0.45:
        raise ValueError(
            f"max_jet_speed_ratio={max_jet_speed_ratio} yields unsafe v_jet_max={v_jet_max:.3f}."
        )
    for name, rng in (("slot1_x_range", slot1_x_range), ("slot2_x_range", slot2_x_range)):
        if (
            len(rng) != 2
            or not all(np.isfinite(v) for v in rng)
            or not (0.0 < rng[0] < rng[1] < 1.0)
        ):
            raise ValueError(f"{name} must be (x0, x1) with 0 < x0 < x1 < 1, got {rng}.")
    if slot1_x_range[1] >= slot2_x_range[0] and slot2_x_range[1] >= slot1_x_range[0]:
        raise ValueError(
            f"slot1_x_range={slot1_x_range} and slot2_x_range={slot2_x_range} must be disjoint."
        )
    if jet_profile not in ("cosine", "uniform"):
        raise ValueError(f"jet_profile must be 'cosine' or 'uniform', got {jet_profile!r}.")
    if obs_mode not in ("probes", "full_field"):
        raise ValueError(f"obs_mode must be 'probes' or 'full_field', got {obs_mode!r}.")
    if probe_layout not in ("wake", "surface"):
        raise ValueError(f"probe_layout must be 'wake' or 'surface', got {probe_layout!r}.")
    if not (np.isfinite(obs_noise_std) and obs_noise_std >= 0.0):
        raise ValueError(f"obs_noise_std must be finite and >= 0, got {obs_noise_std}.")
    if history_len < 1 or warmup_steps < 1 or baseline_window < 1 or max_steps < 1:
        raise ValueError("history_len, warmup_steps, baseline_window, and max_steps must be >= 1.")
    if n_substeps < 1 or ramp_chunks < 1 or ramp_chunks > n_substeps:
        raise ValueError(
            f"Require 1 <= ramp_chunks <= n_substeps, got ({ramp_chunks}, {n_substeps})."
        )
    if force_sample_stride < 1 or max_phase_steps < 0:
        raise ValueError("force_sample_stride must be >= 1 and max_phase_steps >= 0.")
    if any(not np.isfinite(w) or w < 0.0 for w in (w_lift, w_drag, w_rms, w_act)):
        raise ValueError("Reward weights w_lift, w_drag, w_rms, w_act must be finite and >= 0.")
    if render_mode not in (None, "rgb_array"):
        raise ValueError(f"Unsupported render_mode {render_mode!r}; use None or 'rgb_array'.")


def resolve_airfoil_afc_probes(
    *,
    nx: int,
    ny: int,
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams,
    mask: NDArray[np.uint8],
    jets: DualSyntheticJetSpec,
    sponge_width: int,
    probe_coords: NDArray[np.integer] | None,
    probe_layout: ProbeLayout,
    probe_fields: tuple[ProbeField, ...] | None,
) -> tuple[NDArray[np.intp], tuple[ProbeField, ...]]:
    """Resolve probe coordinates and sensor channels for wake vs. surface Cp airfoil AFC."""
    resolved_fields: tuple[ProbeField, ...] = (
        (("pressure",) if probe_layout == "surface" else ("pressure", "ux", "uy"))
        if probe_fields is None
        else tuple(probe_fields)
    )
    if probe_coords is not None:
        return np.asarray(probe_coords, dtype=np.intp), resolved_fields

    x_max = nx - max(2, int(sponge_width) + 2)
    if probe_layout == "surface":
        jet_cells = np.vstack((jets.slot1_coords, jets.slot2_coords))
        coords = airfoil_surface_probes(
            nx,
            ny,
            chord,
            x_pivot,
            y_pivot,
            params,
            mask,
            exclude_coords=jet_cells,
            x_max=x_max,
        )
    else:
        coords = airfoil_wake_probes(
            nx, ny, chord, x_pivot, y_pivot, params, mask, x_max=x_max
        )
    return coords, resolved_fields


def forces_to_airfoil_coeffs(
    fx_mean: float,
    fy_mean: float,
    fy_rms: float,
    *,
    rho0: float,
    u_inlet: float,
    chord: float,
    is_diverged: bool,
) -> tuple[float, float, float, bool]:
    """Convert mean/RMS lattice forces to rounded (cl, cd, cl_rms, diverged)."""
    if is_diverged or not all(np.isfinite(v) for v in (fx_mean, fy_mean, fy_rms)):
        return 0.0, 0.0, 0.0, True
    q_inf = 0.5 * rho0 * (u_inlet**2) * chord
    cl = fy_mean / q_inf
    cd = fx_mean / q_inf
    cl_rms = fy_rms / q_inf
    if not (np.isfinite(cl) and np.isfinite(cd) and np.isfinite(cl_rms)):
        return 0.0, 0.0, 0.0, True
    return round(float(cl), 11), round(float(cd), 11), round(float(cl_rms), 11), False


def compute_stall_reward(
    *,
    cl: float,
    cd: float,
    cl_rms: float,
    cl_baseline: float,
    cd_baseline: float,
    action: float,
    w_lift: float,
    w_drag: float,
    w_rms: float,
    w_act: float,
    diverged: bool,
) -> float:
    """Compute clipped aerodynamic stall-reattachment reward."""
    if diverged:
        return STALL_DIVERGED_PENALTY
    raw = (
        w_lift * (cl - cl_baseline)
        + w_drag * (cd_baseline - cd)
        - w_rms * cl_rms
        - w_act * (action * action)
    )
    return float(np.clip(raw, -STALL_REWARD_CLIP, STALL_REWARD_CLIP))


def build_stall_info(
    *,
    cl: float,
    cd: float,
    cl_rms: float,
    cl_baseline: float,
    cd_baseline: float,
    action: float,
    use_curved_boundary: bool,
    diverged: bool,
    step_count: int,
) -> dict[str, float | int | bool]:
    """Assemble standardized diagnostic info dictionary for stalled airfoil AFC."""
    ld_base = cl_baseline / max(cd_baseline, 1e-6)
    ld = 0.0 if diverged else (cl / max(cd, 1e-6))
    cl_gain = 0.0 if diverged else 100.0 * (cl - cl_baseline) / max(abs(cl_baseline), 1e-6)
    cd_red = 0.0 if diverged else 100.0 * (cd_baseline - cd) / max(abs(cd_baseline), 1e-6)
    ld_gain = 0.0 if diverged else 100.0 * (ld - ld_base) / max(abs(ld_base), 1e-6)
    return {
        "cl_mean": float(cl),
        "cd_mean": float(cd),
        "cl_rms": float(cl_rms),
        "lift_to_drag": float(ld),
        "cl_baseline": float(cl_baseline),
        "cd_baseline": float(cd_baseline),
        "ld_baseline": float(ld_base),
        "cl_gain_pct": float(cl_gain),
        "drag_reduction_pct": float(cd_red),
        "ld_gain_pct": float(ld_gain),
        "jet_action": float(action),
        "use_curved_boundary": bool(use_curved_boundary),
        "diverged": bool(diverged),
        "step_count": int(step_count),
    }
