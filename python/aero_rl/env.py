"""Gymnasium CFD environment for 2D NACA 4-digit & CST airfoil aerodynamic optimization."""

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from aero_rl._core import (
    BoundaryCondition,
    CollisionModel,
    OutletModel,
    SolverConfig,
    create_solver,
)
from aero_rl.cst import (
    _CHECK_X,
    CSTAirfoilParams,
    cst_airfoil_mask,
    cst_curved_links,
    cst_surface_coords,
    fit_naca4_to_cst,
)
from aero_rl.curved_boundary import naca4_curved_links
from aero_rl.geometry import (
    MAX_ALPHA_DEG,
    MAX_CAMBER,
    MAX_CAMBER_POS,
    MAX_THICKNESS,
    MIN_CAMBER,
    MIN_CAMBER_POS,
    MIN_THICKNESS,
    AirfoilParams,
    naca4_mask,
)
from aero_rl.render import RenderField, render_flow_frame

Objective = Literal["lift_to_drag", "drag"]
ParamMode = Literal["naca4", "cst"]
ActionMode2D = Literal["delta", "absolute"]

_OBS_FLOW_BOUND: float = 10.0
_REWARD_CLIP: float = 10.0
_CD_FLOOR: float = 0.05
_DIVERGENCE_PENALTY: float = -20.0
_GEOMETRY_PENALTY: float = -5.0
_THICKNESS_PENALTY_WEIGHT: float = 25.0
_MAX_ACTION_DELTA = np.array([0.015, 0.08, 0.03, 3.0], dtype=np.float32)
_CST_UPPER_BOUNDS: tuple[float, float] = (0.02, 0.72)
_CST_LOWER_BOUNDS: tuple[float, float] = (-0.50, 0.45)
_CST_WEIGHT_DELTA: float = 0.05
_CST_ALPHA_DELTA: float = 3.0


def _validate_env_args(
    chord: float,
    u_inlet: float,
    reynolds: float,
    objective: str,
    param_mode: str,
    cst_order: int,
    action_mode: str,
    warmup_steps: int,
    n_substeps: int,
    force_avg_window: int,
    max_steps: int,
    render_mode: str | None,
) -> None:
    if objective not in ("lift_to_drag", "drag"):
        raise ValueError(f"Unknown objective {objective!r}; expected 'lift_to_drag' or 'drag'.")
    if param_mode not in ("naca4", "cst"):
        raise ValueError(f"Unknown param_mode {param_mode!r}; expected 'naca4' or 'cst'.")
    if isinstance(cst_order, bool) or not isinstance(cst_order, int) or cst_order < 1:
        raise ValueError(f"cst_order must be an integer >= 1, got {cst_order!r}.")
    if action_mode not in ("delta", "absolute"):
        raise ValueError(f"Unknown action_mode {action_mode!r}; expected 'delta' or 'absolute'.")
    if render_mode not in (None, "rgb_array"):
        raise ValueError(f"Unsupported render_mode {render_mode!r}; expected None or 'rgb_array'.")
    if chord <= 0.0 or u_inlet <= 0.0 or reynolds <= 0.0:
        raise ValueError("chord, u_inlet, and reynolds must all be > 0.")
    if warmup_steps < 1 or n_substeps < 1 or max_steps < 1:
        raise ValueError("warmup_steps, n_substeps, and max_steps must all be >= 1.")
    if force_avg_window < 1 or force_avg_window > min(warmup_steps, n_substeps):
        raise ValueError(
            f"force_avg_window ({force_avg_window}) must be in [1, min(warmup_steps, n_substeps)]."
        )


class AirfoilOptEnv(gym.Env[dict[str, NDArray[np.float32]], NDArray[np.float32]]):
    """2D NACA 4-digit or CST airfoil shape optimization environment powered by the C++23 LBM."""

    metadata: dict[str, Any] = {
        "render_modes": ["rgb_array"],
        "render_fps": 15,
    }

    def __init__(
        self,
        nx: int = 160,
        ny: int = 64,
        chord: float = 32.0,
        u_inlet: float = 0.06,
        reynolds: float = 100.0,
        objective: Objective = "lift_to_drag",
        backend: str = "cpu",
        warmup_steps: int = 300,
        n_substeps: int = 200,
        force_avg_window: int = 100,
        max_steps: int = 20,
        reset_flow_on_step: bool = False,
        randomize_init: bool = True,
        render_mode: Literal["rgb_array"] | None = None,
        render_field: RenderField = "vorticity",
        use_curved_boundary: bool = False,
        param_mode: ParamMode = "naca4",
        cst_order: int = 3,
        min_thickness_ratio: float | None = None,
        action_mode: ActionMode2D = "delta",
        outlet: OutletModel = OutletModel.ZouHePressure,
        outlet_sigma: float = 0.25,
        collision: CollisionModel = CollisionModel.TRT,
        smagorinsky_cs: float = 0.0,
        use_snapshot: bool = False,
    ) -> None:
        super().__init__()
        _validate_env_args(
            chord=chord,
            u_inlet=u_inlet,
            reynolds=reynolds,
            objective=objective,
            param_mode=param_mode,
            cst_order=cst_order,
            action_mode=action_mode,
            warmup_steps=warmup_steps,
            n_substeps=n_substeps,
            force_avg_window=force_avg_window,
            max_steps=max_steps,
            render_mode=render_mode,
        )
        self._nx = nx
        self._ny = ny
        self._chord = float(chord)
        self._u_inlet = float(u_inlet)
        self._rho0 = 1.0
        self._objective: Objective = objective
        self._param_mode: ParamMode = param_mode
        self._cst_order = int(cst_order)
        self._action_mode: ActionMode2D = action_mode
        default_min_t = 0.12 if param_mode == "cst" else MIN_THICKNESS
        self._min_thickness_ratio = (
            default_min_t if min_thickness_ratio is None else float(min_thickness_ratio)
        )
        if not (MIN_THICKNESS <= self._min_thickness_ratio <= MAX_THICKNESS):
            raise ValueError(
                f"min_thickness_ratio must be in [{MIN_THICKNESS}, {MAX_THICKNESS}], "
                f"got {self._min_thickness_ratio}."
            )
        self._warmup_steps = warmup_steps
        self._n_substeps = n_substeps
        self._force_avg_window = force_avg_window
        self._max_steps = max_steps
        self._reset_flow_on_step = reset_flow_on_step
        self._randomize_init = randomize_init
        self.render_mode = render_mode
        self._render_field = render_field
        self._use_curved_boundary = bool(use_curved_boundary)
        self._use_snapshot = bool(use_snapshot)

        # Pivot at quarter-chord horizontally and exact vertical centerline for symmetry.
        self._x_pivot = 0.30 * nx
        self._y_pivot = 0.5 * (ny - 1)
        nu = (self._u_inlet * self._chord) / float(reynolds)
        cfg = SolverConfig(
            nx=nx,
            ny=ny,
            nu=nu,
            u_inlet=self._u_inlet,
            rho0=self._rho0,
            collision=collision,
            trt_magic=0.25,
            boundary=BoundaryCondition.ChannelFreeSlip,
            smagorinsky_cs=float(smagorinsky_cs),
            outlet=outlet,
            outlet_sigma=float(outlet_sigma),
        )
        self._solver = create_solver(backend, cfg)
        self._cst_base = fit_naca4_to_cst(AirfoilParams(), order=self._cst_order)
        self._define_spaces()
        self._params = AirfoilParams()
        self._cst_params = self._cst_base
        self._mask: NDArray[np.uint8] | None = None
        self._ep_step = 0
        self._last_max_thickness = float(AirfoilParams().t)
        self._last_geom_valid = True
        self._last_thick_valid = True
        self._snap_base_fx_fy: tuple[float, float] | None = None

    def _define_spaces(self) -> None:
        if self._param_mode == "naca4":
            self._param_low_f64 = np.array(
                [MIN_CAMBER, MIN_CAMBER_POS, self._min_thickness_ratio, -MAX_ALPHA_DEG],
                dtype=np.float64,
            )
            self._param_high_f64 = np.array(
                [MAX_CAMBER, MAX_CAMBER_POS, MAX_THICKNESS, MAX_ALPHA_DEG], dtype=np.float64
            )
            dim = 4
        else:
            k = self._cst_order + 1
            self._param_low_f64 = np.array(
                [*([_CST_UPPER_BOUNDS[0]] * k), *([_CST_LOWER_BOUNDS[0]] * k), -MAX_ALPHA_DEG],
                dtype=np.float64,
            )
            self._param_high_f64 = np.array(
                [*([_CST_UPPER_BOUNDS[1]] * k), *([_CST_LOWER_BOUNDS[1]] * k), MAX_ALPHA_DEG],
                dtype=np.float64,
            )
            dim = 2 * k + 1
        self._param_low = self._param_low_f64.astype(np.float32)
        self._param_high = self._param_high_f64.astype(np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(dim,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "flow": spaces.Box(
                    low=-_OBS_FLOW_BOUND,
                    high=_OBS_FLOW_BOUND,
                    shape=(4, self._ny, self._nx),
                    dtype=np.float32,
                ),
                "params": spaces.Box(
                    low=self._param_low, high=self._param_high, dtype=np.float32
                ),
            }
        )

    def _sample_initial_naca4(self) -> AirfoilParams:
        if not self._randomize_init:
            return AirfoilParams(t=max(0.12, self._min_thickness_ratio))
        rng = self.np_random
        return AirfoilParams(
            m=float(rng.uniform(0.0, 0.04)),
            p=float(rng.uniform(0.25, 0.55)),
            t=float(rng.uniform(max(0.10, self._min_thickness_ratio), 0.18)),
            alpha_deg=float(rng.uniform(-6.0, 6.0)),
        )

    def _sample_initial_cst(self) -> CSTAirfoilParams:
        if not self._randomize_init:
            return self._cst_base
        rng = self.np_random
        naca = AirfoilParams(
            m=float(rng.uniform(0.0, 0.04)),
            p=float(rng.uniform(0.25, 0.55)),
            t=float(rng.uniform(max(0.12, self._min_thickness_ratio), 0.18)),
            alpha_deg=float(rng.uniform(-6.0, 6.0)),
        )
        return fit_naca4_to_cst(naca, order=self._cst_order)

    def _params_vec(self) -> NDArray[np.float32]:
        if self._param_mode == "naca4":
            vec = np.array(
                [self._params.m, self._params.p, self._params.t, self._params.alpha_deg],
                dtype=np.float32,
            )
        else:
            vec = np.array(
                [
                    *self._cst_params.upper_weights,
                    *self._cst_params.lower_weights,
                    self._cst_params.alpha_deg,
                ],
                dtype=np.float32,
            )
        return np.clip(vec, self._param_low, self._param_high)

    def _update_mask(self, reset_solver: bool) -> None:
        if self._param_mode == "naca4":
            self._mask = naca4_mask(
                self._nx, self._ny, self._chord, self._x_pivot, self._y_pivot, params=self._params
            )
            self._last_max_thickness = float(self._params.t)
            self._solver.set_obstacle_mask(self._mask)
            if self._use_curved_boundary:
                coords, dirs, qs = naca4_curved_links(
                    self._mask, self._chord, self._x_pivot, self._y_pivot, params=self._params
                )
                if coords.shape[0] > 0:
                    self._solver.set_curved_boundary_links(coords, dirs, qs)
        else:
            surf = cst_surface_coords(_CHECK_X, self._cst_params)
            self._mask = cst_airfoil_mask(
                self._nx,
                self._ny,
                self._chord,
                self._x_pivot,
                self._y_pivot,
                params=self._cst_params,
            )
            self._last_max_thickness = float(surf.max_thickness)
            self._solver.set_obstacle_mask(self._mask)
            if self._use_curved_boundary:
                coords, dirs, qs = cst_curved_links(
                    self._mask, self._chord, self._x_pivot, self._y_pivot, params=self._cst_params
                )
                if coords.shape[0] > 0:
                    self._solver.set_curved_boundary_links(coords, dirs, qs)
        if reset_solver:
            self._solver.reset()

    def _advance_and_sample_forces(self, total_steps: int) -> tuple[float, float]:
        # Settle flow before averaging over the trailing window to filter Zou-He acoustic waves.
        stats = self._solver.step_and_sample_forces(total_steps, self._force_avg_window, 1)
        if stats.diverged or stats.sample_count == 0:
            return 0.0, 0.0
        return stats.fx_mean, stats.fy_mean

    def _compute_aero_and_reward(
        self, fx_avg: float, fy_avg: float
    ) -> tuple[float, float, float, bool]:
        diverged = self._solver.is_diverged() or not (np.isfinite(fx_avg) and np.isfinite(fy_avg))
        if diverged:
            return 0.0, 0.0, _DIVERGENCE_PENALTY, True

        q_inf = 0.5 * self._rho0 * self._u_inlet * self._u_inlet * self._chord
        cd = fx_avg / q_inf
        cl = fy_avg / q_inf
        if not (np.isfinite(cd) and np.isfinite(cl)):
            return 0.0, 0.0, _DIVERGENCE_PENALTY, True

        if self._objective == "lift_to_drag":
            raw_reward = cl / max(cd, _CD_FLOOR)
        else:
            raw_reward = -cd
        reward = float(np.clip(raw_reward, -_REWARD_CLIP, _REWARD_CLIP))
        return cd, cl, reward, False

    def _build_observation(self) -> dict[str, NDArray[np.float32]]:
        # Read C++ fields via zero-copy views directly into a newly owned float32 buffer
        # so stored observations in RL replay buffers are never overwritten by future step() calls.
        rho = self._solver.density()
        ux = self._solver.velocity_x()
        uy = self._solver.velocity_y()

        flow = np.empty((4, self._ny, self._nx), dtype=np.float32)
        inv_u = np.float32(1.0 / self._u_inlet)
        flow[0] = rho - np.float32(self._rho0)
        flow[1] = ux * inv_u
        flow[2] = uy * inv_u
        flow[3] = self._mask
        if self._solver.is_diverged() or not np.all(np.isfinite(flow)):
            np.nan_to_num(flow, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(flow, -_OBS_FLOW_BOUND, _OBS_FLOW_BOUND, out=flow)
        return {"flow": flow, "params": self._params_vec()}

    def _build_info(
        self,
        fx: float,
        fy: float,
        cd: float,
        cl: float,
        diverged: bool,
    ) -> dict[str, Any]:
        if self._param_mode == "naca4":
            p_info: dict[str, Any] = {
                "m": self._params.m,
                "p": self._params.p,
                "t": self._params.t,
                "alpha_deg": self._params.alpha_deg,
            }
        else:
            p_info = {
                "upper_weights": list(self._cst_params.upper_weights),
                "lower_weights": list(self._cst_params.lower_weights),
                "alpha_deg": self._cst_params.alpha_deg,
            }
        return {
            "cd": float(cd),
            "cl": float(cl),
            "lift_to_drag": float(cl / max(cd, _CD_FLOOR)) if not diverged else 0.0,
            "fx": float(fx) if not diverged else 0.0,
            "fy": float(fy) if not diverged else 0.0,
            "params": p_info,
            "param_mode": self._param_mode,
            "max_thickness": float(self._last_max_thickness),
            "geometry_valid": bool(self._last_geom_valid),
            "thickness_valid": bool(self._last_thick_valid),
            "diverged": diverged,
            "step_count": int(self._solver.step_count()),
        }

    def _action_to_naca4(self, act: NDArray[np.float32]) -> AirfoilParams:
        low = self._param_low_f64
        high = self._param_high_f64
        if self._action_mode == "absolute":
            vals = low + 0.5 * (act.astype(np.float64) + 1.0) * (high - low)
        else:
            p = self._params
            cur = np.array([p.m, p.p, p.t, p.alpha_deg], dtype=np.float64)
            step_d = act.astype(np.float64) * _MAX_ACTION_DELTA.astype(np.float64)
            vals = np.clip(cur + step_d, low, high)
        return AirfoilParams(
            m=float(vals[0]), p=float(vals[1]), t=float(vals[2]), alpha_deg=float(vals[3])
        )

    def _action_to_cst(self, act: NDArray[np.float32]) -> CSTAirfoilParams:
        k = self._cst_order + 1
        low = self._param_low_f64
        high = self._param_high_f64
        if self._action_mode == "absolute":
            vals = low + 0.5 * (act.astype(np.float64) + 1.0) * (high - low)
        else:
            cur = np.array(
                [
                    *self._cst_params.upper_weights,
                    *self._cst_params.lower_weights,
                    self._cst_params.alpha_deg,
                ],
                dtype=np.float64,
            )
            delta = np.array([*([_CST_WEIGHT_DELTA] * (2 * k)), _CST_ALPHA_DELTA], dtype=np.float64)
            vals = np.clip(cur + act.astype(np.float64) * delta, low, high)
        return CSTAirfoilParams.from_sequences(
            vals[:k], vals[k : 2 * k], alpha_deg=float(vals[2 * k])
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray[np.float32]], dict[str, Any]]:
        super().reset(seed=seed)
        self._ep_step = 0
        self._last_geom_valid = True
        self._last_thick_valid = True
        if self._param_mode == "naca4":
            self._params = self._sample_initial_naca4()
        else:
            self._cst_params = self._sample_initial_cst()

        if (
            self._use_snapshot
            and not self._randomize_init
            and self._solver.has_snapshot()
            and self._snap_base_fx_fy is not None
        ):
            self._solver.restore_snapshot()
            self._update_mask(reset_solver=False)
            fx_avg, fy_avg = self._snap_base_fx_fy
        else:
            self._update_mask(reset_solver=True)
            fx_avg, fy_avg = self._advance_and_sample_forces(self._warmup_steps)
            if self._use_snapshot and not self._randomize_init and not self._solver.is_diverged():
                self._solver.save_snapshot()
                self._snap_base_fx_fy = (fx_avg, fy_avg)

        cd, cl, _, diverged = self._compute_aero_and_reward(fx_avg, fy_avg)
        return self._build_observation(), self._build_info(fx_avg, fy_avg, cd, cl, diverged)

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[dict[str, NDArray[np.float32]], float, bool, bool, dict[str, Any]]:
        if self._mask is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        act = np.asarray(action, dtype=np.float32)
        expected_shape = self.action_space.shape
        if act.shape != expected_shape:
            raise ValueError(f"Action must have shape {expected_shape}, got {act.shape}.")
        act = np.clip(act, -1.0, 1.0)

        self._last_geom_valid = True
        self._last_thick_valid = True
        thickness_penalty = 0.0

        if self._param_mode == "naca4":
            self._params = self._action_to_naca4(act)
            self._update_mask(reset_solver=self._reset_flow_on_step)
        else:
            cand = self._action_to_cst(act)
            surf = cst_surface_coords(_CHECK_X, cand)
            min_floor = 0.5 * self._min_thickness_ratio
            if surf.min_interior_thickness < 0.0 or surf.max_thickness < min_floor:
                self._last_geom_valid = False
                self._last_thick_valid = False
                self._ep_step += 1
                self._last_max_thickness = float(max(0.0, surf.max_thickness))
                # Smooth infeasibility penalty guides black-box optimizers back to feasible designs.
                viol = max(0.0, -surf.min_interior_thickness) + max(
                    0.0, self._min_thickness_ratio - surf.max_thickness
                )
                pen = float(np.clip(_GEOMETRY_PENALTY - 20.0 * viol, -_REWARD_CLIP, -1.0))
                truncated = self._ep_step >= self._max_steps
                return (
                    self._build_observation(),
                    pen,
                    False,
                    truncated,
                    self._build_info(0.0, 0.0, 0.0, 0.0, False),
                )
            prev_cst = self._cst_params
            self._cst_params = cand
            try:
                self._update_mask(reset_solver=self._reset_flow_on_step)
            except ValueError:
                self._cst_params = prev_cst
                self._last_geom_valid = False
                self._last_thick_valid = False
                self._ep_step += 1
                truncated = self._ep_step >= self._max_steps
                return (
                    self._build_observation(),
                    float(_GEOMETRY_PENALTY),
                    False,
                    truncated,
                    self._build_info(0.0, 0.0, 0.0, 0.0, False),
                )
            if surf.max_thickness < self._min_thickness_ratio:
                self._last_thick_valid = False
                min_t = self._min_thickness_ratio
                deficit = (min_t - surf.max_thickness) / min_t
                thickness_penalty = _THICKNESS_PENALTY_WEIGHT * deficit

        fx_avg, fy_avg = self._advance_and_sample_forces(self._n_substeps)
        self._ep_step += 1
        cd, cl, reward, diverged = self._compute_aero_and_reward(fx_avg, fy_avg)
        if not diverged and thickness_penalty > 0.0:
            reward = float(np.clip(reward - thickness_penalty, -_REWARD_CLIP, _REWARD_CLIP))
        terminated = diverged
        truncated = (not terminated) and (self._ep_step >= self._max_steps)

        obs = self._build_observation()
        info = self._build_info(fx_avg, fy_avg, cd, cl, diverged)
        return obs, reward, terminated, truncated, info

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode is None:
            return None
        if self._mask is None:
            raise RuntimeError("Environment must be reset() before calling render().")
        return render_flow_frame(
            self._solver.velocity_x(),
            self._solver.velocity_y(),
            self._mask,
            field=self._render_field,
        )
