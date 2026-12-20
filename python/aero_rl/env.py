"""Gymnasium CFD environment for 2D NACA 4-digit airfoil aerodynamic optimization."""

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from aero_rl._core import (
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    create_solver,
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

_OBS_FLOW_BOUND: float = 10.0
_REWARD_CLIP: float = 10.0
_CD_FLOOR: float = 0.05
_DIVERGENCE_PENALTY: float = -20.0
_MAX_ACTION_DELTA = np.array([0.015, 0.08, 0.03, 3.0], dtype=np.float32)


def _validate_env_args(
    chord: float,
    u_inlet: float,
    reynolds: float,
    objective: str,
    warmup_steps: int,
    n_substeps: int,
    force_avg_window: int,
    max_steps: int,
    render_mode: str | None,
) -> None:
    if objective not in ("lift_to_drag", "drag"):
        raise ValueError(f"Unknown objective {objective!r}; expected 'lift_to_drag' or 'drag'.")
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
    """2D NACA 4-digit airfoil shape optimization environment powered by the C++23 LBM core."""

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
    ) -> None:
        super().__init__()
        _validate_env_args(
            chord=chord,
            u_inlet=u_inlet,
            reynolds=reynolds,
            objective=objective,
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
        self._warmup_steps = warmup_steps
        self._n_substeps = n_substeps
        self._force_avg_window = force_avg_window
        self._max_steps = max_steps
        self._reset_flow_on_step = reset_flow_on_step
        self._randomize_init = randomize_init
        self.render_mode = render_mode
        self._render_field = render_field
        self._use_curved_boundary = bool(use_curved_boundary)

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
            collision=CollisionModel.TRT,
            trt_magic=0.25,
            boundary=BoundaryCondition.ChannelFreeSlip,
        )
        self._solver = create_solver(backend, cfg)
        self._define_spaces()
        self._params = AirfoilParams()
        self._mask: NDArray[np.uint8] | None = None
        self._ep_step = 0

    def _define_spaces(self) -> None:
        self._param_low = np.array(
            [MIN_CAMBER, MIN_CAMBER_POS, MIN_THICKNESS, -MAX_ALPHA_DEG], dtype=np.float32
        )
        self._param_high = np.array(
            [MAX_CAMBER, MAX_CAMBER_POS, MAX_THICKNESS, MAX_ALPHA_DEG], dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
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

    def _sample_initial_params(self) -> AirfoilParams:
        if not self._randomize_init:
            return AirfoilParams()
        rng = self.np_random
        return AirfoilParams(
            m=float(rng.uniform(0.0, 0.04)),
            p=float(rng.uniform(0.25, 0.55)),
            t=float(rng.uniform(0.10, 0.18)),
            alpha_deg=float(rng.uniform(-6.0, 6.0)),
        )

    def _params_vec(self) -> NDArray[np.float32]:
        vec = np.array(
            [self._params.m, self._params.p, self._params.t, self._params.alpha_deg],
            dtype=np.float32,
        )
        return np.clip(vec, self._param_low, self._param_high)

    def _update_mask(self, reset_solver: bool) -> None:
        self._mask = naca4_mask(
            self._nx, self._ny, self._chord, self._x_pivot, self._y_pivot, params=self._params
        )
        self._solver.set_obstacle_mask(self._mask)
        if self._use_curved_boundary:
            coords, dirs, qs = naca4_curved_links(
                self._mask, self._chord, self._x_pivot, self._y_pivot, params=self._params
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
        return {
            "cd": float(cd),
            "cl": float(cl),
            "lift_to_drag": float(cl / max(cd, _CD_FLOOR)) if not diverged else 0.0,
            "fx": float(fx) if not diverged else 0.0,
            "fy": float(fy) if not diverged else 0.0,
            "params": {
                "m": self._params.m,
                "p": self._params.p,
                "t": self._params.t,
                "alpha_deg": self._params.alpha_deg,
            },
            "diverged": diverged,
            "step_count": int(self._solver.step_count()),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray[np.float32]], dict[str, Any]]:
        super().reset(seed=seed)
        self._ep_step = 0
        self._params = self._sample_initial_params()
        self._update_mask(reset_solver=True)

        fx_avg, fy_avg = self._advance_and_sample_forces(self._warmup_steps)
        cd, cl, _, diverged = self._compute_aero_and_reward(fx_avg, fy_avg)
        return self._build_observation(), self._build_info(fx_avg, fy_avg, cd, cl, diverged)

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[dict[str, NDArray[np.float32]], float, bool, bool, dict[str, Any]]:
        if self._mask is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        act = np.asarray(action, dtype=np.float32)
        if act.shape != (4,):
            raise ValueError(f"Action must have shape (4,), got {act.shape}.")
        act = np.clip(act, -1.0, 1.0)

        # Update physical parameters in float64 to avoid float32 rounding below MIN_THICKNESS.
        p = self._params
        d = _MAX_ACTION_DELTA
        self._params = AirfoilParams(
            m=float(np.clip(p.m + float(act[0]) * float(d[0]), MIN_CAMBER, MAX_CAMBER)),
            p=float(np.clip(p.p + float(act[1]) * float(d[1]), MIN_CAMBER_POS, MAX_CAMBER_POS)),
            t=float(np.clip(p.t + float(act[2]) * float(d[2]), MIN_THICKNESS, MAX_THICKNESS)),
            alpha_deg=float(
                np.clip(p.alpha_deg + float(act[3]) * float(d[3]), -MAX_ALPHA_DEG, MAX_ALPHA_DEG)
            ),
        )
        self._update_mask(reset_solver=self._reset_flow_on_step)

        fx_avg, fy_avg = self._advance_and_sample_forces(self._n_substeps)
        self._ep_step += 1
        cd, cl, reward, diverged = self._compute_aero_and_reward(fx_avg, fy_avg)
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
