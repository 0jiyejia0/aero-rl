"""Gymnasium CFD environment for 2D cylinder Karman vortex street suppression control."""

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from aero_rl._core import BoundaryCondition, CollisionModel, SolverConfig, create_solver
from aero_rl.curved_boundary import _CX2, _CY2, cylinder_curved_links
from aero_rl.geometry import (
    MAX_SPLITTER_ANGLE_DEG,
    MAX_SPLITTER_GAP,
    MAX_SPLITTER_LENGTH,
    MIN_SPLITTER_GAP,
    MIN_SPLITTER_LENGTH,
    SplitterParams,
    cylinder_mask,
    cylinder_splitter_mask,
)
from aero_rl.render import RenderField, render_flow_frame

_OBS_FLOW_BOUND: float = 10.0
_REWARD_CLIP: float = 10.0
_DIVERGENCE_PENALTY: float = -20.0
_MAX_ACTION_DELTA = np.array([0.45, 0.50, 4.0], dtype=np.float64)


def _validate_wake_args(
    diameter: float,
    u_inlet: float,
    reynolds: float,
    w_lift: float,
    warmup_steps: int,
    n_substeps: int,
    force_avg_window: int,
    force_sample_stride: int,
    max_steps: int,
    render_mode: str | None,
) -> None:
    if render_mode not in (None, "rgb_array"):
        raise ValueError(f"Unsupported render_mode {render_mode!r}; expected None or 'rgb_array'.")
    if diameter <= 0.0 or u_inlet <= 0.0 or reynolds <= 0.0 or w_lift < 0.0:
        raise ValueError("diameter, u_inlet, reynolds must be > 0 and w_lift must be >= 0.")
    if warmup_steps < 1 or n_substeps < 1 or max_steps < 1:
        raise ValueError("warmup_steps, n_substeps, and max_steps must all be >= 1.")
    if not (1 <= force_avg_window <= min(warmup_steps, n_substeps)):
        raise ValueError("force_avg_window must be in [1, min(warmup_steps, n_substeps)].")
    if not (1 <= force_sample_stride <= force_avg_window):
        raise ValueError("force_sample_stride must be in [1, force_avg_window].")


class WakeControlEnv(gym.Env[dict[str, NDArray[np.float32]], NDArray[np.float32]]):
    """2D cylinder wake control env suppressing Karman vortex shedding via a splitter plate."""

    metadata: dict[str, Any] = {"render_modes": ["rgb_array"], "render_fps": 12}

    def __init__(
        self,
        nx: int = 320,
        ny: int = 128,
        diameter: float = 20.0,
        u_inlet: float = 0.08,
        reynolds: float = 100.0,
        w_lift: float = 2.0,
        backend: str = "cpu",
        warmup_steps: int = 4000,
        n_substeps: int = 2000,
        force_avg_window: int = 1200,
        force_sample_stride: int = 5,
        max_steps: int = 12,
        reset_flow_on_step: bool = False,
        randomize_init: bool = True,
        render_mode: Literal["rgb_array"] | None = None,
        render_field: RenderField = "vorticity",
        use_curved_boundary: bool = False,
    ) -> None:
        super().__init__()
        _validate_wake_args(
            diameter=diameter,
            u_inlet=u_inlet,
            reynolds=reynolds,
            w_lift=w_lift,
            warmup_steps=warmup_steps,
            n_substeps=n_substeps,
            force_avg_window=force_avg_window,
            force_sample_stride=force_sample_stride,
            max_steps=max_steps,
            render_mode=render_mode,
        )
        self._nx = nx
        self._ny = ny
        self._diameter = float(diameter)
        self._u_inlet = float(u_inlet)
        self._rho0 = 1.0
        self._w_lift = float(w_lift)
        self._warmup_steps = warmup_steps
        self._n_substeps = n_substeps
        self._force_avg_window = force_avg_window
        self._force_sample_stride = force_sample_stride
        self._max_steps = max_steps
        self._reset_flow_on_step = reset_flow_on_step
        self._randomize_init = randomize_init
        self.render_mode = render_mode
        self._render_field = render_field
        self._use_curved_boundary = bool(use_curved_boundary)

        # Slight +0.5 vertical offset breaks exact symmetry to trigger clean Karman shedding.
        self._cx = 0.20 * nx
        self._cy = 0.5 * (ny - 1) + 0.5
        self._cyl_only_mask = (
            cylinder_mask(self._nx, self._ny, self._cx, self._cy, 0.5 * self._diameter)
            if self._use_curved_boundary
            else None
        )
        nu = (self._u_inlet * self._diameter) / float(reynolds)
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
        self._params = SplitterParams()
        self._mask: NDArray[np.uint8] | None = None
        self._ep_step = 0

    def _define_spaces(self) -> None:
        self._param_low = np.array(
            [MIN_SPLITTER_GAP, MIN_SPLITTER_LENGTH, -MAX_SPLITTER_ANGLE_DEG], dtype=np.float32
        )
        self._param_high = np.array(
            [MAX_SPLITTER_GAP, MAX_SPLITTER_LENGTH, MAX_SPLITTER_ANGLE_DEG], dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "flow": spaces.Box(
                    low=-_OBS_FLOW_BOUND, high=_OBS_FLOW_BOUND,
                    shape=(4, self._ny, self._nx), dtype=np.float32,
                ),
                "params": spaces.Box(low=self._param_low, high=self._param_high, dtype=np.float32),
            }
        )

    def _sample_initial_params(self) -> SplitterParams:
        if not self._randomize_init:
            return SplitterParams(gap_ratio=1.3, length_ratio=1.75, angle_deg=0.0)
        rng = self.np_random
        return SplitterParams(
            gap_ratio=float(rng.uniform(0.8, 2.2)),
            length_ratio=float(rng.uniform(0.6, 1.8)),
            angle_deg=float(rng.uniform(-8.0, 8.0)),
        )

    def _params_vec(self) -> NDArray[np.float32]:
        vec = np.array(
            [self._params.gap_ratio, self._params.length_ratio, self._params.angle_deg],
            dtype=np.float32,
        )
        return np.clip(vec, self._param_low, self._param_high)

    def _update_mask(self, reset_solver: bool) -> None:
        self._mask = cylinder_splitter_mask(
            self._nx, self._ny, self._cx, self._cy, self._diameter, params=self._params
        )
        self._solver.set_obstacle_mask(self._mask)
        if self._use_curved_boundary and self._cyl_only_mask is not None:
            # Apply analytic Bouzidi q strictly to fluid links hitting the main cylinder;
            # downstream straight splitter-plate links retain exact half-way bounce-back (0.5).
            coords, dirs, qs = cylinder_curved_links(
                self._mask, self._cx, self._cy, 0.5 * self._diameter
            )
            if coords.shape[0] > 0:
                nb_y = coords[:, 0] + _CY2[dirs]
                nb_x = coords[:, 1] + _CX2[dirs]
                on_cyl = self._cyl_only_mask[nb_y, nb_x] != 0
                if np.any(on_cyl):
                    self._solver.set_curved_boundary_links(
                        coords[on_cyl], dirs[on_cyl], qs[on_cyl]
                    )
        if reset_solver:
            self._solver.reset()

    def _advance_and_sample_forces(self, total_steps: int) -> tuple[float, float, float]:
        # Sample total force (cylinder + splitter) every `stride` steps over the trailing window
        # to measure mean drag and lift RMS while minimizing GPU sync overhead.
        stats = self._solver.step_and_sample_forces(
            total_steps, self._force_avg_window, self._force_sample_stride
        )
        if stats.diverged or stats.sample_count == 0:
            return 0.0, 0.0, 0.0
        return stats.fx_mean, stats.fy_mean, stats.fy_rms

    def _compute_aero_and_reward(
        self,
        fx_mean: float,
        fy_mean: float,
        fy_rms: float,
    ) -> tuple[float, float, float, float, bool]:
        vals = (fx_mean, fy_mean, fy_rms)
        if self._solver.is_diverged() or not all(np.isfinite(v) for v in vals):
            return 0.0, 0.0, 0.0, _DIVERGENCE_PENALTY, True

        q_inf = 0.5 * self._rho0 * (self._u_inlet**2) * self._diameter
        cd_mean = fx_mean / q_inf
        cl_mean = fy_mean / q_inf
        cl_rms = fy_rms / q_inf
        if not (np.isfinite(cd_mean) and np.isfinite(cl_mean) and np.isfinite(cl_rms)):
            return 0.0, 0.0, 0.0, _DIVERGENCE_PENALTY, True

        # Jointly minimize total drag and lift oscillation amplitude (RMS).
        reward = float(np.clip(-(cd_mean + self._w_lift * cl_rms), -_REWARD_CLIP, _REWARD_CLIP))
        return cd_mean, cl_mean, cl_rms, reward, False

    def _build_observation(self) -> dict[str, NDArray[np.float32]]:
        # Copy zero-copy C++ views directly into a newly owned array to prevent buffer aliasing.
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
        fx_m: float,
        fy_m: float,
        cd_m: float,
        cl_m: float,
        cl_rms: float,
        diverged: bool,
    ) -> dict[str, Any]:
        return {
            "cd_mean": float(cd_m),
            "cl_mean": float(cl_m),
            "cl_rms": float(cl_rms),
            "fx_mean": float(fx_m) if not diverged else 0.0,
            "fy_mean": float(fy_m) if not diverged else 0.0,
            "params": {
                "gap_ratio": self._params.gap_ratio,
                "length_ratio": self._params.length_ratio,
                "angle_deg": self._params.angle_deg,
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

        fx_m, fy_m, fy_rms = self._advance_and_sample_forces(self._warmup_steps)
        cd_m, cl_m, cl_rms, _, diverged = self._compute_aero_and_reward(fx_m, fy_m, fy_rms)
        return self._build_observation(), self._build_info(fx_m, fy_m, cd_m, cl_m, cl_rms, diverged)

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[dict[str, NDArray[np.float32]], float, bool, bool, dict[str, Any]]:
        if self._mask is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        act = np.asarray(action, dtype=np.float32)
        if act.shape != (3,):
            raise ValueError(f"Action must have shape (3,), got {act.shape}.")
        act = np.clip(act, -1.0, 1.0)

        # Clip updated parameters in float64 to avoid float32 rounding outside physical bounds.
        p = self._params
        d = _MAX_ACTION_DELTA
        gap = float(np.clip(p.gap_ratio + float(act[0]) * d[0], MIN_SPLITTER_GAP, MAX_SPLITTER_GAP))
        length = float(
            np.clip(p.length_ratio + float(act[1]) * d[1], MIN_SPLITTER_LENGTH, MAX_SPLITTER_LENGTH)
        )
        ang_lim = MAX_SPLITTER_ANGLE_DEG
        ang = float(np.clip(p.angle_deg + float(act[2]) * d[2], -ang_lim, ang_lim))
        self._params = SplitterParams(gap_ratio=gap, length_ratio=length, angle_deg=ang)
        self._update_mask(reset_solver=self._reset_flow_on_step)

        fx_m, fy_m, fy_rms = self._advance_and_sample_forces(self._n_substeps)
        self._ep_step += 1
        cd_m, cl_m, cl_rms, reward, diverged = self._compute_aero_and_reward(fx_m, fy_m, fy_rms)
        terminated = diverged
        truncated = (not terminated) and (self._ep_step >= self._max_steps)

        obs = self._build_observation()
        info = self._build_info(fx_m, fy_m, cd_m, cl_m, cl_rms, diverged)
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
