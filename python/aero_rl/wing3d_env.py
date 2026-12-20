"""Gymnasium CFD environment for 3D finite-span wing aerodynamic optimization."""

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from aero_rl._core import BoundaryCondition, CollisionModel, SolverConfig, create_solver
from aero_rl.curved_boundary import wing3d_curved_links
from aero_rl.geometry_3d import (
    DEFAULT_WING_THICKNESS,
    MAX_TAPER_RATIO,
    MAX_WING_ALPHA_DEG,
    MAX_WING_CAMBER,
    MAX_WING_TWIST_DEG,
    MIN_TAPER_RATIO,
    MIN_WING_CAMBER,
    Wing3DParams,
    wing3d_mask,
)
from aero_rl.render_3d import render_3d_triview_frame

Objective3D = Literal["lift_to_drag", "drag"]

_OBS_FLOW_BOUND: float = 10.0
_REWARD_CLIP: float = 10.0
_CD_FLOOR: float = 0.05
_DIVERGENCE_PENALTY: float = -20.0
_MAX_ACTION_DELTA = np.array([0.02, 4.0, 3.0, 0.15], dtype=np.float64)


def _validate_wing3d_args(
    mean_chord: float,
    span: float,
    u_inlet: float,
    reynolds: float,
    objective: str,
    warmup_steps: int,
    n_substeps: int,
    force_avg_window: int,
    force_sample_stride: int,
    max_steps: int,
    render_mode: str | None,
) -> None:
    if objective not in ("lift_to_drag", "drag"):
        raise ValueError(f"Unknown objective {objective!r}; expected 'lift_to_drag' or 'drag'.")
    if render_mode not in (None, "rgb_array"):
        raise ValueError(f"Unsupported render_mode {render_mode!r}; expected None or 'rgb_array'.")
    if mean_chord <= 0.0 or span <= 0.0 or u_inlet <= 0.0 or reynolds <= 0.0:
        raise ValueError("mean_chord, span, u_inlet, and reynolds must all be > 0.")
    if warmup_steps < 1 or n_substeps < 1 or max_steps < 1:
        raise ValueError("warmup_steps, n_substeps, and max_steps must all be >= 1.")
    if not (1 <= force_avg_window <= min(warmup_steps, n_substeps)):
        raise ValueError("force_avg_window must be in [1, min(warmup_steps, n_substeps)].")
    if not (1 <= force_sample_stride <= force_avg_window):
        raise ValueError("force_sample_stride must be in [1, force_avg_window].")


class Wing3DOptEnv(gym.Env[dict[str, NDArray[np.float32]], NDArray[np.float32]]):
    """3D finite-span wing optimization environment powered by the C++23/CUDA D3Q19 solver."""

    metadata: dict[str, Any] = {"render_modes": ["rgb_array"], "render_fps": 12}

    def __init__(
        self,
        nx: int = 96,
        ny: int = 48,
        nz: int = 48,
        mean_chord: float = 18.0,
        span: float = 26.0,
        u_inlet: float = 0.06,
        reynolds: float = 80.0,
        objective: Objective3D = "lift_to_drag",
        backend: str = "cpu",
        warmup_steps: int = 400,
        n_substeps: int = 250,
        force_avg_window: int = 100,
        force_sample_stride: int = 5,
        max_steps: int = 12,
        thickness: float = DEFAULT_WING_THICKNESS,
        reset_flow_on_step: bool = False,
        randomize_init: bool = True,
        render_mode: Literal["rgb_array"] | None = None,
        use_curved_boundary: bool = False,
    ) -> None:
        super().__init__()
        _validate_wing3d_args(
            mean_chord=mean_chord,
            span=span,
            u_inlet=u_inlet,
            reynolds=reynolds,
            objective=objective,
            warmup_steps=warmup_steps,
            n_substeps=n_substeps,
            force_avg_window=force_avg_window,
            force_sample_stride=force_sample_stride,
            max_steps=max_steps,
            render_mode=render_mode,
        )
        self._nx = nx
        self._ny = ny
        self._nz = nz
        self._mean_chord = float(mean_chord)
        self._span = float(span)
        self._u_inlet = float(u_inlet)
        self._rho0 = 1.0
        self._thickness = float(thickness)
        self._objective: Objective3D = objective
        self._warmup_steps = warmup_steps
        self._n_substeps = n_substeps
        self._force_avg_window = force_avg_window
        self._force_sample_stride = force_sample_stride
        self._max_steps = max_steps
        self._reset_flow_on_step = reset_flow_on_step
        self._randomize_init = randomize_init
        self.render_mode = render_mode
        self._use_curved_boundary = bool(use_curved_boundary)

        self._x_pivot = 0.28 * nx
        self._y_pivot = 0.5 * (ny - 1)
        self._z_mid = nz // 2
        self._y_mid = ny // 2
        self._x_wake = min(nx - 3, max(2, int(round(self._x_pivot + 1.5 * self._mean_chord))))
        nu = (self._u_inlet * self._mean_chord) / float(reynolds)
        cfg = SolverConfig(
            nx=nx,
            ny=ny,
            nz=nz,
            nu=nu,
            u_inlet=self._u_inlet,
            rho0=self._rho0,
            collision=CollisionModel.TRT,
            trt_magic=0.25,
            boundary=BoundaryCondition.ChannelFreeSlip,
        )
        self._solver = create_solver(backend, cfg)
        self._define_spaces()
        self._params = Wing3DParams()
        self._mask: NDArray[np.uint8] | None = None
        self._planform_area = self._span * self._mean_chord
        self._ep_step = 0

    def _define_spaces(self) -> None:
        self._param_low = np.array(
            [MIN_WING_CAMBER, -MAX_WING_ALPHA_DEG, -MAX_WING_TWIST_DEG, MIN_TAPER_RATIO],
            dtype=np.float32,
        )
        self._param_high = np.array(
            [MAX_WING_CAMBER, MAX_WING_ALPHA_DEG, MAX_WING_TWIST_DEG, MAX_TAPER_RATIO],
            dtype=np.float32,
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        b = _OBS_FLOW_BOUND
        # Compact 3-slice orthogonal observation (~221 KB vs 4.4 MB full 3D volume).
        self.observation_space = spaces.Dict({
            "xy_mid": spaces.Box(-b, b, shape=(5, self._ny, self._nx), dtype=np.float32),
            "xz_mid": spaces.Box(-b, b, shape=(5, self._nz, self._nx), dtype=np.float32),
            "yz_wake": spaces.Box(-b, b, shape=(4, self._nz, self._ny), dtype=np.float32),
            "params": spaces.Box(self._param_low, self._param_high, dtype=np.float32),
        })

    def _sample_initial_params(self) -> Wing3DParams:
        if not self._randomize_init:
            return Wing3DParams()
        rng = self.np_random
        return Wing3DParams(
            m=float(rng.uniform(0.0, 0.04)),
            alpha_deg=float(rng.uniform(-6.0, 6.0)),
            twist_deg=float(rng.uniform(-4.0, 4.0)),
            taper_ratio=float(rng.uniform(0.65, 1.0)),
        )

    def _params_vec(self) -> NDArray[np.float32]:
        p = self._params
        vec = np.array([p.m, p.alpha_deg, p.twist_deg, p.taper_ratio], dtype=np.float32)
        return np.clip(vec, self._param_low, self._param_high)

    def _update_mask(self, reset_solver: bool) -> None:
        self._mask, self._planform_area = wing3d_mask(
            self._nx, self._ny, self._nz, self._mean_chord, self._span,
            self._x_pivot, self._y_pivot, params=self._params, thickness=self._thickness,
        )
        self._solver.set_obstacle_mask(self._mask)
        if self._use_curved_boundary:
            coords, dirs, qs = wing3d_curved_links(
                self._mask, self._mean_chord, self._span,
                self._x_pivot, self._y_pivot, params=self._params, thickness=self._thickness,
            )
            if coords.shape[0] > 0:
                self._solver.set_curved_boundary_links(coords, dirs, qs)
        if reset_solver:
            self._solver.reset()

    def _advance_and_sample_forces(self, total_steps: int) -> tuple[float, float, float]:
        # Settle initial transients before strided trailing-window averaging (limits GPU syncs).
        stats = self._solver.step_and_sample_forces(
            total_steps, self._force_avg_window, self._force_sample_stride
        )
        if stats.diverged or stats.sample_count == 0:
            return 0.0, 0.0, 0.0
        return stats.fx_mean, stats.fy_mean, stats.fz_mean

    def _compute_aero_and_reward(
        self,
        fx: float,
        fy: float,
        fz: float,
    ) -> tuple[float, float, float, float, bool]:
        if self._solver.is_diverged() or not all(np.isfinite(v) for v in (fx, fy, fz)):
            return 0.0, 0.0, 0.0, _DIVERGENCE_PENALTY, True

        q_inf = 0.5 * self._rho0 * (self._u_inlet**2) * self._planform_area
        cd = fx / q_inf
        cl = fy / q_inf
        cs = fz / q_inf
        if not all(np.isfinite(v) for v in (cd, cl, cs)):
            return 0.0, 0.0, 0.0, _DIVERGENCE_PENALTY, True

        if self._objective == "lift_to_drag":
            raw = cl / max(cd, _CD_FLOOR)
        else:
            raw = -cd
        reward = float(np.clip(raw, -_REWARD_CLIP, _REWARD_CLIP))
        return cd, cl, cs, reward, False

    def _pack_slice(self, arrays: tuple[NDArray[np.floating], ...]) -> NDArray[np.float32]:
        out = np.empty((len(arrays), *arrays[0].shape), dtype=np.float32)
        for i, arr in enumerate(arrays):
            out[i] = arr
        if self._solver.is_diverged() or not np.all(np.isfinite(out)):
            np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(out, -_OBS_FLOW_BOUND, _OBS_FLOW_BOUND, out=out)
        return out

    def _build_observation(self) -> dict[str, NDArray[np.float32]]:
        assert self._mask is not None
        rho = self._solver.density()
        ux = self._solver.velocity_x()
        uy = self._solver.velocity_y()
        uz = self._solver.velocity_z()
        inv_u = np.float32(1.0 / self._u_inlet)
        r0 = np.float32(self._rho0)
        zm = self._z_mid
        ym = self._y_mid
        xw = self._x_wake

        # Slice directly from zero-copy C++ views into small owned float32 buffers (no 3D copy).
        xy = self._pack_slice(
            (
                rho[zm] - r0,
                ux[zm] * inv_u,
                uy[zm] * inv_u,
                uz[zm] * inv_u,
                self._mask[zm],
            )
        )
        xz = self._pack_slice(
            (
                rho[:, ym] - r0,
                ux[:, ym] * inv_u,
                uy[:, ym] * inv_u,
                uz[:, ym] * inv_u,
                self._mask[:, ym],
            )
        )
        yz = self._pack_slice(
            (
                rho[:, :, xw] - r0,
                ux[:, :, xw] * inv_u,
                uy[:, :, xw] * inv_u,
                uz[:, :, xw] * inv_u,
            )
        )
        return {
            "xy_mid": xy,
            "xz_mid": xz,
            "yz_wake": yz,
            "params": self._params_vec(),
        }

    def flow_gpu_tensor(self) -> Any:
        """Export full 3D (4, nz, ny, nx) flow tensor via zero-copy 3D DLPack (lazy torch import).

        Returns an owned PyTorch tensor (CUDA when backend='cuda', CPU otherwise) with channels
        [rho, ux, uy, uz] ready for GPU-native 3D CNN policies without PCIe host roundtrips.
        """
        import torch

        views = (
            self._solver.density_device(),
            self._solver.velocity_x_device(),
            self._solver.velocity_y_device(),
            self._solver.velocity_z_device(),
        )
        return torch.stack([torch.from_dlpack(v) for v in views], dim=0)

    def _build_info(
        self,
        fx: float,
        fy: float,
        fz: float,
        cd: float,
        cl: float,
        cs: float,
        diverged: bool,
    ) -> dict[str, Any]:
        p = self._params
        return {
            "cd": float(cd),
            "cl": float(cl),
            "cs": float(cs),
            "lift_to_drag": float(cl / max(cd, _CD_FLOOR)) if not diverged else 0.0,
            "planform_area": float(self._planform_area),
            "fx": 0.0 if diverged else float(fx),
            "fy": 0.0 if diverged else float(fy),
            "fz": 0.0 if diverged else float(fz),
            "params": {
                "m": p.m,
                "alpha_deg": p.alpha_deg,
                "twist_deg": p.twist_deg,
                "taper_ratio": p.taper_ratio,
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

        fx, fy, fz = self._advance_and_sample_forces(self._warmup_steps)
        cd, cl, cs, _, diverged = self._compute_aero_and_reward(fx, fy, fz)
        return self._build_observation(), self._build_info(fx, fy, fz, cd, cl, cs, diverged)

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[dict[str, NDArray[np.float32]], float, bool, bool, dict[str, Any]]:
        if self._mask is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        act = np.asarray(action, dtype=np.float32)
        if act.shape != (4,):
            raise ValueError(f"Action must have shape (4,), got {act.shape}.")
        act = np.clip(act, -1.0, 1.0)

        # Clip physical parameters in float64 to avoid float32 boundary drift.
        p = self._params
        d = _MAX_ACTION_DELTA
        self._params = Wing3DParams(
            m=float(np.clip(p.m + float(act[0]) * d[0], MIN_WING_CAMBER, MAX_WING_CAMBER)),
            alpha_deg=float(
                np.clip(p.alpha_deg + float(act[1]) * d[1], -MAX_WING_ALPHA_DEG, MAX_WING_ALPHA_DEG)
            ),
            twist_deg=float(
                np.clip(p.twist_deg + float(act[2]) * d[2], -MAX_WING_TWIST_DEG, MAX_WING_TWIST_DEG)
            ),
            taper_ratio=float(
                np.clip(p.taper_ratio + float(act[3]) * d[3], MIN_TAPER_RATIO, MAX_TAPER_RATIO)
            ),
        )
        self._update_mask(reset_solver=self._reset_flow_on_step)

        fx, fy, fz = self._advance_and_sample_forces(self._n_substeps)
        self._ep_step += 1
        cd, cl, cs, reward, diverged = self._compute_aero_and_reward(fx, fy, fz)
        terminated = diverged
        truncated = (not terminated) and (self._ep_step >= self._max_steps)
        obs = self._build_observation()
        info = self._build_info(fx, fy, fz, cd, cl, cs, diverged)
        return obs, reward, terminated, truncated, info

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode is None:
            return None
        if self._mask is None:
            raise RuntimeError("Environment must be reset() before calling render().")
        return render_3d_triview_frame(
            self._solver.velocity_x(),
            self._solver.velocity_y(),
            self._solver.velocity_z(),
            self._mask,
            z_index=self._z_mid,
            y_index=self._y_mid,
            x_wake=self._x_wake,
        )
