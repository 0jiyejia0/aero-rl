"""Gymnasium CFD environment for closed-loop 2D cylinder synthetic-jet active flow control."""

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from aero_rl._afc_dr import (
    GustType,
    SingleSlotBatchedAdapter,
    compute_gust_u_inlet,
    validate_dr_gust_args,
)
from aero_rl._afc_utils import JetProfile, build_znmf_cylinder_jets, merge_force_stats
from aero_rl._core import (
    BoundaryCondition,
    CollisionModel,
    ForceStats,
    SolverConfig,
    create_batched_solver,
    create_solver,
)
from aero_rl.curved_boundary import cylinder_curved_links
from aero_rl.geometry import cylinder_mask
from aero_rl.probes import (
    ProbeArray,
    ProbeField,
    ProbeHistoryBuffer,
    cylinder_surface_probes,
    cylinder_wake_probes,
)
from aero_rl.render import RenderField, render_afc_frame

ObsMode = Literal["probes", "full_field"]
ProbeLayout = Literal["wake", "surface"]

_OBS_BOUND: float = 10.0
_REWARD_CLIP: float = 10.0
_DIVERGENCE_PENALTY: float = -20.0
_SYMMETRY_BREAK_ACTION: float = 1.0
_MAX_SAFE_JET_SPEED: float = 0.45


def _validate_afc_args(
    diameter: float,
    u_inlet: float,
    reynolds: float,
    sponge_width: int,
    sponge_strength: float,
    smagorinsky_cs: float,
    obs_mode: str,
    jet_half_angle_deg: float,
    max_jet_speed_ratio: float,
    jet_profile: str,
    history_len: int,
    warmup_steps: int,
    baseline_window: int,
    n_substeps: int,
    ramp_chunks: int,
    force_sample_stride: int,
    max_steps: int,
    max_phase_steps: int,
    w_lift: float,
    w_act: float,
    render_mode: str | None,
    probe_layout: str = "wake",
    obs_noise_std: float = 0.0,
) -> None:
    if obs_mode not in ("probes", "full_field"):
        raise ValueError(f"Unknown obs_mode {obs_mode!r}; expected 'probes' or 'full_field'.")
    if probe_layout not in ("wake", "surface"):
        raise ValueError(f"Unknown probe_layout {probe_layout!r}; expected 'wake' or 'surface'.")
    if not (np.isfinite(obs_noise_std) and obs_noise_std >= 0.0):
        raise ValueError(f"obs_noise_std must be finite and >= 0, got {obs_noise_std}.")
    if jet_profile not in ("cosine", "uniform"):
        raise ValueError(f"Unknown jet_profile {jet_profile!r}; expected 'cosine' or 'uniform'.")
    if render_mode not in (None, "rgb_array"):
        raise ValueError(f"Unsupported render_mode {render_mode!r}; expected None or 'rgb_array'.")
    if diameter <= 0.0 or u_inlet <= 0.0 or reynolds <= 0.0:
        raise ValueError("diameter, u_inlet, and reynolds must all be > 0.")
    if sponge_width < 0 or not np.isfinite(sponge_strength) or sponge_strength < 0.0:
        raise ValueError("sponge_width must be >= 0 and sponge_strength must be finite and >= 0.")
    if not np.isfinite(smagorinsky_cs) or smagorinsky_cs < 0.0:
        raise ValueError("smagorinsky_cs must be finite and >= 0.")
    if not (0.0 < jet_half_angle_deg <= 45.0):
        raise ValueError(f"jet_half_angle_deg must be in (0, 45], got {jet_half_angle_deg}.")
    v_max = max_jet_speed_ratio * u_inlet
    if not (np.isfinite(v_max) and 0.0 < v_max < _MAX_SAFE_JET_SPEED):
        raise ValueError(
            f"max_jet_speed_ratio * u_inlet must be in (0, {_MAX_SAFE_JET_SPEED}), got {v_max}."
        )
    if min(history_len, warmup_steps, baseline_window, n_substeps, max_steps) < 1:
        raise ValueError("Step counts, baseline_window, and history_len must all be >= 1.")
    if not (1 <= ramp_chunks <= n_substeps) or force_sample_stride < 1 or max_phase_steps < 0:
        raise ValueError("Invalid ramp_chunks, force_sample_stride, or max_phase_steps.")
    if not (np.isfinite(w_lift) and w_lift >= 0.0 and np.isfinite(w_act) and w_act >= 0.0):
        raise ValueError("w_lift and w_act must be finite and >= 0.")


def _resolve_afc_probes(
    *,
    nx: int,
    ny: int,
    cx: float,
    cy: float,
    diameter: float,
    mask: NDArray[np.uint8],
    sponge_width: int,
    probe_coords: NDArray[np.integer] | None,
    probe_layout: ProbeLayout,
    probe_fields: tuple[ProbeField, ...] | None,
) -> tuple[NDArray[np.integer], tuple[ProbeField, ...]]:
    """Resolve probe coordinates and default sensor channels for wake vs. wall-mounted POMDP."""
    x_probe_max = (nx - int(sponge_width) - 2) if sponge_width > 0 else (nx - 2)
    if probe_coords is not None:
        coords = probe_coords
    elif probe_layout == "surface":
        coords = cylinder_surface_probes(
            nx, ny, cx, cy, diameter, mask=mask, margin=1, x_max=max(2, x_probe_max)
        )
    else:
        coords = cylinder_wake_probes(
            nx, ny, cx, cy, diameter, mask=mask, margin=1, x_max=max(2, x_probe_max)
        )

    if probe_fields is not None:
        fields = probe_fields
    elif probe_layout == "surface":
        fields = ("pressure",)
    else:
        fields = ("pressure", "ux", "uy")
    return coords, fields


class CylinderAFCEnv(gym.Env[Any, NDArray[np.float32]]):
    """Closed-loop 2D cylinder vortex-shedding active flow control via +-90 deg ZNMF jets."""

    metadata: dict[str, Any] = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(
        self,
        nx: int = 320,
        ny: int = 128,
        diameter: float = 20.0,
        u_inlet: float = 0.08,
        reynolds: float = 100.0,
        backend: str = "cpu",
        sponge_width: int = 32,
        sponge_strength: float = 0.5,
        smagorinsky_cs: float = 0.0,
        obs_mode: ObsMode = "probes",
        probe_coords: NDArray[np.integer] | None = None,
        probe_fields: tuple[ProbeField, ...] | None = None,
        history_len: int = 1,
        include_prev_action: bool = True,
        jet_half_angle_deg: float = 12.0,
        max_jet_speed_ratio: float = 0.5,
        jet_profile: JetProfile = "cosine",
        warmup_steps: int = 6000,
        baseline_window: int = 1500,
        n_substeps: int = 100,
        ramp_chunks: int = 5,
        force_sample_stride: int = 5,
        max_steps: int = 80,
        randomize_phase: bool = True,
        max_phase_steps: int = 1500,
        use_snapshot: bool = True,
        w_lift: float = 0.2,
        w_act: float = 0.05,
        render_mode: Literal["rgb_array"] | None = None,
        render_field: RenderField = "vorticity",
        probe_layout: ProbeLayout = "wake",
        obs_noise_std: float = 0.0,
        use_curved_boundary: bool = False,
        collision: CollisionModel = CollisionModel.TRT,
        gust_amp: float = 0.0,
        gust_period_steps: int = 20,
        gust_type: GustType = "sine",
        enable_variable_inlet: bool = False,
    ) -> None:
        super().__init__()
        _validate_afc_args(
            diameter=diameter, u_inlet=u_inlet, reynolds=reynolds,
            sponge_width=sponge_width, sponge_strength=sponge_strength,
            smagorinsky_cs=smagorinsky_cs, obs_mode=obs_mode,
            jet_half_angle_deg=jet_half_angle_deg,
            max_jet_speed_ratio=max_jet_speed_ratio, jet_profile=jet_profile,
            history_len=history_len, warmup_steps=warmup_steps,
            baseline_window=baseline_window, n_substeps=n_substeps,
            ramp_chunks=ramp_chunks, force_sample_stride=force_sample_stride,
            max_steps=max_steps, max_phase_steps=max_phase_steps,
            w_lift=w_lift, w_act=w_act, render_mode=render_mode,
            probe_layout=probe_layout, obs_noise_std=obs_noise_std,
        )
        validate_dr_gust_args(
            reynolds_range=None,
            gust_amp=gust_amp,
            gust_period_steps=gust_period_steps,
            gust_type=gust_type,
            u_inlet=u_inlet,
        )
        self._nx, self._ny = int(nx), int(ny)
        self._diameter = float(diameter)
        self._u_inlet = float(u_inlet)
        self._current_u_inlet = float(u_inlet)
        self._rho0 = 1.0
        self._obs_mode: ObsMode = obs_mode
        self._probe_layout: ProbeLayout = probe_layout
        self._obs_noise_std = float(obs_noise_std)
        self._use_curved_boundary = bool(use_curved_boundary)
        self._gust_amp = float(gust_amp)
        self._gust_period_steps = int(gust_period_steps)
        self._gust_type: GustType = gust_type
        self._gust_phase = 0.0
        self._variable_inlet = bool(enable_variable_inlet) or (self._gust_amp > 0.0)
        self._include_prev_action = bool(include_prev_action)
        self._warmup_steps = int(warmup_steps)
        self._baseline_window = int(baseline_window)
        self._n_substeps = int(n_substeps)
        self._ramp_chunks = int(ramp_chunks)
        self._force_sample_stride = int(force_sample_stride)
        self._max_steps = int(max_steps)
        self._randomize_phase = bool(randomize_phase)
        self._max_phase_steps = int(max_phase_steps)
        self._use_snapshot = bool(use_snapshot)
        self._w_lift, self._w_act = float(w_lift), float(w_act)
        self.render_mode = render_mode
        self._render_field: RenderField = render_field

        # Exact vertical center cy = 0.5 * (ny - 1) enforces bit-exact mirror symmetry for ZNMF.
        self._cx = 0.20 * self._nx
        self._cy = 0.5 * (self._ny - 1)
        self._mask = cylinder_mask(self._nx, self._ny, self._cx, self._cy, 0.5 * self._diameter)
        self._curved_links = (
            cylinder_curved_links(self._mask, self._cx, self._cy, 0.5 * self._diameter)
            if self._use_curved_boundary
            else None
        )
        v_jet_max = float(max_jet_speed_ratio) * self._u_inlet
        self._jets = build_znmf_cylinder_jets(
            self._mask, self._cx, self._cy, float(jet_half_angle_deg), v_jet_max, jet_profile
        )

        coords, resolved_fields = _resolve_afc_probes(
            nx=self._nx,
            ny=self._ny,
            cx=self._cx,
            cy=self._cy,
            diameter=self._diameter,
            mask=self._mask,
            sponge_width=int(sponge_width),
            probe_coords=probe_coords,
            probe_layout=probe_layout,
            probe_fields=probe_fields,
        )
        self._probes = ProbeArray(
            coords=coords, nx=self._nx, ny=self._ny, mask=self._mask,
            fields=resolved_fields, rho0=self._rho0, u_inlet=self._u_inlet,
            char_length=self._diameter,
        )
        self._history = ProbeHistoryBuffer(self._probes.n_features, history_len=history_len)

        nu = (self._u_inlet * self._diameter) / float(reynolds)
        cfg = SolverConfig(
            nx=self._nx, ny=self._ny, nu=nu, u_inlet=self._u_inlet, rho0=self._rho0,
            collision=collision, trt_magic=0.25,
            boundary=BoundaryCondition.ChannelFreeSlip,
            smagorinsky_cs=float(smagorinsky_cs),
            sponge_width=int(sponge_width), sponge_strength=float(sponge_strength),
        )
        self._solver: Any = (
            SingleSlotBatchedAdapter(create_batched_solver(backend, cfg, 1))
            if self._variable_inlet
            else create_solver(backend, cfg)
        )
        self._define_spaces()

        self._initialized = False
        self._ep_step = 0
        self._prev_action = 0.0
        self._cd_baseline = 0.0
        self._cl_rms_baseline = 0.0
        self._reset_cl_mean = 0.0

    @property
    def probes(self) -> ProbeArray:
        return self._probes

    @property
    def mask(self) -> NDArray[np.uint8]:
        return self._mask

    @property
    def top_jet_coords(self) -> NDArray[np.intp]:
        return self._jets.top_coords

    @property
    def bot_jet_coords(self) -> NDArray[np.intp]:
        return self._jets.bot_coords

    @property
    def cd_baseline(self) -> float:
        return self._cd_baseline

    @property
    def cl_rms_baseline(self) -> float:
        return self._cl_rms_baseline

    def set_inlet_velocity(self, u_inlet: float) -> None:
        """Dynamically update inlet velocity (requires gust_amp>0 or enable_variable_inlet)."""
        if not self._variable_inlet:
            raise RuntimeError(
                "set_inlet_velocity requires gust_amp > 0 or enable_variable_inlet=True."
            )
        self._solver.set_inlet_velocity(float(u_inlet))
        self._current_u_inlet = float(u_inlet)

    def _define_spaces(self) -> None:
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        if self._obs_mode == "probes":
            obs_dim = self._history.total_dim + (1 if self._include_prev_action else 0)
            self.observation_space = spaces.Box(
                low=-_OBS_BOUND, high=_OBS_BOUND, shape=(obs_dim,), dtype=np.float32
            )
        else:
            self.observation_space = spaces.Dict(
                {
                    "flow": spaces.Box(
                        low=-_OBS_BOUND, high=_OBS_BOUND,
                        shape=(4, self._ny, self._nx), dtype=np.float32,
                    ),
                    "state": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
                }
            )

    def _apply_jet_action(self, action_val: float) -> None:
        if action_val == 0.0:
            self._solver.clear_wall_velocities()
            return
        scale = np.float32(action_val)
        self._solver.set_wall_velocity_cells(
            self._jets.flat_indices,
            scale * self._jets.ux_unit,
            scale * self._jets.uy_unit,
        )

    def _forces_to_coeffs(
        self,
        fx_mean: float,
        fy_mean: float,
        fy_rms: float,
        u_ref: float | None = None,
    ) -> tuple[float, float, float, bool]:
        vals = (fx_mean, fy_mean, fy_rms)
        if self._solver.is_diverged() or not all(np.isfinite(v) for v in vals):
            return 0.0, 0.0, 0.0, True
        u_eff = self._u_inlet if u_ref is None else float(u_ref)
        q_inf = 0.5 * self._rho0 * (u_eff**2) * self._diameter
        cd, cl, cl_rms = fx_mean / q_inf, fy_mean / q_inf, fy_rms / q_inf
        if not (np.isfinite(cd) and np.isfinite(cl) and np.isfinite(cl_rms)):
            return 0.0, 0.0, 0.0, True
        # Round to 11 decimals (4 orders finer than float32 solver precision) to suppress ~1e-15
        # OpenMP reduction-order jitter that trips Gymnasium check_env's exact float `==` check.
        return round(float(cd), 11), round(float(cl), 11), round(float(cl_rms), 11), False

    def _cold_warmup(self) -> tuple[float, float, float, bool]:
        if self._variable_inlet:
            self.set_inlet_velocity(self._u_inlet)
        self._solver.reset()
        self._solver.set_obstacle_mask(self._mask)
        if self._curved_links is not None and self._curved_links[0].shape[0] > 0:
            self._solver.set_curved_boundary_links(*self._curved_links)
        if self._warmup_steps >= 20:
            pulse_steps = min(200, max(1, self._warmup_steps // 10))
            self._apply_jet_action(_SYMMETRY_BREAK_ACTION)
            self._solver.step(pulse_steps)
            self._solver.clear_wall_velocities()
            rem_steps = self._warmup_steps - pulse_steps
        else:
            rem_steps = self._warmup_steps

        win = min(self._baseline_window, rem_steps)
        stride = min(self._force_sample_stride, win)
        stats = self._solver.step_and_sample_forces(rem_steps, win, stride)
        cd_b, cl_b, cl_rms_b, diverged = self._forces_to_coeffs(
            stats.fx_mean, stats.fy_mean, stats.fy_rms
        )
        self._cd_baseline = cd_b
        self._cl_rms_baseline = cl_rms_b
        self._reset_cl_mean = cl_b
        if not diverged and self._use_snapshot:
            self._solver.save_snapshot()
        return cd_b, cl_b, cl_rms_b, diverged

    def _build_observation(self, *, is_reset: bool) -> Any:
        if self._obs_mode == "probes":
            frame = self._probes.sample_solver(self._solver)
            diverged = self._solver.is_diverged()
            if diverged or not np.all(np.isfinite(frame)):
                np.nan_to_num(frame, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            if self._obs_noise_std > 0.0 and not diverged:
                frame = frame + self.np_random.normal(
                    0.0, self._obs_noise_std, size=frame.shape
                ).astype(np.float32)
            np.clip(frame, -_OBS_BOUND, _OBS_BOUND, out=frame)
            hist = self._history.reset(frame) if is_reset else self._history.push(frame)
            if not self._include_prev_action:
                return hist
            out = np.empty(hist.size + 1, dtype=np.float32)
            out[:-1] = hist
            out[-1] = np.float32(self._prev_action)
            return out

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
        np.clip(flow, -_OBS_BOUND, _OBS_BOUND, out=flow)
        state = np.array([self._prev_action], dtype=np.float32)
        return {"flow": flow, "state": state}

    def flow_gpu_tensor(self, device_id: int | None = None) -> Any:
        """Export (3, ny, nx) [rho, ux, uy] tensor via zero-copy 2D DLPack (lazy torch import)."""
        import torch

        views = (
            self._solver.density_device(),
            self._solver.velocity_x_device(),
            self._solver.velocity_y_device(),
        )
        tensor = torch.stack(
            [torch.from_dlpack(v).squeeze(0) for v in views], dim=0
        )
        if device_id is not None:
            target = f"cuda:{int(device_id)}"
            if not tensor.is_cuda or tensor.device.index != int(device_id):
                tensor = tensor.to(target)
        return tensor

    def _build_info(
        self, cd_m: float, cl_m: float, cl_rms: float, diverged: bool
    ) -> dict[str, Any]:
        drag_red_pct = (
            100.0 * (self._cd_baseline - cd_m) / self._cd_baseline
            if (not diverged and self._cd_baseline > 1e-12)
            else 0.0
        )
        return {
            "cd_mean": float(cd_m),
            "cl_mean": float(cl_m),
            "cl_rms": float(cl_rms),
            "cd_baseline": float(self._cd_baseline),
            "cl_rms_baseline": float(self._cl_rms_baseline),
            "drag_reduction_pct": float(drag_red_pct),
            "jet_action": float(self._prev_action),
            "u_inlet": float(self._current_u_inlet),
            "diverged": bool(diverged),
            "step_count": int(self._solver.step_count()),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        cold_reset = bool(opts.get("cold_reset", False))

        self._ep_step = 0
        self._prev_action = 0.0
        self._current_u_inlet = self._u_inlet
        self._gust_phase = float(opts.get("gust_phase", 0.0))
        if cold_reset or not self._use_snapshot or not self._solver.has_snapshot():
            cd_m, cl_m, cl_rms, diverged = self._cold_warmup()
        else:
            if self._variable_inlet:
                self.set_inlet_velocity(self._u_inlet)
            self._solver.restore_snapshot()
            self._solver.clear_wall_velocities()
            diverged = self._solver.is_diverged()
            cd_m = 0.0 if diverged else self._cd_baseline
            cl_m = 0.0 if diverged else self._reset_cl_mean
            cl_rms = 0.0 if diverged else self._cl_rms_baseline

        # Apply identical phase advance after both initial warmup and snapshot restore
        # so consecutive reset(seed=s) calls are strictly bit-for-bit reproducible.
        phase_override = opts.get("phase_steps")
        if phase_override is not None:
            phase_steps = int(phase_override)
        elif self._randomize_phase and self._max_phase_steps > 0:
            phase_steps = int(self.np_random.integers(0, self._max_phase_steps + 1))
        else:
            phase_steps = 0
        if phase_steps < 0:
            raise ValueError(f"phase_steps must be >= 0, got {phase_steps}.")
        if not diverged and phase_steps > 0:
            self._solver.step(phase_steps)
            if self._solver.is_diverged():
                diverged = True
                cd_m, cl_m, cl_rms = 0.0, 0.0, 0.0
        if not diverged and self._gust_amp > 0.0:
            u_init = float(
                compute_gust_u_inlet(
                    self._u_inlet, self._gust_amp, self._gust_period_steps,
                    self._gust_type, 0.0, self._gust_phase,
                )
            )
            self.set_inlet_velocity(u_init)

        self._initialized = True
        obs = self._build_observation(is_reset=True)
        return obs, self._build_info(cd_m, cl_m, cl_rms, diverged)

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if not self._initialized:
            raise RuntimeError("Environment must be reset() before calling step().")
        act = np.asarray(action, dtype=np.float64)
        if act.shape != (1,):
            raise ValueError(f"Action must have shape (1,), got {act.shape}.")
        if not np.isfinite(act[0]):
            raise ValueError(f"Action must be finite, got {act[0]}.")
        target_action = float(np.clip(act[0], -1.0, 1.0))

        base_steps, rem_steps = divmod(self._n_substeps, self._ramp_chunks)
        prev_action = self._prev_action
        chunks: list[ForceStats] = []
        last_applied = prev_action
        u_w_sum = 0.0
        w_sum = 0.0
        for idx in range(self._ramp_chunks):
            chunk_steps = base_steps + (1 if idx < rem_steps else 0)
            alpha = (idx + 1) / self._ramp_chunks
            if self._gust_amp > 0.0:
                step_pos = (
                    self._ep_step + alpha
                    if (self._gust_type == "sine" or self._gust_period_steps > 12)
                    else float(self._ep_step)
                )
                u_now = float(
                    compute_gust_u_inlet(
                        self._u_inlet, self._gust_amp, self._gust_period_steps,
                        self._gust_type, step_pos, self._gust_phase,
                    )
                )
                self.set_inlet_velocity(u_now)
            act_c = (1.0 - alpha) * prev_action + alpha * target_action
            self._apply_jet_action(act_c)
            last_applied = act_c
            eff_stride = min(self._force_sample_stride, chunk_steps)
            stats = self._solver.step_and_sample_forces(chunk_steps, chunk_steps, eff_stride)
            chunks.append(stats)
            if self._variable_inlet:
                u_w_sum += float(chunk_steps) * float(self._current_u_inlet)
                w_sum += float(chunk_steps)
            if stats.diverged:
                break

        self._prev_action = last_applied
        self._ep_step += 1

        fx_m, fy_m, fy_rms = merge_force_stats(chunks)
        u_ref = float(u_w_sum / w_sum) if (self._variable_inlet and w_sum > 0.0) else None
        cd_m, cl_m, cl_rms, diverged = self._forces_to_coeffs(fx_m, fy_m, fy_rms, u_ref=u_ref)
        if diverged:
            reward = _DIVERGENCE_PENALTY
        else:
            raw_r = (
                (self._cd_baseline - cd_m)
                - self._w_lift * abs(cl_m)
                - self._w_act * (target_action**2)
            )
            reward = float(np.clip(raw_r, -_REWARD_CLIP, _REWARD_CLIP))

        terminated = diverged
        truncated = (not terminated) and (self._ep_step >= self._max_steps)
        obs = self._build_observation(is_reset=False)
        return obs, reward, terminated, truncated, self._build_info(cd_m, cl_m, cl_rms, diverged)

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode is None:
            return None
        if not self._initialized:
            raise RuntimeError("Environment must be reset() before calling render().")
        return render_afc_frame(
            self._solver.velocity_x(),
            self._solver.velocity_y(),
            self._mask,
            field=self._render_field,
            probe_coords=self._probes.coords,
            top_jet_coords=self._jets.top_coords,
            bot_jet_coords=self._jets.bot_coords,
            jet_action=self._prev_action,
            arrow_scale=0.6 * self._diameter,
        )
