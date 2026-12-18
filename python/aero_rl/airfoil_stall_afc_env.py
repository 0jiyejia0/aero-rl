"""Gymnasium environment for high-AoA stalled airfoil active reattachment flow control."""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from aero_rl._afc_utils import JetProfile, merge_force_stats
from aero_rl._airfoil_afc_utils import (
    DEFAULT_MAX_JET_SPEED_RATIO,
    DEFAULT_SLOT1_X_RANGE,
    DEFAULT_SLOT2_X_RANGE,
    DEFAULT_STALL_BASELINE_WINDOW,
    DEFAULT_STALL_CHORD,
    DEFAULT_STALL_FORCE_STRIDE,
    DEFAULT_STALL_MAX_PHASE,
    DEFAULT_STALL_MAX_STEPS,
    DEFAULT_STALL_NX,
    DEFAULT_STALL_NY,
    DEFAULT_STALL_PARAMS,
    DEFAULT_STALL_RAMP_CHUNKS,
    DEFAULT_STALL_REYNOLDS,
    DEFAULT_STALL_SMAGORINSKY_CS,
    DEFAULT_STALL_SPONGE_STRENGTH,
    DEFAULT_STALL_SPONGE_WIDTH,
    DEFAULT_STALL_SUBSTEPS,
    DEFAULT_STALL_U_INLET,
    DEFAULT_STALL_WARMUP,
    DEFAULT_W_ACT,
    DEFAULT_W_DRAG,
    DEFAULT_W_LIFT,
    DEFAULT_W_RMS,
    STALL_OBS_BOUND,
    ProbeLayout,
    build_stall_info,
    build_znmf_airfoil_dsja,
    compute_stall_reward,
    forces_to_airfoil_coeffs,
    resolve_airfoil_afc_probes,
    validate_airfoil_afc_args,
)
from aero_rl._core import (
    BoundaryCondition,
    CollisionModel,
    ForceStats,
    SolverConfig,
    create_solver,
)
from aero_rl.geometry import AirfoilParams, naca4_mask
from aero_rl.probes import ProbeArray, ProbeField, ProbeHistoryBuffer
from aero_rl.render import RenderField, render_afc_frame

ObsMode = Literal["probes", "full_field"]


class AirfoilStallAFCEnv(gym.Env[Any, NDArray[np.float32]]):
    """High-angle-of-attack stalled airfoil active reattachment control environment.

    Controls an exact discrete-ZNMF dual synthetic-jet actuator (DSJA) placed on the suction
    surface of a NACA 4-digit airfoil (default NACA 0015 at AoA=20 deg, Re_c=1500, RR +
    Smagorinsky LES + East Sponge + 2nd-order Bouzidi curved boundary) to trigger shear-layer
    reattachment, boost lift and L/D, and suppress stall oscillations.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(
        self,
        backend: str = "cpu",
        nx: int = DEFAULT_STALL_NX,
        ny: int = DEFAULT_STALL_NY,
        chord: float = DEFAULT_STALL_CHORD,
        airfoil_params: AirfoilParams | None = None,
        x_pivot: float | None = None,
        y_pivot: float | None = None,
        reynolds: float = DEFAULT_STALL_REYNOLDS,
        u_inlet: float = DEFAULT_STALL_U_INLET,
        smagorinsky_cs: float = DEFAULT_STALL_SMAGORINSKY_CS,
        sponge_width: int = DEFAULT_STALL_SPONGE_WIDTH,
        sponge_strength: float = DEFAULT_STALL_SPONGE_STRENGTH,
        use_curved_boundary: bool = True,
        max_jet_speed_ratio: float = DEFAULT_MAX_JET_SPEED_RATIO,
        slot1_x_range: tuple[float, float] = DEFAULT_SLOT1_X_RANGE,
        slot2_x_range: tuple[float, float] = DEFAULT_SLOT2_X_RANGE,
        jet_profile: JetProfile = "cosine",
        obs_mode: ObsMode = "probes",
        probe_layout: ProbeLayout = "wake",
        probe_coords: NDArray[np.integer] | None = None,
        probe_fields: tuple[ProbeField, ...] | None = None,
        obs_noise_std: float = 0.0,
        history_len: int = 5,
        include_prev_action: bool = True,
        warmup_steps: int = DEFAULT_STALL_WARMUP,
        baseline_window: int = DEFAULT_STALL_BASELINE_WINDOW,
        n_substeps: int = DEFAULT_STALL_SUBSTEPS,
        ramp_chunks: int = DEFAULT_STALL_RAMP_CHUNKS,
        force_sample_stride: int = DEFAULT_STALL_FORCE_STRIDE,
        max_steps: int = DEFAULT_STALL_MAX_STEPS,
        use_snapshot: bool = True,
        randomize_phase: bool = True,
        max_phase_steps: int = DEFAULT_STALL_MAX_PHASE,
        w_lift: float = DEFAULT_W_LIFT,
        w_drag: float = DEFAULT_W_DRAG,
        w_rms: float = DEFAULT_W_RMS,
        w_act: float = DEFAULT_W_ACT,
        render_mode: str | None = None,
        render_field: RenderField = "vorticity",
    ) -> None:
        super().__init__()
        params = DEFAULT_STALL_PARAMS if airfoil_params is None else airfoil_params
        validate_airfoil_afc_args(
            nx=nx,
            ny=ny,
            chord=chord,
            params=params,
            reynolds=reynolds,
            u_inlet=u_inlet,
            smagorinsky_cs=smagorinsky_cs,
            sponge_width=sponge_width,
            sponge_strength=sponge_strength,
            max_jet_speed_ratio=max_jet_speed_ratio,
            slot1_x_range=slot1_x_range,
            slot2_x_range=slot2_x_range,
            jet_profile=jet_profile,
            obs_mode=obs_mode,
            probe_layout=probe_layout,
            obs_noise_std=obs_noise_std,
            history_len=history_len,
            warmup_steps=warmup_steps,
            baseline_window=baseline_window,
            n_substeps=n_substeps,
            ramp_chunks=ramp_chunks,
            force_sample_stride=force_sample_stride,
            max_steps=max_steps,
            max_phase_steps=max_phase_steps,
            w_lift=w_lift,
            w_drag=w_drag,
            w_rms=w_rms,
            w_act=w_act,
            render_mode=render_mode,
        )

        self._nx, self._ny = int(nx), int(ny)
        self._chord = float(chord)
        self._params = params
        self._x_pivot = 0.30 * self._nx if x_pivot is None else float(x_pivot)
        self._y_pivot = 0.5 * (self._ny - 1) if y_pivot is None else float(y_pivot)
        self._u_inlet = float(u_inlet)
        self._rho0 = 1.0
        self._use_curved_boundary = bool(use_curved_boundary)
        self._obs_mode: ObsMode = obs_mode
        self._probe_layout: ProbeLayout = probe_layout
        self._obs_noise_std = float(obs_noise_std)
        self._include_prev_action = bool(include_prev_action)
        self._warmup_steps = int(warmup_steps)
        self._baseline_window = int(baseline_window)
        self._n_substeps = int(n_substeps)
        self._ramp_chunks = int(ramp_chunks)
        self._force_sample_stride = int(force_sample_stride)
        self._max_steps = int(max_steps)
        self._use_snapshot = bool(use_snapshot)
        self._randomize_phase = bool(randomize_phase)
        self._max_phase_steps = int(max_phase_steps)
        self._w_lift, self._w_drag = float(w_lift), float(w_drag)
        self._w_rms, self._w_act = float(w_rms), float(w_act)
        self.render_mode = render_mode
        self._render_field: RenderField = render_field

        self._mask = naca4_mask(
            self._nx, self._ny, self._chord, self._x_pivot, self._y_pivot, self._params
        )
        v_jet_max = float(max_jet_speed_ratio) * self._u_inlet
        self._jets, self._curved_links = build_znmf_airfoil_dsja(
            self._mask,
            self._chord,
            self._x_pivot,
            self._y_pivot,
            self._params,
            slot1_x_range,
            slot2_x_range,
            v_jet_max,
            jet_profile,
            use_curved_boundary=self._use_curved_boundary,
        )

        coords, resolved_fields = resolve_airfoil_afc_probes(
            nx=self._nx,
            ny=self._ny,
            chord=self._chord,
            x_pivot=self._x_pivot,
            y_pivot=self._y_pivot,
            params=self._params,
            mask=self._mask,
            jets=self._jets,
            sponge_width=int(sponge_width),
            probe_coords=probe_coords,
            probe_layout=probe_layout,
            probe_fields=probe_fields,
        )
        self._probes = ProbeArray(
            coords=coords,
            nx=self._nx,
            ny=self._ny,
            mask=self._mask,
            fields=resolved_fields,
            rho0=self._rho0,
            u_inlet=self._u_inlet,
            char_length=self._chord,
        )
        self._history = ProbeHistoryBuffer(self._probes.n_features, history_len=history_len)

        nu = (self._u_inlet * self._chord) / float(reynolds)
        cfg = SolverConfig(
            nx=self._nx,
            ny=self._ny,
            nu=nu,
            u_inlet=self._u_inlet,
            rho0=self._rho0,
            collision=CollisionModel.RR,
            boundary=BoundaryCondition.ChannelFreeSlip,
            smagorinsky_cs=float(smagorinsky_cs),
            sponge_width=int(sponge_width),
            sponge_strength=float(sponge_strength),
        )
        self._solver = create_solver(backend, cfg)
        self._define_spaces()

        self._initialized = False
        self._ep_step = 0
        self._prev_action = 0.0
        self._cl_baseline = 0.0
        self._cd_baseline = 0.0
        self._cl_rms_baseline = 0.0

    @property
    def probes(self) -> ProbeArray:
        return self._probes

    @property
    def mask(self) -> NDArray[np.uint8]:
        return self._mask

    @property
    def slot1_coords(self) -> NDArray[np.intp]:
        return self._jets.slot1_coords

    @property
    def slot2_coords(self) -> NDArray[np.intp]:
        return self._jets.slot2_coords

    @property
    def airfoil_params(self) -> AirfoilParams:
        return self._params

    @property
    def cl_baseline(self) -> float:
        return self._cl_baseline

    @property
    def cd_baseline(self) -> float:
        return self._cd_baseline

    @property
    def cl_rms_baseline(self) -> float:
        return self._cl_rms_baseline

    @property
    def use_curved_boundary(self) -> bool:
        return self._use_curved_boundary

    def _define_spaces(self) -> None:
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        if self._obs_mode == "probes":
            obs_dim = self._history.total_dim + (1 if self._include_prev_action else 0)
            self.observation_space = spaces.Box(
                low=-STALL_OBS_BOUND, high=STALL_OBS_BOUND, shape=(obs_dim,), dtype=np.float32
            )
        else:
            self.observation_space = spaces.Dict(
                {
                    "flow": spaces.Box(
                        low=-STALL_OBS_BOUND,
                        high=STALL_OBS_BOUND,
                        shape=(4, self._ny, self._nx),
                        dtype=np.float32,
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

    def _cold_warmup(self) -> tuple[float, float, float, bool]:
        # set_obstacle_mask clears curved links; upload curved links BEFORE reset() + warmup
        # so the Bouzidi post-collision cache is populated and captured by save_snapshot().
        self._solver.set_obstacle_mask(self._mask)
        if self._curved_links is not None:
            coords, dirs, qs = self._curved_links
            self._solver.set_curved_boundary_links(coords, dirs, qs)
        self._solver.reset()

        win = min(self._baseline_window, self._warmup_steps)
        stride = min(self._force_sample_stride, win)
        stats = self._solver.step_and_sample_forces(self._warmup_steps, win, stride)
        cl_b, cd_b, cl_rms_b, diverged = forces_to_airfoil_coeffs(
            stats.fx_mean,
            stats.fy_mean,
            stats.fy_rms,
            rho0=self._rho0,
            u_inlet=self._u_inlet,
            chord=self._chord,
            is_diverged=self._solver.is_diverged(),
        )
        self._cl_baseline = cl_b
        self._cd_baseline = cd_b
        self._cl_rms_baseline = cl_rms_b
        if not diverged and self._use_snapshot:
            self._solver.save_snapshot()
        return cl_b, cd_b, cl_rms_b, diverged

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
            np.clip(frame, -STALL_OBS_BOUND, STALL_OBS_BOUND, out=frame)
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
        np.clip(flow, -STALL_OBS_BOUND, STALL_OBS_BOUND, out=flow)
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
        tensor = torch.stack([torch.from_dlpack(v) for v in views], dim=0)
        if device_id is not None:
            target = f"cuda:{int(device_id)}"
            if not tensor.is_cuda or tensor.device.index != int(device_id):
                tensor = tensor.to(target)
        return tensor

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
        if cold_reset or not self._use_snapshot or not self._solver.has_snapshot():
            cl_m, cd_m, cl_rms, diverged = self._cold_warmup()
        else:
            self._solver.restore_snapshot()
            self._solver.clear_wall_velocities()
            diverged = self._solver.is_diverged()
            cl_m = 0.0 if diverged else self._cl_baseline
            cd_m = 0.0 if diverged else self._cd_baseline
            cl_rms = 0.0 if diverged else self._cl_rms_baseline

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
                cl_m, cd_m, cl_rms = 0.0, 0.0, 0.0

        self._initialized = True
        obs = self._build_observation(is_reset=True)
        info = build_stall_info(
            cl=cl_m,
            cd=cd_m,
            cl_rms=cl_rms,
            cl_baseline=self._cl_baseline,
            cd_baseline=self._cd_baseline,
            action=self._prev_action,
            use_curved_boundary=self._use_curved_boundary,
            diverged=diverged,
            step_count=int(self._solver.step_count()),
        )
        return obs, info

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
        for idx in range(self._ramp_chunks):
            chunk_steps = base_steps + (1 if idx < rem_steps else 0)
            alpha = (idx + 1) / self._ramp_chunks
            act_c = (1.0 - alpha) * prev_action + alpha * target_action
            self._apply_jet_action(act_c)
            last_applied = act_c
            eff_stride = min(self._force_sample_stride, chunk_steps)
            stats = self._solver.step_and_sample_forces(chunk_steps, chunk_steps, eff_stride)
            chunks.append(stats)
            if stats.diverged:
                break

        self._prev_action = last_applied
        self._ep_step += 1

        fx_m, fy_m, fy_rms = merge_force_stats(chunks)
        cl_m, cd_m, cl_rms, diverged = forces_to_airfoil_coeffs(
            fx_m,
            fy_m,
            fy_rms,
            rho0=self._rho0,
            u_inlet=self._u_inlet,
            chord=self._chord,
            is_diverged=self._solver.is_diverged(),
        )
        reward = compute_stall_reward(
            cl=cl_m,
            cd=cd_m,
            cl_rms=cl_rms,
            cl_baseline=self._cl_baseline,
            cd_baseline=self._cd_baseline,
            action=target_action,
            w_lift=self._w_lift,
            w_drag=self._w_drag,
            w_rms=self._w_rms,
            w_act=self._w_act,
            diverged=diverged,
        )
        terminated = diverged
        truncated = (not terminated) and (self._ep_step >= self._max_steps)
        obs = self._build_observation(is_reset=False)
        info = build_stall_info(
            cl=cl_m,
            cd=cd_m,
            cl_rms=cl_rms,
            cl_baseline=self._cl_baseline,
            cd_baseline=self._cd_baseline,
            action=self._prev_action,
            use_curved_boundary=self._use_curved_boundary,
            diverged=diverged,
            step_count=int(self._solver.step_count()),
        )
        return obs, reward, terminated, truncated, info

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
            top_jet_coords=self._jets.slot1_coords,
            bot_jet_coords=self._jets.slot2_coords,
            top_jet_normal=self._jets.slot1_normal,
            bot_jet_normal=self._jets.slot2_normal,
            jet_action=self._prev_action,
            arrow_scale=0.35 * self._chord,
        )
