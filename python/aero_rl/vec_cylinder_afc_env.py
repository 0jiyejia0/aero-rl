"""Vectorized single-process Gymnasium CFD environment for 2D cylinder active flow control."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.vector.utils import batch_space
from numpy.typing import NDArray

from aero_rl._afc_dr import GustType, compute_gust_u_inlet, validate_dr_gust_args
from aero_rl._afc_utils import (
    BatchedProbeObserver,
    JetProfile,
    PrivilegedStateObserver,
    build_znmf_cylinder_jets,
    merge_force_stats,
)
from aero_rl._core import (
    BoundaryCondition,
    CollisionModel,
    ForceStats,
    SolverConfig,
    create_batched_solver,
)
from aero_rl.curved_boundary import cylinder_curved_links
from aero_rl.cylinder_afc_env import (
    _DIVERGENCE_PENALTY,
    _OBS_BOUND,
    _REWARD_CLIP,
    _SYMMETRY_BREAK_ACTION,
    ProbeLayout,
    _resolve_afc_probes,
    _validate_afc_args,
)
from aero_rl.geometry import cylinder_mask
from aero_rl.probes import ProbeArray, ProbeField, cylinder_wake_probes


class VectorizedCylinderAFCEnv(gym.vector.VectorEnv):
    """Batched 2D cylinder ZNMF active flow control environment backed by IBatchedSolver.

    Provides both standard NumPy Gymnasium VectorEnv API (`reset`/`step`, SAME_STEP autoreset)
    and zero-full-field-PCIe GPU-Native DLPack API (`reset_gpu`/`step_gpu`/`probe_obs_gpu`).
    """

    metadata: dict[str, Any] = {"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP}

    def __init__(
        self,
        num_envs: int = 16,
        nx: int = 320,
        ny: int = 128,
        diameter: float = 20.0,
        u_inlet: float = 0.08,
        reynolds: float = 100.0,
        backend: str = "cpu",
        sponge_width: int = 32,
        sponge_strength: float = 0.5,
        smagorinsky_cs: float = 0.0,
        probe_coords: NDArray[np.integer] | None = None,
        probe_fields: tuple[ProbeField, ...] | None = None,
        history_len: int = 2,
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
        max_phase_steps: int = 1300,
        reset_phase_steps: int | None = None,
        w_lift: float = 0.2,
        w_act: float = 0.05,
        probe_layout: ProbeLayout = "wake",
        obs_noise_std: float = 0.0,
        return_privileged_state: bool = False,
        use_curved_boundary: bool = False,
        collision: CollisionModel | None = None,
        reynolds_range: tuple[float, float] | None = None,
        gust_amp: float = 0.0,
        gust_period_steps: int = 20,
        gust_type: GustType = "sine",
    ) -> None:
        if int(num_envs) < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}.")
        _validate_afc_args(
            diameter=diameter, u_inlet=u_inlet, reynolds=reynolds,
            sponge_width=sponge_width, sponge_strength=sponge_strength,
            smagorinsky_cs=smagorinsky_cs, obs_mode="probes",
            jet_half_angle_deg=jet_half_angle_deg,
            max_jet_speed_ratio=max_jet_speed_ratio, jet_profile=jet_profile,
            history_len=history_len, warmup_steps=warmup_steps,
            baseline_window=baseline_window, n_substeps=n_substeps,
            ramp_chunks=ramp_chunks, force_sample_stride=force_sample_stride,
            max_steps=max_steps, max_phase_steps=max_phase_steps,
            w_lift=w_lift, w_act=w_act, render_mode=None,
            probe_layout=probe_layout, obs_noise_std=obs_noise_std,
        )
        validate_dr_gust_args(
            reynolds_range=reynolds_range,
            gust_amp=gust_amp,
            gust_period_steps=gust_period_steps,
            gust_type=gust_type,
            u_inlet=u_inlet,
        )
        if reset_phase_steps is not None and int(reset_phase_steps) < 0:
            raise ValueError(f"reset_phase_steps must be >= 0, got {reset_phase_steps}.")

        self.num_envs = int(num_envs)
        self._nx, self._ny = int(nx), int(ny)
        self._diameter = float(diameter)
        self._u_inlet = float(u_inlet)
        self._rho0 = 1.0
        self._probe_layout: ProbeLayout = probe_layout
        self._obs_noise_std = float(obs_noise_std)
        self._use_curved_boundary = bool(use_curved_boundary)
        self._reynolds_range = (
            None if reynolds_range is None else (float(reynolds_range[0]), float(reynolds_range[1]))
        )
        self._nominal_reynolds = (
            float(np.sqrt(self._reynolds_range[0] * self._reynolds_range[1]))
            if self._reynolds_range is not None
            else float(reynolds)
        )
        self._gust_amp = float(gust_amp)
        self._gust_period_steps = int(gust_period_steps)
        self._gust_type: GustType = gust_type
        self._history_len = int(history_len)
        self._include_prev_action = bool(include_prev_action)
        self._warmup_steps = int(warmup_steps)
        self._baseline_window = int(baseline_window)
        self._n_substeps = int(n_substeps)
        self._ramp_chunks = int(ramp_chunks)
        self._force_sample_stride = int(force_sample_stride)
        self._max_steps = int(max_steps)
        self._randomize_phase = bool(randomize_phase)
        self._max_phase_steps = int(max_phase_steps)
        self._reset_phase_steps = (
            self._max_phase_steps if reset_phase_steps is None else int(reset_phase_steps)
        )
        self._w_lift, self._w_act = float(w_lift), float(w_act)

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

        nu = (self._u_inlet * self._diameter) / self._nominal_reynolds
        resolved_collision = (
            (CollisionModel.RR if self._reynolds_range is not None else CollisionModel.TRT)
            if collision is None
            else collision
        )
        cfg = SolverConfig(
            nx=self._nx, ny=self._ny, nu=nu, u_inlet=self._u_inlet, rho0=self._rho0,
            collision=resolved_collision, trt_magic=0.25,
            boundary=BoundaryCondition.ChannelFreeSlip,
            smagorinsky_cs=float(smagorinsky_cs),
            sponge_width=int(sponge_width), sponge_strength=float(sponge_strength),
        )
        self._solver = create_batched_solver(backend, cfg, self.num_envs)

        obs_dim = self._history_len * self._probes.n_features + (
            1 if self._include_prev_action else 0
        )
        self.single_action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.single_observation_space = spaces.Box(
            low=-_OBS_BOUND, high=_OBS_BOUND, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)

        self._initialized = False
        self._ep_steps = np.zeros(self.num_envs, dtype=np.int64)
        self._ep_returns = np.zeros(self.num_envs, dtype=np.float64)
        self._prev_action = np.zeros(self.num_envs, dtype=np.float64)
        self._observer = BatchedProbeObserver(
            probes=self._probes,
            num_envs=self.num_envs,
            history_len=self._history_len,
            include_prev_action=self._include_prev_action,
            obs_bound=_OBS_BOUND,
            obs_noise_std=self._obs_noise_std,
        )
        self._return_privileged_state = bool(return_privileged_state)
        self._priv_observer: PrivilegedStateObserver | None = None
        if self._return_privileged_state:
            x_probe_max = (
                (self._nx - int(sponge_width) - 2) if int(sponge_width) > 0 else (self._nx - 2)
            )
            wake_coords = cylinder_wake_probes(
                self._nx, self._ny, self._cx, self._cy, self._diameter,
                mask=self._mask, margin=1, x_max=max(2, x_probe_max),
            )
            wake_probes = ProbeArray(
                coords=wake_coords, nx=self._nx, ny=self._ny, mask=self._mask,
                fields=("pressure", "ux", "uy"), rho0=self._rho0,
                u_inlet=self._u_inlet, char_length=self._diameter,
            )
            self._priv_observer = PrivilegedStateObserver(
                wake_probes=wake_probes,
                num_envs=self.num_envs,
                include_prev_action=self._include_prev_action,
                obs_bound=_OBS_BOUND,
            )
        self._cd_baseline = 0.0
        self._cl_rms_baseline = 0.0
        self._reset_cl_mean = 0.0
        self._slot_reynolds = np.full(self.num_envs, self._nominal_reynolds, dtype=np.float64)
        self._slot_nu = np.full(self.num_envs, nu, dtype=np.float32)
        self._slot_u_inlet = np.full(self.num_envs, self._u_inlet, dtype=np.float32)
        self._slot_gust_phase = np.zeros(self.num_envs, dtype=np.float64)
        self._slot_cd_baseline = np.zeros(self.num_envs, dtype=np.float64)
        self._re_baseline_grid: NDArray[np.float64] | None = None
        self._cd_baseline_grid: NDArray[np.float64] | None = None
        self._cl_rms_baseline_grid: NDArray[np.float64] | None = None
        self._snap_log_re: NDArray[np.float64] | None = None

    @property
    def probes(self) -> ProbeArray:
        return self._probes

    @property
    def privileged_obs_dim(self) -> int:
        return 0 if self._priv_observer is None else self._priv_observer.privileged_dim

    @property
    def aux_physics_dim(self) -> int:
        return 0 if self._priv_observer is None else self._priv_observer.aux_dim

    @property
    def mask(self) -> NDArray[np.uint8]:
        return self._mask

    @property
    def cd_baseline(self) -> float:
        return self._cd_baseline

    @property
    def cl_rms_baseline(self) -> float:
        return self._cl_rms_baseline

    def _forces_to_coeffs(
        self,
        fx_mean: float,
        fy_mean: float,
        fy_rms: float,
        is_diverged: bool,
        u_ref: float | None = None,
    ) -> tuple[float, float, float, bool]:
        vals = (fx_mean, fy_mean, fy_rms)
        if is_diverged or not all(np.isfinite(v) for v in vals):
            return 0.0, 0.0, 0.0, True
        u_eff = self._u_inlet if u_ref is None else float(u_ref)
        q_inf = 0.5 * self._rho0 * (u_eff**2) * self._diameter
        cd, cl, cl_rms = fx_mean / q_inf, fy_mean / q_inf, fy_rms / q_inf
        if not (np.isfinite(cd) and np.isfinite(cl) and np.isfinite(cl_rms)):
            return 0.0, 0.0, 0.0, True
        return round(float(cd), 11), round(float(cl), 11), round(float(cl_rms), 11), False

    def _apply_jet_actions_batched(self, actions_1d: NDArray[np.float64]) -> None:
        if not np.any(actions_1d != 0.0):
            self._solver.clear_wall_velocities()
            return
        scale = actions_1d.astype(np.float32)[:, None]
        wux = np.ascontiguousarray(scale * self._jets.ux_unit[None, :])
        wuy = np.ascontiguousarray(scale * self._jets.uy_unit[None, :])
        self._solver.set_wall_velocity_cells_batched(self._jets.flat_indices, wux, wuy)

    def _cold_warmup_slot0(self) -> None:
        """Warm up ONLY slot 0 via step_masked, compute baseline via Welford, and snapshot it."""
        self._solver.set_obstacle_mask_all(self._mask)
        if self._curved_links is not None and self._curved_links[0].shape[0] > 0:
            self._solver.set_curved_boundary_links_all(*self._curved_links)
        if self._gust_amp > 0.0:
            self._solver.set_slot_flow_params(None, None)
        self._solver.reset_all()
        slot0 = np.zeros(self.num_envs, dtype=np.uint8)
        slot0[0] = 1

        if self._warmup_steps >= 20:
            pulse_steps = min(200, max(1, self._warmup_steps // 10))
            pulse_act = np.zeros(self.num_envs, dtype=np.float64)
            pulse_act[0] = _SYMMETRY_BREAK_ACTION
            self._apply_jet_actions_batched(pulse_act)
            self._solver.step_masked(slot0, pulse_steps)
            self._solver.clear_wall_velocities()
            rem_steps = self._warmup_steps - pulse_steps
        else:
            rem_steps = self._warmup_steps

        win = min(self._baseline_window, rem_steps)
        stride = min(self._force_sample_stride, win)
        n_samples = win // stride
        settling = rem_steps - n_samples * stride
        if settling > 0:
            self._solver.step_masked(slot0, settling)

        fx_mean = fy_mean = fy_m2 = 0.0
        for k in range(1, n_samples + 1):
            self._solver.step_masked(slot0, stride)
            if self._solver.diverged_flags()[0]:
                break
            f0 = self._solver.compute_forces()[0]
            inv_k = 1.0 / k
            dx = f0.fx - fx_mean
            fx_mean += dx * inv_k
            dy = f0.fy - fy_mean
            fy_mean += dy * inv_k
            fy_m2 += dy * (f0.fy - fy_mean)

        div0 = bool(self._solver.diverged_flags()[0])
        fy_rms = float(np.sqrt(max(0.0, fy_m2 / max(1, n_samples))))
        cd_b, cl_b, cl_rms_b, div0 = self._forces_to_coeffs(fx_mean, fy_mean, fy_rms, div0)
        self._cd_baseline = cd_b
        self._cl_rms_baseline = cl_rms_b
        self._reset_cl_mean = cl_b
        self._slot_cd_baseline.fill(cd_b)
        self._snap_log_re = None
        if not div0:
            self._solver.save_snapshot_from_env(0)

    def _cold_warmup_dr(self) -> None:
        """Warm up all B slots in parallel across log-spaced Re to build cd_baseline(Re) table."""
        assert self._reynolds_range is not None
        re_min, re_max = self._reynolds_range
        re_grid = (
            np.geomspace(re_min, re_max, self.num_envs, dtype=np.float64)
            if self.num_envs > 1
            else np.array([self._nominal_reynolds], dtype=np.float64)
        )
        nu_grid = ((self._u_inlet * self._diameter) / re_grid).astype(np.float32)
        self._solver.set_obstacle_mask_all(self._mask)
        if self._curved_links is not None and self._curved_links[0].shape[0] > 0:
            self._solver.set_curved_boundary_links_all(*self._curved_links)
        self._solver.set_slot_flow_params(nu_grid, None)
        self._solver.reset_all()

        if self._warmup_steps >= 20:
            pulse_steps = min(200, max(1, self._warmup_steps // 10))
            pulse_act = np.full(self.num_envs, _SYMMETRY_BREAK_ACTION, dtype=np.float64)
            self._apply_jet_actions_batched(pulse_act)
            self._solver.step(pulse_steps)
            self._solver.clear_wall_velocities()
            rem_steps = self._warmup_steps - pulse_steps
        else:
            rem_steps = self._warmup_steps

        win = min(self._baseline_window, rem_steps)
        stride = min(self._force_sample_stride, win)
        stats_list = self._solver.step_and_sample_forces(rem_steps, win, stride)
        cd_grid = np.zeros(self.num_envs, dtype=np.float64)
        cl_grid = np.zeros(self.num_envs, dtype=np.float64)
        cl_rms_grid = np.zeros(self.num_envs, dtype=np.float64)
        healthy = np.zeros(self.num_envs, dtype=np.bool_)
        for b, st in enumerate(stats_list):
            cd_b, cl_b, cl_rms_b, is_div = self._forces_to_coeffs(
                st.fx_mean, st.fy_mean, st.fy_rms, bool(st.diverged)
            )
            cd_grid[b], cl_grid[b], cl_rms_grid[b], healthy[b] = cd_b, cl_b, cl_rms_b, (not is_div)

        valid_idx = np.nonzero(healthy)[0]
        if valid_idx.size == 0:
            self._re_baseline_grid = re_grid
            self._cd_baseline_grid = cd_grid
            self._cl_rms_baseline_grid = cl_rms_grid
            self._cd_baseline = 0.0
            self._cl_rms_baseline = 0.0
            self._reset_cl_mean = 0.0
            self._slot_cd_baseline.fill(0.0)
            return

        self._re_baseline_grid = re_grid[valid_idx]
        self._cd_baseline_grid = cd_grid[valid_idx]
        self._cl_rms_baseline_grid = cl_rms_grid[valid_idx]
        mid_pos = int(valid_idx[valid_idx.size // 2])
        self._cd_baseline = float(np.median(self._cd_baseline_grid))
        self._cl_rms_baseline = float(np.median(self._cl_rms_baseline_grid))
        self._reset_cl_mean = float(cl_grid[mid_pos])
        self._slot_cd_baseline[:] = np.interp(
            self._slot_reynolds, self._re_baseline_grid, self._cd_baseline_grid
        )
        # Save up to K=8 log-spaced pre-warmed Re snapshots into the VRAM pool to eliminate
        # cross-Re startup transients on reset (slot 0 stays valid for has_snapshot() checks).
        k_snap = min(8, int(valid_idx.size))
        pick = np.unique(np.round(np.linspace(0, valid_idx.size - 1, k_snap)).astype(np.intp))
        snap_envs = valid_idx[pick]
        for sid, src_env in enumerate(snap_envs):
            self._solver.save_snapshot_slot(int(sid), int(src_env))
        self._snap_log_re = np.log(re_grid[snap_envs])

    def _restore_snapshots_for_mask(self, mask: NDArray[np.bool_]) -> None:
        if not np.any(mask) or not self._solver.has_snapshot():
            return
        if self._snap_log_re is None or self._snap_log_re.size <= 1:
            self._solver.restore_snapshot_masked(mask)
            return
        log_re = np.log(np.maximum(self._slot_reynolds, 1e-6))
        nearest = np.argmin(np.abs(log_re[:, None] - self._snap_log_re[None, :]), axis=1)
        for sid in np.unique(nearest[mask]):
            group_mask = mask & (nearest == sid)
            self._solver.restore_snapshot_slot_masked(int(sid), group_mask)

    def _sample_slot_dr(
        self, mask: NDArray[np.bool_], opts: dict[str, Any] | None = None
    ) -> None:
        """Sample per-slot Re_b and gust phases for reset slots and push nu_b to the solver."""
        options = opts or {}
        if self._reynolds_range is not None:
            re_override = options.get("reynolds")
            if re_override is not None:
                arr = np.asarray(re_override, dtype=np.float64)
                if arr.ndim == 0:
                    arr = np.full(self.num_envs, float(arr), dtype=np.float64)
                if arr.shape != (self.num_envs,) or np.any(arr <= 0.0):
                    raise ValueError(f"reynolds override must be > 0 scalar or ({self.num_envs},).")
                drawn_re = arr
            else:
                re_min, re_max = self._reynolds_range
                drawn_re = np.exp(
                    self.np_random.uniform(np.log(re_min), np.log(re_max), size=self.num_envs)
                )
            self._slot_reynolds[mask] = drawn_re[mask]
            self._slot_nu[mask] = (
                (self._u_inlet * self._diameter) / self._slot_reynolds[mask]
            ).astype(np.float32)
            if self._re_baseline_grid is not None and self._cd_baseline_grid is not None:
                self._slot_cd_baseline[mask] = np.interp(
                    self._slot_reynolds[mask], self._re_baseline_grid, self._cd_baseline_grid
                )
        if self._gust_amp > 0.0:
            gp_override = options.get("gust_phase")
            if gp_override is not None:
                gp = np.asarray(gp_override, dtype=np.float64)
                if gp.ndim == 0:
                    gp = np.full(self.num_envs, float(gp), dtype=np.float64)
                if gp.shape != (self.num_envs,):
                    raise ValueError(f"gust_phase must be scalar or ({self.num_envs},).")
                self._slot_gust_phase[mask] = gp[mask]
            else:
                drawn_gp = self.np_random.uniform(0.0, 2.0 * np.pi, size=self.num_envs)
                self._slot_gust_phase[mask] = drawn_gp[mask]
            # Hold nominal u0 on reset slots while staggered phase advance runs.
            self._slot_u_inlet[mask] = np.float32(self._u_inlet)
        if self._reynolds_range is not None or self._gust_amp > 0.0:
            self._solver.set_slot_flow_params(self._slot_nu, self._slot_u_inlet)

    def _apply_initial_gust(self, mask: NDArray[np.bool_]) -> None:
        if self._gust_amp <= 0.0:
            return
        u_init = compute_gust_u_inlet(
            self._u_inlet, self._gust_amp, self._gust_period_steps,
            self._gust_type, 0.0, self._slot_gust_phase,
        )
        self._slot_u_inlet[mask] = u_init[mask].astype(np.float32)
        self._solver.set_slot_flow_params(self._slot_nu, self._slot_u_inlet)

    def _advance_staggered_phases(
        self, env_mask: NDArray[np.bool_], target_phases: NDArray[np.int64]
    ) -> None:
        """Advance selected slots to distinct phases using sorted differential step_masked calls."""
        phases = np.where(env_mask, target_phases, 0)
        unique_pos = np.unique(phases[phases > 0])
        prev = 0
        for p in unique_pos:
            delta = int(p) - prev
            active = env_mask & (phases >= p)
            self._solver.step_masked(active, delta)
            prev = int(p)

    def _sample_phases(
        self, count_mask: NDArray[np.bool_], max_phase: int, override: Any = None
    ) -> NDArray[np.int64]:
        if override is not None:
            arr = np.asarray(override, dtype=np.int64)
            if arr.ndim == 0:
                arr = np.full(self.num_envs, int(arr), dtype=np.int64)
            if arr.shape != (self.num_envs,) or np.any(arr < 0):
                raise ValueError(f"phase_steps must be non-negative scalar or ({self.num_envs},).")
            return np.where(count_mask, arr, 0)
        if not self._randomize_phase or max_phase <= 0:
            return np.zeros(self.num_envs, dtype=np.int64)
        drawn = self.np_random.integers(0, max_phase + 1, size=self.num_envs, dtype=np.int64)
        return np.where(count_mask, drawn, 0)

    def flow_gpu_tensor(self, device_id: int | None = None) -> Any:
        """Export (B, 3, ny, nx) [rho, ux, uy] tensor via zero-copy batched 4D DLPack."""
        import torch

        views = (
            self._solver.density_device(),
            self._solver.velocity_x_device(),
            self._solver.velocity_y_device(),
        )
        tensor = torch.stack([torch.from_dlpack(v) for v in views], dim=1)
        if device_id is not None:
            target = f"cuda:{int(device_id)}"
            if not tensor.is_cuda or tensor.device.index != int(device_id):
                tensor = tensor.to(target)
        return tensor

    def probe_obs_gpu(self, reset_mask: NDArray[np.bool_] | None = None) -> Any:
        """Gather dimensionless probes directly from VRAM DLPack fields (zero full-field D2H)."""
        return self._observer.observe_gpu(self._solver, self._prev_action, reset_mask=reset_mask)

    def _validate_actions(self, actions: Any) -> NDArray[np.float64]:
        arr = np.asarray(actions, dtype=np.float64)
        if arr.shape == (self.num_envs, 1):
            arr = arr[:, 0]
        elif arr.shape != (self.num_envs,):
            raise ValueError(
                f"Actions must have shape ({self.num_envs}, 1) or ({self.num_envs},), "
                f"got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("All actions must be finite.")
        return np.clip(arr, -1.0, 1.0)

    def _step_physics(
        self, target_actions: NDArray[np.float64]
    ) -> tuple[
        NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_], dict[str, Any]
    ]:
        base_steps, rem_steps = divmod(self._n_substeps, self._ramp_chunks)
        prev = self._prev_action.copy()
        last_applied = prev.copy()
        active_healthy = ~self._solver.diverged_flags()
        per_env_chunks: list[list[ForceStats]] = [[] for _ in range(self.num_envs)]
        u_w_sum = np.zeros(self.num_envs, dtype=np.float64)
        w_sum = np.zeros(self.num_envs, dtype=np.float64)

        for idx in range(self._ramp_chunks):
            if not np.any(active_healthy):
                break
            chunk_steps = base_steps + (1 if idx < rem_steps else 0)
            alpha = (idx + 1) / self._ramp_chunks
            if self._gust_amp > 0.0:
                step_pos = (
                    self._ep_steps.astype(np.float64) + alpha
                    if (self._gust_type == "sine" or self._gust_period_steps > 12)
                    else self._ep_steps.astype(np.float64)
                )
                self._slot_u_inlet = compute_gust_u_inlet(
                    self._u_inlet, self._gust_amp, self._gust_period_steps,
                    self._gust_type, step_pos, self._slot_gust_phase,
                ).astype(np.float32)
                self._solver.set_slot_flow_params(self._slot_nu, self._slot_u_inlet)
            act_c = (1.0 - alpha) * prev + alpha * target_actions
            self._apply_jet_actions_batched(act_c)
            eff_stride = min(self._force_sample_stride, chunk_steps)
            stats_list = self._solver.step_and_sample_forces(chunk_steps, chunk_steps, eff_stride)
            for b in range(self.num_envs):
                if active_healthy[b]:
                    per_env_chunks[b].append(stats_list[b])
                    if self._gust_amp > 0.0:
                        u_w_sum[b] += float(chunk_steps) * float(self._slot_u_inlet[b])
                        w_sum[b] += float(chunk_steps)
                    last_applied[b] = act_c[b]
                    if stats_list[b].diverged:
                        active_healthy[b] = False

        self._prev_action = last_applied
        self._ep_steps += 1

        div_flags = self._solver.diverged_flags()
        cd_arr = np.zeros(self.num_envs, dtype=np.float64)
        cl_arr = np.zeros(self.num_envs, dtype=np.float64)
        cl_rms_arr = np.zeros(self.num_envs, dtype=np.float64)
        diverged = np.zeros(self.num_envs, dtype=np.bool_)
        rewards = np.zeros(self.num_envs, dtype=np.float32)

        for b in range(self.num_envs):
            fx_m, fy_m, fy_rms = merge_force_stats(per_env_chunks[b])
            u_ref_b = (
                float(u_w_sum[b] / w_sum[b])
                if (self._gust_amp > 0.0 and w_sum[b] > 0.0)
                else None
            )
            cd_m, cl_m, cl_rms, is_div = self._forces_to_coeffs(
                fx_m, fy_m, fy_rms, bool(div_flags[b]), u_ref=u_ref_b
            )
            cd_arr[b], cl_arr[b], cl_rms_arr[b], diverged[b] = cd_m, cl_m, cl_rms, is_div
            if is_div:
                rewards[b] = np.float32(_DIVERGENCE_PENALTY)
            else:
                raw_r = (
                    (self._slot_cd_baseline[b] - cd_m)
                    - self._w_lift * abs(cl_m)
                    - self._w_act * (target_actions[b] ** 2)
                )
                rewards[b] = np.float32(np.clip(raw_r, -_REWARD_CLIP, _REWARD_CLIP))

        self._ep_returns += rewards.astype(np.float64)
        terminated = diverged.copy()
        truncated = (~terminated) & (self._ep_steps >= self._max_steps)
        safe_base = np.maximum(self._slot_cd_baseline, 1e-12)
        drag_red = np.where(
            (~diverged) & (self._slot_cd_baseline > 1e-12),
            100.0 * (self._slot_cd_baseline - cd_arr) / safe_base,
            0.0,
        )
        info: dict[str, Any] = {
            "cd_mean": cd_arr,
            "cl_mean": cl_arr,
            "cl_rms": cl_rms_arr,
            "cd_baseline": (
                float(np.mean(self._slot_cd_baseline))
                if self._reynolds_range is not None
                else float(self._cd_baseline)
            ),
            "cl_rms_baseline": float(self._cl_rms_baseline),
            "drag_reduction_pct": drag_red,
            "jet_action": last_applied.copy(),
            "diverged": diverged.copy(),
            "step_counts": self._solver.step_counts(),
        }
        if self._reynolds_range is not None or self._gust_amp > 0.0:
            info["slot_reynolds"] = self._slot_reynolds.copy()
            info["slot_u_inlet"] = self._slot_u_inlet.copy()
            info["slot_cd_baseline"] = self._slot_cd_baseline.copy()
        return rewards, terminated, truncated, info

    def _reset_done_slots(self, done_mask: NDArray[np.bool_], info: dict[str, Any]) -> None:
        info["final_mask"] = done_mask.copy()
        info["final_cd_mean"] = np.where(done_mask, info["cd_mean"], 0.0)
        info["final_cl_mean"] = np.where(done_mask, info["cl_mean"], 0.0)
        info["final_cl_rms"] = np.where(done_mask, info["cl_rms"], 0.0)
        info["final_drag_reduction_pct"] = np.where(done_mask, info["drag_reduction_pct"], 0.0)
        info["episode_return"] = np.where(done_mask, self._ep_returns, 0.0)
        info["episode_length"] = np.where(done_mask, self._ep_steps, 0)

        self._sample_slot_dr(done_mask)
        self._restore_snapshots_for_mask(done_mask)
        if self._randomize_phase and self._reset_phase_steps > 0:
            phases = self._sample_phases(done_mask, self._reset_phase_steps)
            self._advance_staggered_phases(done_mask, phases)
        self._apply_initial_gust(done_mask)
        self._ep_steps[done_mask] = 0
        self._ep_returns[done_mask] = 0.0
        self._prev_action[done_mask] = 0.0

    def _reset_core(
        self, seed: int | None, options: dict[str, Any] | None
    ) -> dict[str, Any]:
        super().reset(seed=seed)
        if seed is not None:
            self._observer.seed_gpu(int(seed))
        opts = options or {}
        cold_reset = bool(opts.get("cold_reset", False))

        self._ep_steps.fill(0)
        self._ep_returns.fill(0.0)
        self._prev_action.fill(0.0)

        if cold_reset or not self._solver.has_snapshot():
            if self._reynolds_range is not None:
                self._cold_warmup_dr()
            else:
                self._cold_warmup_slot0()
        all_ones = np.ones(self.num_envs, dtype=np.bool_)
        self._sample_slot_dr(all_ones, opts)
        self._restore_snapshots_for_mask(all_ones)
        self._solver.clear_wall_velocities()

        phases = self._sample_phases(
            all_ones, self._max_phase_steps, override=opts.get("phase_steps")
        )
        self._advance_staggered_phases(all_ones, phases)
        self._apply_initial_gust(all_ones)
        self._initialized = True

        div_flags = self._solver.diverged_flags()
        info: dict[str, Any] = {
            "cd_mean": np.where(div_flags, 0.0, self._slot_cd_baseline),
            "cl_mean": np.where(div_flags, 0.0, self._reset_cl_mean),
            "cl_rms": np.where(div_flags, 0.0, self._cl_rms_baseline),
            "cd_baseline": (
                float(np.mean(self._slot_cd_baseline))
                if self._reynolds_range is not None
                else float(self._cd_baseline)
            ),
            "cl_rms_baseline": float(self._cl_rms_baseline),
            "drag_reduction_pct": np.zeros(self.num_envs, dtype=np.float64),
            "jet_action": np.zeros(self.num_envs, dtype=np.float64),
            "diverged": div_flags.copy(),
            "step_counts": self._solver.step_counts(),
        }
        if self._reynolds_range is not None or self._gust_amp > 0.0:
            info["slot_reynolds"] = self._slot_reynolds.copy()
            info["slot_u_inlet"] = self._slot_u_inlet.copy()
            info["slot_cd_baseline"] = self._slot_cd_baseline.copy()
        return info

    def _instantaneous_forces(
        self, mask: NDArray[np.bool_]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        div_flags = self._solver.diverged_flags()
        cd_arr = np.zeros(self.num_envs, dtype=np.float64)
        cl_arr = np.zeros(self.num_envs, dtype=np.float64)
        cl_rms_arr = np.where(div_flags, 0.0, self._cl_rms_baseline)
        div_out = div_flags.copy()
        forces = self._solver.compute_forces()
        for b in range(self.num_envs):
            if mask[b]:
                u_ref_b = float(self._slot_u_inlet[b]) if self._gust_amp > 0.0 else None
                cd_b, cl_b, _, is_div = self._forces_to_coeffs(
                    forces[b].fx, forces[b].fy, 0.0, bool(div_flags[b]), u_ref=u_ref_b
                )
                cd_arr[b], cl_arr[b], div_out[b] = cd_b, cl_b, is_div
                if is_div:
                    cl_rms_arr[b] = 0.0
        return cd_arr, cl_arr, cl_rms_arr, div_out

    def _observe_privileged(
        self,
        *,
        gpu: bool,
        cd_mean: NDArray[np.float64],
        cl_mean: NDArray[np.float64],
        cl_rms: NDArray[np.float64],
        diverged: NDArray[np.bool_],
        reset_mask: NDArray[np.bool_] | None,
    ) -> tuple[Any, Any]:
        assert self._priv_observer is not None
        fn = self._priv_observer.observe_gpu if gpu else self._priv_observer.observe_np
        return fn(
            self._solver,
            self._prev_action,
            cd_mean=cd_mean,
            cd_baseline=self._slot_cd_baseline,
            cl_mean=cl_mean,
            cl_rms=cl_rms,
            diverged=diverged,
            reset_mask=reset_mask,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        info = self._reset_core(seed=seed, options=options)
        all_ones = np.ones(self.num_envs, dtype=np.bool_)
        obs = self._observer.observe_np(
            self._solver, self._prev_action, reset_mask=all_ones, rng=self.np_random
        )
        self._observer.sync_gpu_from_np()
        if self._priv_observer is not None:
            cd_i, cl_i, cl_rms_i, div_i = self._instantaneous_forces(all_ones)
            priv, aux = self._observe_privileged(
                gpu=False, cd_mean=cd_i, cl_mean=cl_i, cl_rms=cl_rms_i,
                diverged=div_i, reset_mask=all_ones,
            )
            self._priv_observer.sync_gpu_from_np()
            info["privileged_obs"] = priv
            info["aux_physics"] = aux
        return obs, info

    def step(
        self, actions: NDArray[np.float32]
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.bool_],
        NDArray[np.bool_],
        dict[str, Any],
    ]:
        if not self._initialized:
            raise RuntimeError("Environment must be reset() before calling step().")
        target_actions = self._validate_actions(actions)
        rewards, terminated, truncated, info = self._step_physics(target_actions)
        obs = self._observer.observe_np(
            self._solver, self._prev_action, reset_mask=None, rng=self.np_random
        )
        priv = aux = None
        if self._priv_observer is not None:
            priv, aux = self._observe_privileged(
                gpu=False, cd_mean=info["cd_mean"], cl_mean=info["cl_mean"],
                cl_rms=info["cl_rms"], diverged=info["diverged"], reset_mask=None,
            )
        done_mask = terminated | truncated
        if np.any(done_mask):
            info["final_obs"] = obs.copy()
            if self._priv_observer is not None and priv is not None and aux is not None:
                info["final_privileged_obs"] = priv.copy()
                info["final_aux_physics"] = aux.copy()
            self._reset_done_slots(done_mask, info)
            obs = self._observer.observe_np(
                self._solver, self._prev_action, reset_mask=done_mask, rng=self.np_random
            )
            if self._priv_observer is not None:
                cd_i, cl_i, cl_rms_i, div_i = self._instantaneous_forces(done_mask)
                priv, aux = self._observe_privileged(
                    gpu=False,
                    cd_mean=np.where(done_mask, cd_i, info["cd_mean"]),
                    cl_mean=np.where(done_mask, cl_i, info["cl_mean"]),
                    cl_rms=np.where(done_mask, cl_rms_i, info["cl_rms"]),
                    diverged=np.where(done_mask, div_i, info["diverged"]),
                    reset_mask=done_mask,
                )
        if self._priv_observer is not None:
            info["privileged_obs"] = priv
            info["aux_physics"] = aux
        return obs, rewards, terminated, truncated, info

    def reset_gpu(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset all B envs and return GPU-resident (B, obs_dim) Tensor (zero full-field D2H)."""
        info = self._reset_core(seed=seed, options=options)
        all_ones = np.ones(self.num_envs, dtype=np.bool_)
        obs_gpu = self.probe_obs_gpu(reset_mask=all_ones)
        if self._priv_observer is not None:
            cd_i, cl_i, cl_rms_i, div_i = self._instantaneous_forces(all_ones)
            priv_gpu, aux_gpu = self._observe_privileged(
                gpu=True, cd_mean=cd_i, cl_mean=cl_i, cl_rms=cl_rms_i,
                diverged=div_i, reset_mask=all_ones,
            )
            info["privileged_obs_gpu"] = priv_gpu
            info["aux_physics_gpu"] = aux_gpu
        return obs_gpu, info

    def step_gpu(
        self, actions: Any
    ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        """Advance all B environments and return GPU-resident tensors without full-field D2H."""
        if not self._initialized:
            raise RuntimeError("Environment must be reset() or reset_gpu() before step_gpu().")
        import torch

        act_np = (
            actions.detach().cpu().numpy() if isinstance(actions, torch.Tensor) else actions
        )
        target_actions = self._validate_actions(act_np)
        rewards, terminated, truncated, info = self._step_physics(target_actions)
        obs_gpu = self.probe_obs_gpu(reset_mask=None)
        priv_gpu = aux_gpu = None
        if self._priv_observer is not None:
            priv_gpu, aux_gpu = self._observe_privileged(
                gpu=True, cd_mean=info["cd_mean"], cl_mean=info["cl_mean"],
                cl_rms=info["cl_rms"], diverged=info["diverged"], reset_mask=None,
            )
        done_mask = terminated | truncated
        if np.any(done_mask):
            info["final_obs_gpu"] = obs_gpu.clone()
            if self._priv_observer is not None and priv_gpu is not None and aux_gpu is not None:
                info["final_privileged_obs_gpu"] = priv_gpu.clone()
                info["final_aux_physics_gpu"] = aux_gpu.clone()
            self._reset_done_slots(done_mask, info)
            obs_gpu = self.probe_obs_gpu(reset_mask=done_mask)
            if self._priv_observer is not None:
                cd_i, cl_i, cl_rms_i, div_i = self._instantaneous_forces(done_mask)
                priv_gpu, aux_gpu = self._observe_privileged(
                    gpu=True,
                    cd_mean=np.where(done_mask, cd_i, info["cd_mean"]),
                    cl_mean=np.where(done_mask, cl_i, info["cl_mean"]),
                    cl_rms=np.where(done_mask, cl_rms_i, info["cl_rms"]),
                    diverged=np.where(done_mask, div_i, info["diverged"]),
                    reset_mask=done_mask,
                )
        if self._priv_observer is not None:
            info["privileged_obs_gpu"] = priv_gpu
            info["aux_physics_gpu"] = aux_gpu

        dev = obs_gpu.device
        rewards_gpu = torch.as_tensor(rewards, dtype=torch.float32, device=dev)
        terminated_gpu = torch.as_tensor(terminated, dtype=torch.bool, device=dev)
        truncated_gpu = torch.as_tensor(truncated, dtype=torch.bool, device=dev)
        return obs_gpu, rewards_gpu, terminated_gpu, truncated_gpu, info
