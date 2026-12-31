"""GPU-native batched Gymnasium VectorEnv for high-AoA stalled airfoil AFC."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space
from numpy.typing import NDArray

from aero_rl._afc_utils import (
    BatchedProbeObserver,
    JetProfile,
    PrivilegedStateObserver,
    merge_force_stats,
)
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
    create_batched_solver,
)
from aero_rl.geometry import AirfoilParams, naca4_mask
from aero_rl.probes import ProbeArray, ProbeField, airfoil_wake_probes


class VectorizedAirfoilStallAFCEnv(VectorEnv):
    """Batched 2D stalled airfoil AFC environment backed by IBatchedSolver + shared Bouzidi.

    Executes B environments inside one fused batched solver with shared 2nd-order Bouzidi
    curved boundary links, 1x slot-0 warmup + same-topology VRAM snapshot hot-resets, sorted
    differential phase staggering, SAME_STEP autoreset, and zero-D2H GPU probe gathering via
    ``reset_gpu()`` / ``step_gpu()``.
    """

    metadata = {"render_modes": [], "autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(
        self,
        num_envs: int = 16,
        backend: str = "cuda",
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
        randomize_phase: bool = True,
        max_phase_steps: int = DEFAULT_STALL_MAX_PHASE,
        reset_phase_steps: int | None = None,
        w_lift: float = DEFAULT_W_LIFT,
        w_drag: float = DEFAULT_W_DRAG,
        w_rms: float = DEFAULT_W_RMS,
        w_act: float = DEFAULT_W_ACT,
        return_privileged_state: bool = False,
    ) -> None:
        super().__init__()
        if int(num_envs) < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}.")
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
            obs_mode="probes",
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
            render_mode=None,
        )
        if reset_phase_steps is not None and int(reset_phase_steps) < 0:
            raise ValueError(f"reset_phase_steps must be >= 0, got {reset_phase_steps}.")

        self.num_envs = int(num_envs)
        self._nx, self._ny = int(nx), int(ny)
        self._chord = float(chord)
        self._params = params
        self._x_pivot = 0.30 * self._nx if x_pivot is None else float(x_pivot)
        self._y_pivot = 0.5 * (self._ny - 1) if y_pivot is None else float(y_pivot)
        self._u_inlet = float(u_inlet)
        self._rho0 = 1.0
        self._use_curved_boundary = bool(use_curved_boundary)
        self._probe_layout: ProbeLayout = probe_layout
        self._obs_noise_std = float(obs_noise_std)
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
        self._w_lift, self._w_drag = float(w_lift), float(w_drag)
        self._w_rms, self._w_act = float(w_rms), float(w_act)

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
        self._solver = create_batched_solver(backend, cfg, self.num_envs)

        obs_dim = self._history_len * self._probes.n_features + (
            1 if self._include_prev_action else 0
        )
        self.single_action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.single_observation_space = spaces.Box(
            low=-STALL_OBS_BOUND, high=STALL_OBS_BOUND, shape=(obs_dim,), dtype=np.float32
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
            obs_bound=STALL_OBS_BOUND,
            obs_noise_std=self._obs_noise_std,
        )
        self._return_privileged_state = bool(return_privileged_state)
        self._priv_observer: PrivilegedStateObserver | None = None
        if self._return_privileged_state:
            x_probe_max = (
                (self._nx - int(sponge_width) - 2) if int(sponge_width) > 0 else (self._nx - 2)
            )
            wake_coords = airfoil_wake_probes(
                self._nx, self._ny, self._chord, self._x_pivot, self._y_pivot,
                self._params, mask=self._mask, margin=1, x_max=max(2, x_probe_max),
            )
            wake_probes = ProbeArray(
                coords=wake_coords, nx=self._nx, ny=self._ny, mask=self._mask,
                fields=("pressure", "ux", "uy"), rho0=self._rho0,
                u_inlet=self._u_inlet, char_length=self._chord,
            )
            self._priv_observer = PrivilegedStateObserver(
                wake_probes=wake_probes,
                num_envs=self.num_envs,
                include_prev_action=self._include_prev_action,
                obs_bound=STALL_OBS_BOUND,
            )
        self._cl_baseline = 0.0
        self._cd_baseline = 0.0
        self._cl_rms_baseline = 0.0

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
        if self._curved_links is not None:
            coords, dirs, qs = self._curved_links
            self._solver.set_curved_boundary_links_all(coords, dirs, qs)
        self._solver.reset_all()
        slot0 = np.zeros(self.num_envs, dtype=np.uint8)
        slot0[0] = 1

        win = min(self._baseline_window, self._warmup_steps)
        stride = min(self._force_sample_stride, win)
        n_samples = win // stride
        settling = self._warmup_steps - n_samples * stride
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
        cl_b, cd_b, cl_rms_b, div0 = forces_to_airfoil_coeffs(
            fx_mean,
            fy_mean,
            fy_rms,
            rho0=self._rho0,
            u_inlet=self._u_inlet,
            chord=self._chord,
            is_diverged=div0,
        )
        self._cl_baseline = cl_b
        self._cd_baseline = cd_b
        self._cl_rms_baseline = cl_rms_b
        if not div0:
            self._solver.save_snapshot_from_env(0)

    def _advance_staggered_phases(
        self, env_mask: NDArray[np.bool_], target_phases: NDArray[np.int64]
    ) -> None:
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
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_], dict[str, Any]]:
        base_steps, rem_steps = divmod(self._n_substeps, self._ramp_chunks)
        prev = self._prev_action.copy()
        last_applied = prev.copy()
        active_healthy = ~self._solver.diverged_flags()
        per_env_chunks: list[list[ForceStats]] = [[] for _ in range(self.num_envs)]

        for idx in range(self._ramp_chunks):
            if not np.any(active_healthy):
                break
            chunk_steps = base_steps + (1 if idx < rem_steps else 0)
            alpha = (idx + 1) / self._ramp_chunks
            act_c = (1.0 - alpha) * prev + alpha * target_actions
            self._apply_jet_actions_batched(act_c)
            eff_stride = min(self._force_sample_stride, chunk_steps)
            stats_list = self._solver.step_and_sample_forces(chunk_steps, chunk_steps, eff_stride)
            for b in range(self.num_envs):
                if active_healthy[b]:
                    per_env_chunks[b].append(stats_list[b])
                    last_applied[b] = act_c[b]
                    if stats_list[b].diverged:
                        active_healthy[b] = False

        self._prev_action = last_applied
        self._ep_steps += 1

        div_flags = self._solver.diverged_flags()
        cl_arr = np.zeros(self.num_envs, dtype=np.float64)
        cd_arr = np.zeros(self.num_envs, dtype=np.float64)
        cl_rms_arr = np.zeros(self.num_envs, dtype=np.float64)
        diverged = np.zeros(self.num_envs, dtype=np.bool_)
        rewards = np.zeros(self.num_envs, dtype=np.float32)

        for b in range(self.num_envs):
            fx_m, fy_m, fy_rms = merge_force_stats(per_env_chunks[b])
            cl_m, cd_m, cl_rms, is_div = forces_to_airfoil_coeffs(
                fx_m,
                fy_m,
                fy_rms,
                rho0=self._rho0,
                u_inlet=self._u_inlet,
                chord=self._chord,
                is_diverged=bool(div_flags[b]),
            )
            cl_arr[b], cd_arr[b], cl_rms_arr[b], diverged[b] = cl_m, cd_m, cl_rms, is_div
            rewards[b] = np.float32(
                compute_stall_reward(
                    cl=cl_m,
                    cd=cd_m,
                    cl_rms=cl_rms,
                    cl_baseline=self._cl_baseline,
                    cd_baseline=self._cd_baseline,
                    action=float(target_actions[b]),
                    w_lift=self._w_lift,
                    w_drag=self._w_drag,
                    w_rms=self._w_rms,
                    w_act=self._w_act,
                    diverged=is_div,
                )
            )

        self._ep_returns += rewards.astype(np.float64)
        terminated = diverged.copy()
        truncated = (~terminated) & (self._ep_steps >= self._max_steps)

        ld_base = self._cl_baseline / max(self._cd_baseline, 1e-6)
        ld_arr = np.where(diverged, 0.0, cl_arr / np.maximum(cd_arr, 1e-6))
        cl_gain = np.where(
            diverged, 0.0, 100.0 * (cl_arr - self._cl_baseline) / max(abs(self._cl_baseline), 1e-6)
        )
        cd_red = np.where(
            diverged, 0.0, 100.0 * (self._cd_baseline - cd_arr) / max(abs(self._cd_baseline), 1e-6)
        )
        ld_gain = np.where(diverged, 0.0, 100.0 * (ld_arr - ld_base) / max(abs(ld_base), 1e-6))

        info: dict[str, Any] = {
            "cl_mean": cl_arr,
            "cd_mean": cd_arr,
            "cl_rms": cl_rms_arr,
            "lift_to_drag": ld_arr,
            "cl_baseline": float(self._cl_baseline),
            "cd_baseline": float(self._cd_baseline),
            "ld_baseline": float(ld_base),
            "cl_gain_pct": cl_gain,
            "drag_reduction_pct": cd_red,
            "ld_gain_pct": ld_gain,
            "jet_action": last_applied.copy(),
            "use_curved_boundary": bool(self._use_curved_boundary),
            "diverged": diverged.copy(),
            "step_counts": self._solver.step_counts(),
        }
        return rewards, terminated, truncated, info

    def _reset_done_slots(self, done_mask: NDArray[np.bool_], info: dict[str, Any]) -> None:
        info["final_mask"] = done_mask.copy()
        info["final_cl_mean"] = np.where(done_mask, info["cl_mean"], 0.0)
        info["final_cd_mean"] = np.where(done_mask, info["cd_mean"], 0.0)
        info["final_cl_rms"] = np.where(done_mask, info["cl_rms"], 0.0)
        info["final_lift_to_drag"] = np.where(done_mask, info["lift_to_drag"], 0.0)
        info["final_cl_gain_pct"] = np.where(done_mask, info["cl_gain_pct"], 0.0)
        info["final_drag_reduction_pct"] = np.where(done_mask, info["drag_reduction_pct"], 0.0)
        info["final_ld_gain_pct"] = np.where(done_mask, info["ld_gain_pct"], 0.0)
        info["episode_return"] = np.where(done_mask, self._ep_returns, 0.0)
        info["episode_length"] = np.where(done_mask, self._ep_steps, 0)

        self._solver.restore_snapshot_masked(done_mask)
        if self._randomize_phase and self._reset_phase_steps > 0:
            phases = self._sample_phases(done_mask, self._reset_phase_steps)
            self._advance_staggered_phases(done_mask, phases)
        self._ep_steps[done_mask] = 0
        self._ep_returns[done_mask] = 0.0
        self._prev_action[done_mask] = 0.0

    def _reset_core(self, seed: int | None, options: dict[str, Any] | None) -> dict[str, Any]:
        super().reset(seed=seed)
        if seed is not None:
            self._observer.seed_gpu(int(seed))
        opts = options or {}
        cold_reset = bool(opts.get("cold_reset", False))

        self._ep_steps.fill(0)
        self._ep_returns.fill(0.0)
        self._prev_action.fill(0.0)

        if cold_reset or not self._solver.has_snapshot():
            self._cold_warmup_slot0()
        all_ones = np.ones(self.num_envs, dtype=np.bool_)
        if self._solver.has_snapshot():
            self._solver.restore_snapshot_masked(all_ones)
        self._solver.clear_wall_velocities()

        phases = self._sample_phases(
            all_ones, self._max_phase_steps, override=opts.get("phase_steps")
        )
        self._advance_staggered_phases(all_ones, phases)
        self._initialized = True

        div_flags = self._solver.diverged_flags()
        ld_base = self._cl_baseline / max(self._cd_baseline, 1e-6)
        return {
            "cl_mean": np.where(div_flags, 0.0, self._cl_baseline),
            "cd_mean": np.where(div_flags, 0.0, self._cd_baseline),
            "cl_rms": np.where(div_flags, 0.0, self._cl_rms_baseline),
            "lift_to_drag": np.where(div_flags, 0.0, ld_base),
            "cl_baseline": float(self._cl_baseline),
            "cd_baseline": float(self._cd_baseline),
            "ld_baseline": float(ld_base),
            "cl_gain_pct": np.zeros(self.num_envs, dtype=np.float64),
            "drag_reduction_pct": np.zeros(self.num_envs, dtype=np.float64),
            "ld_gain_pct": np.zeros(self.num_envs, dtype=np.float64),
            "jet_action": np.zeros(self.num_envs, dtype=np.float64),
            "use_curved_boundary": bool(self._use_curved_boundary),
            "diverged": div_flags.copy(),
            "step_counts": self._solver.step_counts(),
        }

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
                cl_b, cd_b, _, is_div = forces_to_airfoil_coeffs(
                    forces[b].fx, forces[b].fy, 0.0,
                    rho0=self._rho0, u_inlet=self._u_inlet, chord=self._chord,
                    is_diverged=bool(div_flags[b]),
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
            cd_baseline=self._cd_baseline,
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

    def step_gpu(self, actions: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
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
