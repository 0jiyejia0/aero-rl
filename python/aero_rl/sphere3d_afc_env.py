"""Gymnasium CFD environment for closed-loop 3D sphere four-nozzle synthetic-jet flow control."""

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from aero_rl._afc_utils_3d import JetProfile3D, build_znmf_sphere_jets, merge_force_stats_3d
from aero_rl._core import (
    BoundaryCondition,
    CollisionModel,
    ForceStats,
    SolverConfig,
    create_solver,
)
from aero_rl.curved_boundary import sphere_curved_links
from aero_rl.geometry_3d import sphere_mask
from aero_rl.probes import ProbeHistoryBuffer
from aero_rl.probes_3d import ProbeArray3D, ProbeField3D, sphere_wake_probes
from aero_rl.render_3d import render_3d_triview_frame

ObsMode3D = Literal["probes", "slices"]

_OBS_BOUND: float = 10.0
_REWARD_CLIP: float = 10.0
_DIVERGENCE_PENALTY: float = -20.0
_SYMMETRY_BREAK_ACTION: tuple[float, float] = (0.9, 0.5)
_MAX_SAFE_JET_SPEED: float = 0.45


def _validate_sphere_afc_args(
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
    w_transverse: float,
    w_act: float,
    render_mode: str | None,
) -> None:
    if obs_mode not in ("probes", "slices"):
        raise ValueError(f"Unknown obs_mode {obs_mode!r}; expected 'probes' or 'slices'.")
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
    if not (0.0 < jet_half_angle_deg <= 44.0):
        raise ValueError(f"jet_half_angle_deg must be in (0, 44], got {jet_half_angle_deg}.")
    v_max = max_jet_speed_ratio * u_inlet
    if not (np.isfinite(v_max) and 0.0 < v_max < _MAX_SAFE_JET_SPEED):
        raise ValueError(
            f"max_jet_speed_ratio * u_inlet must be in (0, {_MAX_SAFE_JET_SPEED}), got {v_max}."
        )
    if min(history_len, warmup_steps, baseline_window, n_substeps, max_steps) < 1:
        raise ValueError("Step counts, baseline_window, and history_len must all be >= 1.")
    if not (1 <= ramp_chunks <= n_substeps) or force_sample_stride < 1 or max_phase_steps < 0:
        raise ValueError("Invalid ramp_chunks, force_sample_stride, or max_phase_steps.")
    if not (
        np.isfinite(w_transverse) and w_transverse >= 0.0 and np.isfinite(w_act) and w_act >= 0.0
    ):
        raise ValueError("w_transverse and w_act must be finite and >= 0.")


class Sphere3DAFCEnv(gym.Env[Any, NDArray[np.float32]]):
    """Closed-loop 3D sphere wake active flow control via 4 orthogonal ZNMF synthetic jets."""

    metadata: dict[str, Any] = {"render_modes": ["rgb_array"], "render_fps": 12}

    def __init__(
        self,
        nx: int = 144,
        ny: int = 64,
        nz: int = 64,
        diameter: float = 16.0,
        u_inlet: float = 0.08,
        reynolds: float = 500.0,
        backend: str = "cpu",
        sponge_width: int = 24,
        sponge_strength: float = 0.5,
        smagorinsky_cs: float = 0.18,
        obs_mode: ObsMode3D = "probes",
        probe_coords: NDArray[np.integer] | None = None,
        probe_fields: tuple[ProbeField3D, ...] = ("pressure", "ux", "uy", "uz"),
        history_len: int = 1,
        include_prev_action: bool = True,
        jet_half_angle_deg: float = 18.0,
        max_jet_speed_ratio: float = 0.5,
        jet_profile: JetProfile3D = "cosine",
        warmup_steps: int = 6000,
        baseline_window: int = 2000,
        n_substeps: int = 100,
        ramp_chunks: int = 5,
        force_sample_stride: int = 5,
        max_steps: int = 60,
        randomize_phase: bool = True,
        max_phase_steps: int = 1600,
        use_snapshot: bool = True,
        w_transverse: float = 1.0,
        w_act: float = 0.02,
        render_mode: Literal["rgb_array"] | None = None,
        use_curved_boundary: bool = False,
    ) -> None:
        super().__init__()
        _validate_sphere_afc_args(
            diameter=diameter, u_inlet=u_inlet, reynolds=reynolds,
            sponge_width=sponge_width, sponge_strength=sponge_strength,
            smagorinsky_cs=smagorinsky_cs, obs_mode=obs_mode,
            jet_half_angle_deg=jet_half_angle_deg,
            max_jet_speed_ratio=max_jet_speed_ratio, jet_profile=jet_profile,
            history_len=history_len, warmup_steps=warmup_steps,
            baseline_window=baseline_window, n_substeps=n_substeps,
            ramp_chunks=ramp_chunks, force_sample_stride=force_sample_stride,
            max_steps=max_steps, max_phase_steps=max_phase_steps,
            w_transverse=w_transverse, w_act=w_act, render_mode=render_mode,
        )
        self._nx, self._ny, self._nz = int(nx), int(ny), int(nz)
        self._diameter = float(diameter)
        self._area = 0.25 * float(np.pi) * self._diameter * self._diameter
        self._u_inlet = float(u_inlet)
        self._rho0 = 1.0
        self._obs_mode: ObsMode3D = obs_mode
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
        self._w_transverse, self._w_act = float(w_transverse), float(w_act)
        self.render_mode = render_mode
        self._use_curved_boundary = bool(use_curved_boundary)

        # Exact centered (cy, cz) guarantees bit-exact y/z mirror symmetry for 4-nozzle 3D ZNMF.
        self._cx = 0.22 * self._nx
        self._cy = 0.5 * (self._ny - 1)
        self._cz = 0.5 * (self._nz - 1)
        self._z_mid, self._y_mid = self._nz // 2, self._ny // 2
        self._x_wake = min(
            self._nx - 3, max(2, int(round(self._cx + 1.5 * self._diameter)))
        )

        self._mask = sphere_mask(
            self._nx, self._ny, self._nz, self._cx, self._cy, self._cz, 0.5 * self._diameter
        )
        self._curved_links = (
            sphere_curved_links(
                self._mask, self._cx, self._cy, self._cz, 0.5 * self._diameter
            )
            if self._use_curved_boundary
            else None
        )
        v_jet_max = float(max_jet_speed_ratio) * self._u_inlet
        self._jets = build_znmf_sphere_jets(
            self._mask, self._cx, self._cy, self._cz,
            float(jet_half_angle_deg), v_jet_max, jet_profile,
        )

        x_probe_max = (self._nx - int(sponge_width) - 2) if sponge_width > 0 else (self._nx - 2)
        coords = (
            sphere_wake_probes(
                self._nx, self._ny, self._nz, self._cx, self._cy, self._cz,
                self._diameter, mask=self._mask, margin=1, x_max=max(2, x_probe_max),
            )
            if probe_coords is None
            else probe_coords
        )
        self._probes = ProbeArray3D(
            coords=coords, nx=self._nx, ny=self._ny, nz=self._nz, mask=self._mask,
            fields=probe_fields, rho0=self._rho0, u_inlet=self._u_inlet,
        )
        self._history = ProbeHistoryBuffer(self._probes.n_features, history_len=history_len)

        nu = (self._u_inlet * self._diameter) / float(reynolds)
        cfg = SolverConfig(
            nx=self._nx, ny=self._ny, nz=self._nz, nu=nu,
            u_inlet=self._u_inlet, rho0=self._rho0,
            collision=CollisionModel.TRT, trt_magic=0.25,
            boundary=BoundaryCondition.ChannelFreeSlip,
            smagorinsky_cs=float(smagorinsky_cs),
            sponge_width=int(sponge_width), sponge_strength=float(sponge_strength),
        )
        self._solver = create_solver(backend, cfg)
        self._define_spaces()

        self._initialized = False
        self._ep_step = 0
        self._prev_action = (0.0, 0.0)
        self._cd_baseline = 0.0
        self._cl_rms_baseline = 0.0
        self._cs_rms_baseline = 0.0
        self._reset_cl_mean = 0.0
        self._reset_cs_mean = 0.0

    @property
    def probes(self) -> ProbeArray3D:
        return self._probes

    @property
    def mask(self) -> NDArray[np.uint8]:
        return self._mask

    @property
    def cd_baseline(self) -> float:
        return self._cd_baseline

    @property
    def cl_rms_baseline(self) -> float:
        return self._cl_rms_baseline

    @property
    def cs_rms_baseline(self) -> float:
        return self._cs_rms_baseline

    def _define_spaces(self) -> None:
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        b = _OBS_BOUND
        if self._obs_mode == "probes":
            obs_dim = self._history.total_dim + (2 if self._include_prev_action else 0)
            self.observation_space = spaces.Box(low=-b, high=b, shape=(obs_dim,), dtype=np.float32)
        else:
            self.observation_space = spaces.Dict({
                "xy_mid": spaces.Box(-b, b, shape=(5, self._ny, self._nx), dtype=np.float32),
                "xz_mid": spaces.Box(-b, b, shape=(5, self._nz, self._nx), dtype=np.float32),
                "yz_wake": spaces.Box(-b, b, shape=(4, self._nz, self._ny), dtype=np.float32),
                "state": spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
            })

    def _apply_jet_action(self, ay: float, az: float) -> None:
        if ay == 0.0 and az == 0.0:
            self._solver.clear_wall_velocities()
            return
        sy, sz = np.float32(ay), np.float32(az)
        ux = np.concatenate((sy * self._jets.ux_y_unit, sz * self._jets.ux_z_unit))
        uy = np.concatenate((sy * self._jets.uy_y_unit, sz * self._jets.uy_z_unit))
        uz = np.concatenate((sy * self._jets.uz_y_unit, sz * self._jets.uz_z_unit))
        self._solver.set_wall_velocity_cells(self._jets.flat_indices, ux, uy, uz)

    def _forces_to_coeffs(
        self, fx_m: float, fy_m: float, fz_m: float, fy_rms: float, fz_rms: float
    ) -> tuple[float, float, float, float, float, bool]:
        vals = (fx_m, fy_m, fz_m, fy_rms, fz_rms)
        if self._solver.is_diverged() or not all(np.isfinite(v) for v in vals):
            return 0.0, 0.0, 0.0, 0.0, 0.0, True
        q_inf = 0.5 * self._rho0 * (self._u_inlet**2) * self._area
        coeffs = tuple(v / q_inf for v in vals)
        if not all(np.isfinite(c) for c in coeffs):
            return 0.0, 0.0, 0.0, 0.0, 0.0, True
        # Round to 11 decimals (4 orders finer than float32 solver precision) to suppress ~1e-15
        # OpenMP reduction-order jitter that trips Gymnasium check_env's exact float `==` check.
        cd, cl, cs, cl_r, cs_r = (round(float(c), 11) for c in coeffs)
        return cd, cl, cs, cl_r, cs_r, False

    def _cold_warmup(self) -> tuple[float, float, float, float, float, bool]:
        self._solver.reset()
        self._solver.set_obstacle_mask(self._mask)
        if self._curved_links is not None and self._curved_links[0].shape[0] > 0:
            self._solver.set_curved_boundary_links(*self._curved_links)
        if self._warmup_steps >= 20:
            # Settle startup transient briefly before firing asymmetric 3D jet pulse.
            settle_steps = min(300, max(1, self._warmup_steps // 4))
            pulse_steps = min(200, max(1, self._warmup_steps // 10))
            self._solver.step(settle_steps)
            self._apply_jet_action(*_SYMMETRY_BREAK_ACTION)
            self._solver.step(pulse_steps)
            self._solver.clear_wall_velocities()
            rem_steps = self._warmup_steps - settle_steps - pulse_steps
        else:
            rem_steps = self._warmup_steps

        win = min(self._baseline_window, rem_steps)
        stride = min(self._force_sample_stride, win)
        stats = self._solver.step_and_sample_forces(rem_steps, win, stride)
        cd_b, cl_b, cs_b, cl_r, cs_r, diverged = self._forces_to_coeffs(
            stats.fx_mean, stats.fy_mean, stats.fz_mean, stats.fy_rms, stats.fz_rms
        )
        self._cd_baseline, self._cl_rms_baseline, self._cs_rms_baseline = cd_b, cl_r, cs_r
        self._reset_cl_mean, self._reset_cs_mean = cl_b, cs_b
        if not diverged and self._use_snapshot:
            self._solver.save_snapshot()
        return cd_b, cl_b, cs_b, cl_r, cs_r, diverged

    def _pack_slice(self, arrays: tuple[NDArray[np.floating], ...]) -> NDArray[np.float32]:
        out = np.empty((len(arrays), *arrays[0].shape), dtype=np.float32)
        for i, arr in enumerate(arrays):
            out[i] = arr
        if self._solver.is_diverged() or not np.all(np.isfinite(out)):
            np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(out, -_OBS_BOUND, _OBS_BOUND, out=out)
        return out

    def _build_observation(self, *, is_reset: bool) -> Any:
        if self._obs_mode == "probes":
            frame = self._probes.sample_solver(self._solver)
            if self._solver.is_diverged() or not np.all(np.isfinite(frame)):
                np.nan_to_num(frame, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(frame, -_OBS_BOUND, _OBS_BOUND, out=frame)
            hist = self._history.reset(frame) if is_reset else self._history.push(frame)
            if not self._include_prev_action:
                return hist
            out = np.empty(hist.size + 2, dtype=np.float32)
            out[:-2] = hist
            out[-2] = np.float32(self._prev_action[0])
            out[-1] = np.float32(self._prev_action[1])
            return out

        rho = self._solver.density()
        ux = self._solver.velocity_x()
        uy = self._solver.velocity_y()
        uz = self._solver.velocity_z()
        inv_u, r0 = np.float32(1.0 / self._u_inlet), np.float32(self._rho0)
        zm, ym, xw = self._z_mid, self._y_mid, self._x_wake
        return {
            "xy_mid": self._pack_slice(
                (rho[zm] - r0, ux[zm] * inv_u, uy[zm] * inv_u, uz[zm] * inv_u, self._mask[zm])
            ),
            "xz_mid": self._pack_slice((
                rho[:, ym] - r0,
                ux[:, ym] * inv_u,
                uy[:, ym] * inv_u,
                uz[:, ym] * inv_u,
                self._mask[:, ym],
            )),
            "yz_wake": self._pack_slice((
                rho[:, :, xw] - r0,
                ux[:, :, xw] * inv_u,
                uy[:, :, xw] * inv_u,
                uz[:, :, xw] * inv_u,
            )),
            "state": np.array(self._prev_action, dtype=np.float32),
        }

    def flow_gpu_tensor(self, device_id: int | None = None) -> Any:
        """Export (4, nz, ny, nx) [rho, ux, uy, uz] tensor via zero-copy 3D DLPack (lazy torch)."""
        import torch

        views = (
            self._solver.density_device(),
            self._solver.velocity_x_device(),
            self._solver.velocity_y_device(),
            self._solver.velocity_z_device(),
        )
        tensor = torch.stack([torch.from_dlpack(v) for v in views], dim=0)
        if device_id is not None:
            target = f"cuda:{int(device_id)}"
            if not tensor.is_cuda or tensor.device.index != int(device_id):
                tensor = tensor.to(target)
        return tensor

    def _build_info(
        self, cd_m: float, cl_m: float, cs_m: float, cl_r: float, cs_r: float, diverged: bool
    ) -> dict[str, Any]:
        drag_red_pct = (
            100.0 * (self._cd_baseline - cd_m) / self._cd_baseline
            if (not diverged and self._cd_baseline > 1e-12)
            else 0.0
        )
        return {
            "cd_mean": float(cd_m),
            "cl_mean": float(cl_m),
            "cs_mean": float(cs_m),
            "cl_rms": float(cl_r),
            "cs_rms": float(cs_r),
            "transverse_rms": float(np.hypot(cl_r, cs_r)),
            "cd_baseline": float(self._cd_baseline),
            "cl_rms_baseline": float(self._cl_rms_baseline),
            "cs_rms_baseline": float(self._cs_rms_baseline),
            "drag_reduction_pct": float(drag_red_pct),
            "jet_action": (float(self._prev_action[0]), float(self._prev_action[1])),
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
        self._prev_action = (0.0, 0.0)
        if cold_reset or not self._use_snapshot or not self._solver.has_snapshot():
            cd_m, cl_m, cs_m, cl_r, cs_r, diverged = self._cold_warmup()
        else:
            self._solver.restore_snapshot()
            self._solver.clear_wall_velocities()
            diverged = self._solver.is_diverged()
            cd_m = 0.0 if diverged else self._cd_baseline
            cl_m = 0.0 if diverged else self._reset_cl_mean
            cs_m = 0.0 if diverged else self._reset_cs_mean
            cl_r = 0.0 if diverged else self._cl_rms_baseline
            cs_r = 0.0 if diverged else self._cs_rms_baseline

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
                cd_m = cl_m = cs_m = cl_r = cs_r = 0.0

        self._initialized = True
        obs = self._build_observation(is_reset=True)
        return obs, self._build_info(cd_m, cl_m, cs_m, cl_r, cs_r, diverged)

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if not self._initialized:
            raise RuntimeError("Environment must be reset() before calling step().")
        act = np.asarray(action, dtype=np.float64)
        if act.shape != (2,):
            raise ValueError(f"Action must have shape (2,), got {act.shape}.")
        if not np.all(np.isfinite(act)):
            raise ValueError(f"Action must be finite, got {act}.")
        target_y = float(np.clip(act[0], -1.0, 1.0))
        target_z = float(np.clip(act[1], -1.0, 1.0))

        base_steps, rem_steps = divmod(self._n_substeps, self._ramp_chunks)
        prev_y, prev_z = self._prev_action
        chunks: list[ForceStats] = []
        last_y, last_z = prev_y, prev_z
        for idx in range(self._ramp_chunks):
            chunk_steps = base_steps + (1 if idx < rem_steps else 0)
            alpha = (idx + 1) / self._ramp_chunks
            ay_c = (1.0 - alpha) * prev_y + alpha * target_y
            az_c = (1.0 - alpha) * prev_z + alpha * target_z
            self._apply_jet_action(ay_c, az_c)
            last_y, last_z = ay_c, az_c
            eff_stride = min(self._force_sample_stride, chunk_steps)
            stats = self._solver.step_and_sample_forces(chunk_steps, chunk_steps, eff_stride)
            chunks.append(stats)
            if stats.diverged:
                break

        self._prev_action = (last_y, last_z)
        self._ep_step += 1

        fx_m, fy_m, fz_m, fy_rms, fz_rms = merge_force_stats_3d(chunks)
        cd_m, cl_m, cs_m, cl_r, cs_r, diverged = self._forces_to_coeffs(
            fx_m, fy_m, fz_m, fy_rms, fz_rms
        )
        if diverged:
            reward = _DIVERGENCE_PENALTY
        else:
            raw_r = (
                (self._cd_baseline - cd_m)
                - self._w_transverse * float(np.hypot(cl_m, cs_m))
                - self._w_act * (target_y * target_y + target_z * target_z)
            )
            reward = float(np.clip(raw_r, -_REWARD_CLIP, _REWARD_CLIP))

        terminated = diverged
        truncated = (not terminated) and (self._ep_step >= self._max_steps)
        obs = self._build_observation(is_reset=False)
        info = self._build_info(cd_m, cl_m, cs_m, cl_r, cs_r, diverged)
        return obs, reward, terminated, truncated, info

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode is None:
            return None
        if not self._initialized:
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
