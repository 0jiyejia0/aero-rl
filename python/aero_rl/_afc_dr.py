"""Domain-randomization, unsteady-gust, and variable-inlet helpers for 2D AFC environments."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from aero_rl._core import ForceResult, ForceStats, IBatchedSolver

GustType = Literal["sine", "step"]

_MAX_GUST_SPEED: float = 0.45
_MIN_GUST_SPEED: float = 1e-3


def validate_dr_gust_args(
    *,
    reynolds_range: tuple[float, float] | None,
    gust_amp: float,
    gust_period_steps: int,
    gust_type: str,
    u_inlet: float,
) -> None:
    """Validate optional cross-Re domain randomization and unsteady gust arguments."""
    if reynolds_range is not None:
        if len(reynolds_range) != 2:
            raise ValueError("reynolds_range must be a (re_min, re_max) 2-tuple.")
        re_min, re_max = float(reynolds_range[0]), float(reynolds_range[1])
        if not (np.isfinite(re_min) and np.isfinite(re_max) and 0.0 < re_min <= re_max):
            raise ValueError(
                f"reynolds_range must satisfy 0 < re_min <= re_max, got {reynolds_range}."
            )
    if gust_type not in ("sine", "step"):
        raise ValueError(f"Unknown gust_type {gust_type!r}; expected 'sine' or 'step'.")
    if not (np.isfinite(gust_amp) and gust_amp >= 0.0):
        raise ValueError(f"gust_amp must be finite and >= 0, got {gust_amp}.")
    if int(gust_period_steps) < 1:
        raise ValueError(f"gust_period_steps must be >= 1, got {gust_period_steps}.")
    u_hi = float(u_inlet) * (1.0 + float(gust_amp))
    u_lo = float(u_inlet) * (1.0 - float(gust_amp))
    if not (u_lo > _MIN_GUST_SPEED and u_hi < _MAX_GUST_SPEED):
        raise ValueError(
            f"Gust velocity bounds [{u_lo:.4f}, {u_hi:.4f}] must lie inside "
            f"({_MIN_GUST_SPEED}, {_MAX_GUST_SPEED})."
        )


def compute_gust_u_inlet(
    u0: float,
    gust_amp: float,
    gust_period_steps: int,
    gust_type: GustType,
    step_pos: float | NDArray[np.float64],
    phases: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate subsonic unsteady gust velocity u_inlet(t) for sine or bipolar step impulses."""
    t_arr = np.asarray(step_pos, dtype=np.float64)
    p_arr = np.asarray(phases, dtype=np.float64)
    if gust_amp <= 0.0:
        return np.broadcast_to(np.float64(u0), np.broadcast_shapes(t_arr.shape, p_arr.shape)).copy()
    if gust_type == "sine":
        omega = 2.0 * np.pi / float(gust_period_steps)
        return float(u0) * (1.0 + float(gust_amp) * np.sin(omega * t_arr + p_arr))
    # Smoothly ramped bipolar step impulse: [0, 0.25) nominal, [0.25, 0.50) +A,
    # [0.50, 0.75) -A, [0.75, 1) nominal. A short cosine edge (6% of cycle, disabled on tiny
    # cycles <= 12 steps) prevents unphysical 1-step LBM compressibility shockwaves.
    cycle = np.mod(t_arr / float(gust_period_steps) + p_arr / (2.0 * np.pi), 1.0)
    if gust_period_steps <= 12:
        delta = np.where(
            (cycle >= 0.25) & (cycle < 0.50),
            float(gust_amp),
            np.where((cycle >= 0.50) & (cycle < 0.75), -float(gust_amp), 0.0),
        )
        return float(u0) * (1.0 + delta)

    r = 0.06
    def _ramp(x: NDArray[np.float64], x0: float, x1: float) -> NDArray[np.float64]:
        s = np.clip((x - x0) / (x1 - x0), 0.0, 1.0)
        return 0.5 * (1.0 - np.cos(np.pi * s))

    delta = (
        _ramp(cycle, 0.25 - 0.5 * r, 0.25 + 0.5 * r)
        - 2.0 * _ramp(cycle, 0.50 - 0.5 * r, 0.50 + 0.5 * r)
        + _ramp(cycle, 0.75 - 0.5 * r, 0.75 + 0.5 * r)
    ) * float(gust_amp)
    return float(u0) * (1.0 + delta)


class SingleSlotBatchedAdapter:
    """Thin ISolver-compatible wrapper over a batch_size=1 IBatchedSolver for variable u_inlet."""

    def __init__(self, batched_solver: IBatchedSolver) -> None:
        if batched_solver.batch_size() != 1:
            raise ValueError("SingleSlotBatchedAdapter requires batch_size == 1.")
        self._batched = batched_solver
        cfg = batched_solver.config()
        self._nu = float(cfg.nu)
        self._u_inlet = float(cfg.u_inlet)
        self._one = np.array([1], dtype=np.uint8)

    def reset(self) -> None:
        self._batched.reset_all()

    def set_obstacle_mask(self, mask: NDArray[np.uint8]) -> None:
        self._batched.set_obstacle_mask_all(mask)

    def set_curved_boundary_links(
        self,
        fluid_cells: NDArray[np.intp],
        dirs: NDArray[np.uint8],
        q_values: NDArray[np.float32],
    ) -> None:
        self._batched.set_curved_boundary_links_all(fluid_cells, dirs, q_values)

    def clear_curved_boundaries(self) -> None:
        self._batched.clear_curved_boundaries()

    def set_wall_velocity_cells(
        self,
        indices: NDArray[np.int64],
        ux: NDArray[np.float32],
        uy: NDArray[np.float32],
    ) -> None:
        self._batched.set_wall_velocity_cells_batched(
            indices,
            np.ascontiguousarray(ux[None, :]),
            np.ascontiguousarray(uy[None, :]),
        )

    def clear_wall_velocities(self) -> None:
        self._batched.clear_wall_velocities()

    def save_snapshot(self) -> None:
        self._batched.save_snapshot_from_env(0)

    def restore_snapshot(self) -> None:
        self._batched.restore_snapshot_masked(self._one)

    def has_snapshot(self) -> bool:
        return bool(self._batched.has_snapshot())

    def step(self, n_steps: int = 1) -> None:
        self._batched.step(int(n_steps))

    def step_and_sample_forces(
        self, total_steps: int, sample_window: int, sample_stride: int = 1
    ) -> ForceStats:
        return self._batched.step_and_sample_forces(total_steps, sample_window, sample_stride)[0]

    def compute_forces(self) -> ForceResult:
        return self._batched.compute_forces()[0]

    def density(self) -> NDArray[np.float32]:
        return self._batched.density()[0]

    def velocity_x(self) -> NDArray[np.float32]:
        return self._batched.velocity_x()[0]

    def velocity_y(self) -> NDArray[np.float32]:
        return self._batched.velocity_y()[0]

    def density_device(self) -> Any:
        return self._batched.density_device()

    def velocity_x_device(self) -> Any:
        return self._batched.velocity_x_device()

    def velocity_y_device(self) -> Any:
        return self._batched.velocity_y_device()

    def is_diverged(self) -> bool:
        return bool(self._batched.diverged_flags()[0])

    def step_count(self) -> int:
        return int(self._batched.step_counts()[0])

    def total_mass(self) -> float:
        return float(self._batched.total_masses()[0])

    def config(self) -> Any:
        return self._batched.config()

    def set_inlet_velocity(self, u_inlet: float) -> None:
        self._u_inlet = float(u_inlet)
        self._batched.set_slot_flow_params(
            np.array([self._nu], dtype=np.float32),
            np.array([self._u_inlet], dtype=np.float32),
        )

    def set_viscosity(self, nu: float) -> None:
        self._nu = float(nu)
        self._batched.set_slot_flow_params(
            np.array([self._nu], dtype=np.float32),
            np.array([self._u_inlet], dtype=np.float32),
        )


class BatchedDRGustController:
    """Manages cross-Re snapshot pool, baseline tables, and unsteady gusts for batched AFC."""

    def __init__(
        self,
        *,
        num_envs: int,
        diameter: float,
        u_inlet: float,
        nominal_reynolds: float,
        nu: float,
        reynolds_range: tuple[float, float] | None,
        gust_amp: float,
        gust_period_steps: int,
        gust_type: GustType,
    ) -> None:
        self.num_envs = int(num_envs)
        self.diameter = float(diameter)
        self.u_inlet = float(u_inlet)
        self.nominal_reynolds = float(nominal_reynolds)
        self.reynolds_range = reynolds_range
        self.gust_amp = float(gust_amp)
        self.gust_period_steps = int(gust_period_steps)
        self.gust_type: GustType = gust_type

        self.slot_reynolds = np.full(self.num_envs, self.nominal_reynolds, dtype=np.float64)
        self.slot_nu = np.full(self.num_envs, nu, dtype=np.float32)
        self.slot_u_inlet = np.full(self.num_envs, self.u_inlet, dtype=np.float32)
        self.slot_gust_phase = np.zeros(self.num_envs, dtype=np.float64)
        self.slot_cd_baseline = np.zeros(self.num_envs, dtype=np.float64)
        self.re_baseline_grid: NDArray[np.float64] | None = None
        self.cd_baseline_grid: NDArray[np.float64] | None = None
        self.cl_rms_baseline_grid: NDArray[np.float64] | None = None
        self.snap_log_re: NDArray[np.float64] | None = None

    @property
    def dr_active(self) -> bool:
        return self.reynolds_range is not None

    @property
    def gust_active(self) -> bool:
        return self.gust_amp > 0.0

    @property
    def active(self) -> bool:
        return self.dr_active or self.gust_active

    def set_uniform_baseline(self, cd_baseline: float) -> None:
        """Record single-Re baseline across all slots and clear the multi-Re snapshot index."""
        self.slot_cd_baseline.fill(cd_baseline)
        self.snap_log_re = None

    def _save_re_snapshot_pool(
        self,
        solver: IBatchedSolver,
        re_grid: NDArray[np.float64],
        valid_idx: NDArray[np.intp],
    ) -> None:
        """Save up to K=8 log-spaced pre-warmed Re snapshots into the VRAM pool."""
        k_snap = min(8, int(valid_idx.size))
        pick = np.unique(np.round(np.linspace(0, valid_idx.size - 1, k_snap)).astype(np.intp))
        snap_envs = valid_idx[pick]
        for sid, src_env in enumerate(snap_envs):
            solver.save_snapshot_slot(int(sid), int(src_env))
        self.snap_log_re = np.log(re_grid[snap_envs])

    def cold_warmup_dr(
        self,
        *,
        solver: IBatchedSolver,
        mask: NDArray[np.uint8],
        curved_links: tuple[Any, ...] | None,
        warmup_steps: int,
        baseline_window: int,
        force_sample_stride: int,
        symmetry_break_action: float,
        apply_jet_fn: Callable[[NDArray[np.float64]], None],
        forces_to_coeffs_fn: Callable[
            [float, float, float, bool], tuple[float, float, float, bool]
        ],
    ) -> tuple[float, float, float]:
        """Warm up all B slots across log-spaced Re to populate baseline tables & snapshot pool."""
        assert self.reynolds_range is not None
        re_min, re_max = self.reynolds_range
        re_grid = (
            np.geomspace(re_min, re_max, self.num_envs, dtype=np.float64)
            if self.num_envs > 1
            else np.array([self.nominal_reynolds], dtype=np.float64)
        )
        nu_grid = ((self.u_inlet * self.diameter) / re_grid).astype(np.float32)
        solver.set_obstacle_mask_all(mask)
        if curved_links is not None and curved_links[0].shape[0] > 0:
            solver.set_curved_boundary_links_all(*curved_links)
        solver.set_slot_flow_params(nu_grid, None)
        solver.reset_all()

        if warmup_steps >= 20:
            pulse_steps = min(200, max(1, warmup_steps // 10))
            apply_jet_fn(np.full(self.num_envs, symmetry_break_action, dtype=np.float64))
            solver.step(pulse_steps)
            solver.clear_wall_velocities()
            rem_steps = warmup_steps - pulse_steps
        else:
            rem_steps = warmup_steps

        win = min(baseline_window, rem_steps)
        stride = min(force_sample_stride, win)
        stats_list = solver.step_and_sample_forces(rem_steps, win, stride)
        cd_grid = np.zeros(self.num_envs, dtype=np.float64)
        cl_grid = np.zeros(self.num_envs, dtype=np.float64)
        cl_rms_grid = np.zeros(self.num_envs, dtype=np.float64)
        healthy = np.zeros(self.num_envs, dtype=np.bool_)
        for b, st in enumerate(stats_list):
            cd_b, cl_b, cl_rms_b, is_div = forces_to_coeffs_fn(
                st.fx_mean, st.fy_mean, st.fy_rms, bool(st.diverged)
            )
            cd_grid[b], cl_grid[b], cl_rms_grid[b], healthy[b] = cd_b, cl_b, cl_rms_b, (not is_div)

        valid_idx = np.nonzero(healthy)[0]
        if valid_idx.size == 0:
            self.re_baseline_grid = re_grid
            self.cd_baseline_grid = cd_grid
            self.cl_rms_baseline_grid = cl_rms_grid
            self.slot_cd_baseline.fill(0.0)
            return 0.0, 0.0, 0.0

        self.re_baseline_grid = re_grid[valid_idx]
        self.cd_baseline_grid = cd_grid[valid_idx]
        self.cl_rms_baseline_grid = cl_rms_grid[valid_idx]
        mid_pos = int(valid_idx[valid_idx.size // 2])
        self.slot_cd_baseline[:] = np.interp(
            self.slot_reynolds, self.re_baseline_grid, self.cd_baseline_grid
        )
        self._save_re_snapshot_pool(solver, re_grid, valid_idx)
        return (
            float(np.median(self.cd_baseline_grid)),
            float(np.median(self.cl_rms_baseline_grid)),
            float(cl_grid[mid_pos]),
        )

    def restore_snapshots(self, solver: IBatchedSolver, mask: NDArray[np.bool_]) -> None:
        """Restore reset slots from either slot 0 or their nearest log-Re snapshot pool slot."""
        if not np.any(mask) or not solver.has_snapshot():
            return
        if self.snap_log_re is None or self.snap_log_re.size <= 1:
            solver.restore_snapshot_masked(mask)
            return
        log_re = np.log(np.maximum(self.slot_reynolds, 1e-6))
        nearest = np.argmin(np.abs(log_re[:, None] - self.snap_log_re[None, :]), axis=1)
        for sid in np.unique(nearest[mask]):
            solver.restore_snapshot_slot_masked(int(sid), mask & (nearest == sid))

    def sample_slots(
        self,
        solver: IBatchedSolver,
        mask: NDArray[np.bool_],
        rng: np.random.Generator,
        opts: dict[str, Any] | None = None,
    ) -> None:
        """Sample per-slot Re_b and gust phases for reset slots and push flow params to solver."""
        options = opts or {}
        if self.reynolds_range is not None:
            re_override = options.get("reynolds")
            if re_override is not None:
                arr = np.asarray(re_override, dtype=np.float64)
                if arr.ndim == 0:
                    arr = np.full(self.num_envs, float(arr), dtype=np.float64)
                if arr.shape != (self.num_envs,) or np.any(arr <= 0.0):
                    raise ValueError(f"reynolds override must be > 0 scalar or ({self.num_envs},).")
                drawn_re = arr
            else:
                re_min, re_max = self.reynolds_range
                drawn_re = np.exp(rng.uniform(np.log(re_min), np.log(re_max), size=self.num_envs))
            self.slot_reynolds[mask] = drawn_re[mask]
            self.slot_nu[mask] = (
                (self.u_inlet * self.diameter) / self.slot_reynolds[mask]
            ).astype(np.float32)
            if self.re_baseline_grid is not None and self.cd_baseline_grid is not None:
                self.slot_cd_baseline[mask] = np.interp(
                    self.slot_reynolds[mask], self.re_baseline_grid, self.cd_baseline_grid
                )
        if self.gust_amp > 0.0:
            gp_override = options.get("gust_phase")
            if gp_override is not None:
                gp = np.asarray(gp_override, dtype=np.float64)
                if gp.ndim == 0:
                    gp = np.full(self.num_envs, float(gp), dtype=np.float64)
                if gp.shape != (self.num_envs,):
                    raise ValueError(f"gust_phase must be scalar or ({self.num_envs},).")
                self.slot_gust_phase[mask] = gp[mask]
            else:
                self.slot_gust_phase[mask] = rng.uniform(0.0, 2.0 * np.pi, size=self.num_envs)[mask]
            # Hold nominal u0 on reset slots while staggered phase advance runs.
            self.slot_u_inlet[mask] = np.float32(self.u_inlet)
        if self.active:
            solver.set_slot_flow_params(self.slot_nu, self.slot_u_inlet)

    def apply_initial_gust(self, solver: IBatchedSolver, mask: NDArray[np.bool_]) -> None:
        """Apply t=0 gust inlet speed to reset slots after phase staggering finishes."""
        if not self.gust_active:
            return
        u_init = compute_gust_u_inlet(
            self.u_inlet, self.gust_amp, self.gust_period_steps,
            self.gust_type, 0.0, self.slot_gust_phase,
        )
        self.slot_u_inlet[mask] = u_init[mask].astype(np.float32)
        solver.set_slot_flow_params(self.slot_nu, self.slot_u_inlet)

    def step_gust_chunk(
        self, solver: IBatchedSolver, ep_steps: NDArray[np.int64], alpha: float
    ) -> None:
        """Advance unsteady gust inlet velocity for a ramp chunk and push to solver."""
        step_pos = (
            ep_steps.astype(np.float64) + alpha
            if (self.gust_type == "sine" or self.gust_period_steps > 12)
            else ep_steps.astype(np.float64)
        )
        self.slot_u_inlet = compute_gust_u_inlet(
            self.u_inlet, self.gust_amp, self.gust_period_steps,
            self.gust_type, step_pos, self.slot_gust_phase,
        ).astype(np.float32)
        solver.set_slot_flow_params(self.slot_nu, self.slot_u_inlet)

    def attach_info(self, info: dict[str, Any]) -> None:
        """Populate per-slot DR/gust diagnostics into an env info dictionary when active."""
        if self.active:
            info["slot_reynolds"] = self.slot_reynolds.copy()
            info["slot_u_inlet"] = self.slot_u_inlet.copy()
            info["slot_cd_baseline"] = self.slot_cd_baseline.copy()
