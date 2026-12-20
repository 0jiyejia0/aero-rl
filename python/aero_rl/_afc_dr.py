"""Domain-randomization, unsteady-gust, and variable-inlet helpers for 2D AFC environments."""

from __future__ import annotations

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
