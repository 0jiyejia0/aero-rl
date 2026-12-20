"""Internal actuation geometry and force-statistics helpers for AFC environments."""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from aero_rl._core import ForceStats
from aero_rl.probes import ProbeArray

JetProfile = Literal["cosine", "uniform"]


@dataclass(frozen=True, slots=True)
class SyntheticJetSpec:
    """Precomputed mirror-symmetric +-90 deg synthetic-jet cells and unit velocities."""

    top_coords: NDArray[np.intp]
    bot_coords: NDArray[np.intp]
    flat_indices: NDArray[np.int64]
    ux_unit: NDArray[np.float32]
    uy_unit: NDArray[np.float32]


def build_znmf_cylinder_jets(
    mask: NDArray[np.uint8],
    cx: float,
    cy: float,
    half_angle_deg: float,
    v_jet_max: float,
    jet_profile: JetProfile,
) -> SyntheticJetSpec:
    """Identify mirror-symmetric +-90 deg surface jet cells and unit-action ZNMF velocities."""
    ny, nx = mask.shape
    solid = mask != 0
    fluid = ~solid
    has_fluid_nb = (
        fluid[:-2, :-2] | fluid[:-2, 1:-1] | fluid[:-2, 2:]
        | fluid[1:-1, :-2] | fluid[1:-1, 2:]
        | fluid[2:, :-2] | fluid[2:, 1:-1] | fluid[2:, 2:]
    )
    surface = np.zeros_like(solid)
    surface[1:-1, 1:-1] = solid[1:-1, 1:-1] & has_fluid_nb

    ys, xs = np.nonzero(surface)
    theta = np.arctan2(ys.astype(np.float64) - cy, xs.astype(np.float64) - cx)
    half_rad = np.deg2rad(half_angle_deg)
    tol = 1e-9

    top_sel = np.abs(theta - 0.5 * np.pi) <= (half_rad + tol)
    bot_sel = np.abs(theta + 0.5 * np.pi) <= (half_rad + tol)
    top_ys, top_xs, top_theta = ys[top_sel], xs[top_sel], theta[top_sel]
    bot_ys, bot_xs = ys[bot_sel], xs[bot_sel]

    top_order = np.lexsort((top_ys, top_xs))
    bot_order = np.lexsort(((ny - 1) - bot_ys, bot_xs))
    top_ys, top_xs, top_theta = top_ys[top_order], top_xs[top_order], top_theta[top_order]
    bot_ys, bot_xs = bot_ys[bot_order], bot_xs[bot_order]

    if top_ys.size == 0:
        raise ValueError("No surface jet cells found; increase diameter or jet_half_angle_deg.")
    if (
        top_ys.size != bot_ys.size
        or not np.array_equal(top_xs, bot_xs)
        or not np.array_equal(bot_ys, (ny - 1) - top_ys)
    ):
        raise ValueError("Top and bottom +-90 deg jet cells must be exact vertical mirrors.")

    dtheta = np.abs(top_theta - 0.5 * np.pi)
    weights = (
        np.cos(0.5 * np.pi * np.clip(dtheta / half_rad, 0.0, 1.0))
        if jet_profile == "cosine"
        else np.ones_like(dtheta)
    )
    speed = v_jet_max * weights
    # Top cell blows outward (+n_top); mirror bottom cell sucks inward (-n_bot = (-cos, +sin)).
    # Mirror link pairs satisfy c_i . u_top + c_i' . u_bot == 0 identically (exact discrete ZNMF).
    ux_top = (speed * np.cos(top_theta)).astype(np.float32)
    uy_top = (speed * np.sin(top_theta)).astype(np.float32)
    ux_bot = (-ux_top).astype(np.float32)
    uy_bot = uy_top.copy()

    return SyntheticJetSpec(
        top_coords=np.column_stack((top_ys, top_xs)).astype(np.intp),
        bot_coords=np.column_stack((bot_ys, bot_xs)).astype(np.intp),
        flat_indices=np.concatenate((top_ys * nx + top_xs, bot_ys * nx + bot_xs)).astype(np.int64),
        ux_unit=np.concatenate((ux_top, ux_bot)),
        uy_unit=np.concatenate((uy_top, uy_bot)),
    )


def merge_force_stats(chunks: list[ForceStats]) -> tuple[float, float, float]:
    """Exactly combine per-chunk ForceStats via parallel variance merging."""
    total_n = sum(c.sample_count for c in chunks)
    if total_n == 0:
        return 0.0, 0.0, 0.0
    fx_mean = sum(c.sample_count * c.fx_mean for c in chunks) / total_n
    fy_mean = sum(c.sample_count * c.fy_mean for c in chunks) / total_n
    fy_var = (
        sum(
            c.sample_count * (c.fy_rms * c.fy_rms + (c.fy_mean - fy_mean) ** 2)
            for c in chunks
        )
        / total_n
    )
    return float(fx_mean), float(fy_mean), float(np.sqrt(max(0.0, fy_var)))


class BatchedProbeObserver:
    """Batched NumPy and GPU-Native DLPack probe sampler with per-slot sliding history."""

    def __init__(
        self,
        probes: ProbeArray,
        num_envs: int,
        history_len: int,
        include_prev_action: bool,
        obs_bound: float,
        obs_noise_std: float = 0.0,
    ) -> None:
        self._probes = probes
        self._num_envs = int(num_envs)
        self._history_len = int(history_len)
        self._include_prev_action = bool(include_prev_action)
        self._obs_bound = float(obs_bound)
        self._obs_noise_std = float(obs_noise_std)
        self._hist_np = np.zeros(
            (self._num_envs, self._history_len, probes.n_features), dtype=np.float32
        )
        # Lazy GPU-resident tensors (zero torch import unless *_gpu is invoked).
        self._gpu_device: Any = None
        self._ys_gpu: Any = None
        self._xs_gpu: Any = None
        self._hist_gpu: Any = None
        self._prev_action_gpu: Any = None
        self._gpu_rng: Any = None
        self._gpu_seed: int | None = None

    def seed_gpu(self, seed: int | None) -> None:
        """Seed the VRAM-resident sensor-noise RNG for reproducible noisy GPU rollouts."""
        if seed is None:
            return
        self._gpu_seed = int(seed)
        if self._gpu_rng is not None:
            self._gpu_rng.manual_seed(self._gpu_seed)

    def _sample_np(
        self, solver: Any, rng: np.random.Generator | None = None
    ) -> NDArray[np.float32]:
        rho, ux, uy = solver.density(), solver.velocity_x(), solver.velocity_y()
        ys, xs = self._probes.ys, self._probes.xs
        m = self._probes.n_probes
        frame = np.empty((self._num_envs, self._probes.n_features), dtype=np.float32)
        for ch_idx, field in enumerate(self._probes.fields):
            sl = slice(ch_idx * m, (ch_idx + 1) * m)
            if field == "pressure":
                frame[:, sl] = (rho[:, ys, xs] - self._probes._rho0) * self._probes._pressure_scale
            elif field == "ux":
                frame[:, sl] = ux[:, ys, xs] * self._probes._inv_u
            elif field == "uy":
                frame[:, sl] = uy[:, ys, xs] * self._probes._inv_u
            else:
                duy_2 = uy[:, ys, xs + 1] - uy[:, ys, xs - 1]
                dux_2 = ux[:, ys + 1, xs] - ux[:, ys - 1, xs]
                frame[:, sl] = (duy_2 - dux_2) * self._probes._vort_scale
        div_flags = solver.diverged_flags()
        if np.any(div_flags) or not np.all(np.isfinite(frame)):
            np.nan_to_num(frame, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        if self._obs_noise_std > 0.0:
            gen = np.random.default_rng() if rng is None else rng
            frame += gen.normal(0.0, self._obs_noise_std, size=frame.shape).astype(np.float32)
        if np.any(div_flags):
            frame[div_flags] = 0.0
        np.clip(frame, -self._obs_bound, self._obs_bound, out=frame)
        return frame

    def observe_np(
        self,
        solver: Any,
        prev_action: NDArray[np.float64],
        reset_mask: NDArray[np.bool_] | None = None,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float32]:
        frame = self._sample_np(solver, rng=rng)
        if reset_mask is None:
            if self._history_len > 1:
                self._hist_np[:, :-1, :] = self._hist_np[:, 1:, :]
            self._hist_np[:, -1, :] = frame
        elif bool(np.all(reset_mask)):
            self._hist_np[:] = frame[:, None, :]
        else:
            self._hist_np[reset_mask] = frame[reset_mask, None, :]
        flat = self._hist_np.reshape(self._num_envs, -1)
        if not self._include_prev_action:
            return flat.copy()
        out = np.empty((self._num_envs, flat.shape[1] + 1), dtype=np.float32)
        out[:, :-1] = flat
        out[:, -1] = prev_action.astype(np.float32)
        return out

    def sync_gpu_from_np(self) -> None:
        if self._hist_gpu is not None:
            import torch

            self._hist_gpu.copy_(torch.as_tensor(self._hist_np, device=self._gpu_device))
            self._prev_action_gpu.zero_()

    def _ensure_gpu(self, torch_mod: Any, device: Any, prev_action: NDArray[np.float64]) -> None:
        if self._hist_gpu is not None and self._gpu_device == device:
            return
        self._gpu_device = device
        self._ys_gpu = torch_mod.tensor(self._probes.ys, dtype=torch_mod.long, device=device)
        self._xs_gpu = torch_mod.tensor(self._probes.xs, dtype=torch_mod.long, device=device)
        self._hist_gpu = torch_mod.as_tensor(
            self._hist_np, dtype=torch_mod.float32, device=device
        ).clone()
        self._prev_action_gpu = torch_mod.as_tensor(
            prev_action.astype(np.float32)[:, None], device=device
        ).clone()
        self._gpu_rng = torch_mod.Generator(device=device)
        if self._gpu_seed is not None:
            self._gpu_rng.manual_seed(self._gpu_seed)

    def observe_gpu(
        self,
        solver: Any,
        prev_action: NDArray[np.float64],
        reset_mask: NDArray[np.bool_] | None = None,
    ) -> Any:
        """Gather probes directly from VRAM DLPack fields and update GPU history (zero D2H)."""
        import torch

        fields = self._probes.fields
        need_rho = "pressure" in fields
        need_vel = any(f != "pressure" for f in fields)
        rho_t = torch.from_dlpack(solver.density_device()) if need_rho else None
        ux_t = torch.from_dlpack(solver.velocity_x_device()) if need_vel else None
        uy_t = torch.from_dlpack(solver.velocity_y_device()) if need_vel else None
        ref_t = rho_t if rho_t is not None else ux_t
        assert ref_t is not None
        dev = ref_t.device
        self._ensure_gpu(torch, dev, prev_action)

        ys, xs = self._ys_gpu, self._xs_gpu
        parts: list[Any] = []
        rho0_f = float(self._probes._rho0)
        p_scale = float(self._probes._pressure_scale)
        inv_u = float(self._probes._inv_u)
        vort_scale = float(self._probes._vort_scale)
        for field in fields:
            if field == "pressure":
                assert rho_t is not None
                parts.append((rho_t[:, ys, xs] - rho0_f) * p_scale)
            elif field == "ux":
                assert ux_t is not None
                parts.append(ux_t[:, ys, xs] * inv_u)
            elif field == "uy":
                assert uy_t is not None
                parts.append(uy_t[:, ys, xs] * inv_u)
            else:
                assert ux_t is not None and uy_t is not None
                duy_2 = uy_t[:, ys, xs + 1] - uy_t[:, ys, xs - 1]
                dux_2 = ux_t[:, ys + 1, xs] - ux_t[:, ys - 1, xs]
                parts.append((duy_2 - dux_2) * vort_scale)

        frame = torch.cat(parts, dim=1)
        torch.nan_to_num_(frame, nan=0.0, posinf=0.0, neginf=0.0)
        if self._obs_noise_std > 0.0:
            # Generate sensor Gaussian noise directly in VRAM (zero PCIe copy; prev_action clean).
            noise = torch.randn(
                frame.shape, generator=self._gpu_rng, device=dev, dtype=torch.float32
            )
            frame.add_(noise, alpha=self._obs_noise_std)
        div_flags = solver.diverged_flags()
        if np.any(div_flags):
            div_t = torch.as_tensor(div_flags, dtype=torch.bool, device=dev)
            frame[div_t] = 0.0
        frame.clamp_(-self._obs_bound, self._obs_bound)

        if reset_mask is None:
            if self._history_len > 1:
                self._hist_gpu[:, :-1, :] = self._hist_gpu[:, 1:, :].clone()
            self._hist_gpu[:, -1, :] = frame
        elif bool(np.all(reset_mask)):
            self._hist_gpu[:] = frame.unsqueeze(1)
        else:
            rm_t = torch.as_tensor(reset_mask, dtype=torch.bool, device=dev)
            self._hist_gpu[rm_t] = frame[rm_t].unsqueeze(1)

        flat = self._hist_gpu.reshape(self._num_envs, -1)
        if not self._include_prev_action:
            return flat.clone()
        self._prev_action_gpu.copy_(
            torch.as_tensor(prev_action.astype(np.float32)[:, None], device=dev)
        )
        return torch.cat([flat, self._prev_action_gpu], dim=1)


def _select_aux_wake_indices(wake_probes: ProbeArray, n_per_channel: int = 4) -> NDArray[np.intp]:
    """Select representative pressure and uy indices from a wake ProbeArray for aux targets."""
    m = wake_probes.n_probes
    k = min(int(n_per_channel), m)
    base_idx = np.unique(np.linspace(0, m - 1, k, dtype=np.intp))
    selected: list[NDArray[np.intp]] = []
    for ch_name in ("pressure", "uy"):
        if ch_name in wake_probes.fields:
            ch_offset = wake_probes.fields.index(ch_name) * m
            selected.append(base_idx + ch_offset)
    if not selected:
        selected.append(base_idx)
    return np.ascontiguousarray(np.concatenate(selected), dtype=np.intp)


class PrivilegedStateObserver:
    """Zero-noise wake-probe + force-telemetry observer for Asymmetric Actor-Critic & Aux loss."""

    def __init__(
        self,
        wake_probes: ProbeArray,
        num_envs: int,
        include_prev_action: bool,
        obs_bound: float,
        n_aux_per_channel: int = 4,
    ) -> None:
        self._wake_probes = wake_probes
        self._obs_bound = float(obs_bound)
        self._wake_observer = BatchedProbeObserver(
            probes=wake_probes,
            num_envs=num_envs,
            history_len=1,
            include_prev_action=include_prev_action,
            obs_bound=obs_bound,
            obs_noise_std=0.0,
        )
        self._aux_idx_np = _select_aux_wake_indices(wake_probes, n_per_channel=n_aux_per_channel)
        self._aux_idx_gpu: Any = None
        self._gpu_device: Any = None

    @property
    def wake_probes(self) -> ProbeArray:
        return self._wake_probes

    @property
    def privileged_dim(self) -> int:
        extra_act = 1 if self._wake_observer._include_prev_action else 0
        return self._wake_probes.n_features + extra_act + 3

    @property
    def aux_dim(self) -> int:
        return 3 + int(self._aux_idx_np.size)

    def _pack_forces(
        self,
        cd_mean: NDArray[np.float64],
        cd_baseline: float | NDArray[np.float64],
        cl_mean: NDArray[np.float64],
        cl_rms: NDArray[np.float64],
        diverged: NDArray[np.bool_],
    ) -> NDArray[np.float32]:
        forces = np.stack(
            (cd_mean - np.asarray(cd_baseline, dtype=np.float64), cl_mean, cl_rms), axis=1
        ).astype(np.float32)
        if np.any(diverged) or not np.all(np.isfinite(forces)):
            np.nan_to_num(forces, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            forces[diverged] = 0.0
        np.clip(forces, -self._obs_bound, self._obs_bound, out=forces)
        return forces

    def observe_np(
        self,
        solver: Any,
        prev_action: NDArray[np.float64],
        *,
        cd_mean: NDArray[np.float64],
        cd_baseline: float | NDArray[np.float64],
        cl_mean: NDArray[np.float64],
        cl_rms: NDArray[np.float64],
        diverged: NDArray[np.bool_],
        reset_mask: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        wake_np = self._wake_observer.observe_np(solver, prev_action, reset_mask=reset_mask)
        forces_np = self._pack_forces(cd_mean, cd_baseline, cl_mean, cl_rms, diverged)
        priv_np = np.concatenate((wake_np, forces_np), axis=1)
        aux_np = np.concatenate((forces_np, wake_np[:, self._aux_idx_np]), axis=1)
        return priv_np, aux_np

    def sync_gpu_from_np(self) -> None:
        self._wake_observer.sync_gpu_from_np()

    def observe_gpu(
        self,
        solver: Any,
        prev_action: NDArray[np.float64],
        *,
        cd_mean: NDArray[np.float64],
        cd_baseline: float | NDArray[np.float64],
        cl_mean: NDArray[np.float64],
        cl_rms: NDArray[np.float64],
        diverged: NDArray[np.bool_],
        reset_mask: NDArray[np.bool_] | None = None,
    ) -> tuple[Any, Any]:
        """Gather zero-noise wake probes in VRAM and append force telemetry (zero D2H)."""
        import torch

        wake_gpu = self._wake_observer.observe_gpu(solver, prev_action, reset_mask=reset_mask)
        dev = wake_gpu.device
        if self._aux_idx_gpu is None or self._gpu_device != dev:
            self._gpu_device = dev
            self._aux_idx_gpu = torch.as_tensor(self._aux_idx_np, dtype=torch.long, device=dev)
        forces_np = self._pack_forces(cd_mean, cd_baseline, cl_mean, cl_rms, diverged)
        forces_gpu = torch.as_tensor(forces_np, dtype=torch.float32, device=dev)
        priv_gpu = torch.cat((wake_gpu, forces_gpu), dim=1)
        aux_gpu = torch.cat((forces_gpu, wake_gpu[:, self._aux_idx_gpu]), dim=1)
        return priv_gpu, aux_gpu
