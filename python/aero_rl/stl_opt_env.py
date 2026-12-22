"""Gymnasium 3D CFD environment for STL + FFD + 2nd-order Bouzidi aerodynamic shape optimization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from aero_rl._core import (
    BoundaryCondition,
    CollisionModel,
    OutletModel,
    SolverConfig,
    SubgridModel,
    create_solver,
)
from aero_rl._stl_opt_utils import (
    build_stl_info,
    export_stl_opt_vtk,
    quiescent_gauge_offset,
    resolve_stl_geometry,
    validate_stl_env_args,
    wrench_vec,
)
from aero_rl.curved_boundary import mesh_curved_links
from aero_rl.ffd_3d import FFDParameterization
from aero_rl.mesh_3d import TriangleMesh, voxelize_assembly
from aero_rl.render_3d import render_3d_triview_frame

ObjectiveSTL = Literal["aero_balance", "drag", "lift_to_drag"]
ActionMode = Literal["delta", "absolute"]

_OBS_BOUND: float = 20.0
_REWARD_CLIP: float = 20.0
_CD_FLOOR: float = 0.05
_DIVERGENCE_PENALTY: float = -20.0
_GEOMETRY_PENALTY: float = -5.0


class STLShapeOptEnv(gym.Env[dict[str, NDArray[np.float32]], NDArray[np.float32]]):
    """General 3D STL + FFD + 2nd-order Bouzidi curved-boundary aerodynamic RL environment."""

    metadata: dict[str, Any] = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        *,
        nx: int = 160,
        ny: int = 56,
        nz: int = 64,
        target_length: float = 52.0,
        u_inlet: float = 0.07,
        reynolds: float = 1000.0,
        smagorinsky_cs: float = 0.16,
        sponge_width: int = 18,
        sponge_strength: float = 0.6,
        collision: CollisionModel = CollisionModel.RR,
        boundary: BoundaryCondition | None = None,
        outlet: OutletModel = OutletModel.ZouHePressure,
        outlet_sigma: float = 0.25,
        subgrid: SubgridModel = SubgridModel.Smagorinsky,
        hrr_sigma: float = 0.98,
        base_mesh: TriangleMesh | None = None,
        fixed_parts: Sequence[tuple[TriangleMesh, int]] | None = None,
        ffd: FFDParameterization | None = None,
        body_id: int = 1,
        allow_ground_touch: bool | None = None,
        include_surface: bool = False,
        use_curved_boundary: bool = True,
        objective: ObjectiveSTL = "aero_balance",
        action_mode: ActionMode = "delta",
        max_action_delta: float = 0.25,
        min_volume_ratio: float = 0.90,
        volume_penalty_weight: float = 20.0,
        lift_weight: float = 0.25,
        pitch_weight: float = 0.10,
        ref_area: float | None = None,
        ref_length: float | None = None,
        ref_point: tuple[float, float, float] | None = None,
        ref_area_axis: Literal["x", "y"] = "x",
        backend: str = "cpu",
        warmup_steps: int = 1200,
        n_substeps: int = 400,
        force_avg_window: int = 160,
        force_sample_stride: int = 10,
        max_steps: int = 12,
        margin: int = 2,
        min_body_y: float | None = None,
        reset_flow_on_step: bool = False,
        use_snapshot: bool = True,
        randomize_init: bool = False,
        init_noise: float = 0.15,
        slant_deg: float = 25.0,
        stilt_diameter: float = 0.036,
        render_mode: Literal["rgb_array"] | None = None,
    ) -> None:
        super().__init__()
        validate_stl_env_args(
            u_inlet=u_inlet,
            reynolds=reynolds,
            objective=objective,
            action_mode=action_mode,
            max_action_delta=max_action_delta,
            min_volume_ratio=min_volume_ratio,
            warmup_steps=warmup_steps,
            n_substeps=n_substeps,
            force_avg_window=force_avg_window,
            force_sample_stride=force_sample_stride,
            max_steps=max_steps,
            render_mode=render_mode,
        )
        self._nx, self._ny, self._nz = int(nx), int(ny), int(nz)
        self._backend = str(backend)
        self._u_inlet, self._rho0, self._body_id = float(u_inlet), 1.0, int(body_id)
        self._boundary = (
            BoundaryCondition.ChannelMovingGround if boundary is None else boundary
        )
        self._allow_ground_touch = (
            (self._boundary == BoundaryCondition.ChannelMovingGround)
            if allow_ground_touch is None
            else bool(allow_ground_touch)
        )
        self._include_surface, self._use_curved = bool(include_surface), bool(use_curved_boundary)
        self._objective: ObjectiveSTL = objective
        self._action_mode: ActionMode = action_mode
        self._max_action_delta = float(max_action_delta)
        self._min_volume_ratio = float(min_volume_ratio)
        self._vol_pen_weight = float(volume_penalty_weight)
        self._lift_weight, self._pitch_weight = float(lift_weight), float(pitch_weight)
        self._ref_area_axis = ref_area_axis
        self._warmup_steps, self._n_substeps = int(warmup_steps), int(n_substeps)
        self._force_avg_window = int(force_avg_window)
        self._force_sample_stride = int(force_sample_stride)
        self._max_steps, self._margin = int(max_steps), int(margin)
        self._reset_flow_on_step = bool(reset_flow_on_step)
        self._use_snapshot = bool(use_snapshot)
        self._randomize_init, self._init_noise = bool(randomize_init), float(init_noise)
        self.render_mode = render_mode

        self._geom = resolve_stl_geometry(
            grid=(self._nx, self._ny, self._nz),
            allow_ground_touch=self._allow_ground_touch,
            ref_area_axis=ref_area_axis,
            base_mesh=base_mesh,
            fixed_parts=fixed_parts,
            ffd=ffd,
            target_length=target_length,
            slant_deg=slant_deg,
            stilt_diameter=stilt_diameter,
            ref_area=ref_area,
            ref_length=ref_length,
            ref_point=ref_point,
            min_body_y=min_body_y,
        )

        # Lock reference scales permanently to prevent area-shrinkage reward hacking.
        nu = (self._u_inlet * self._geom.ref_length) / float(reynolds)
        cfg = SolverConfig(
            nx=self._nx,
            ny=self._ny,
            nz=self._nz,
            nu=nu,
            u_inlet=self._u_inlet,
            rho0=self._rho0,
            collision=collision,
            trt_magic=0.25,
            boundary=self._boundary,
            smagorinsky_cs=float(smagorinsky_cs),
            sponge_width=int(sponge_width),
            sponge_strength=float(sponge_strength),
            outlet=outlet,
            outlet_sigma=float(outlet_sigma),
            subgrid=subgrid,
            hrr_sigma=float(hrr_sigma),
        )
        self._solver = create_solver(self._backend, cfg)
        self._base_mask, self._base_links = self._build_mask_and_links(self._geom.base_mesh)
        self._base_ground_footprint = self._base_mask[:, 0, :].copy()
        self._base_w0_vec = (
            quiescent_gauge_offset(
                self._backend,
                (self._nx, self._ny, self._nz),
                self._base_mask,
                self._geom.ref_point,
                self._boundary,
                self._base_links,
            )
            if self._allow_ground_touch
            else np.zeros(6, dtype=np.float64)
        )

        self._z_mid = int(np.clip(round(self._geom.ref_point[2]), 0, self._nz - 1))
        self._y_mid = int(np.clip(round(self._geom.ref_point[1]), 0, self._ny - 1))
        wake_x = int(round(self._geom.base_mesh.bounds_max[0] + 0.25 * self._geom.ref_length))
        x_lim = max(2, self._nx - max(self._margin + 1, int(sponge_width) + 1))
        self._x_wake = int(np.clip(wake_x, 1, min(self._nx - 2, x_lim)))
        self._define_spaces()

        self._z = np.zeros(self._geom.ffd.n_params, dtype=np.float64)
        self._current_mesh: TriangleMesh = self._geom.base_mesh
        self._current_disp = np.zeros(self._geom.base_mesh.n_triangles, dtype=np.float64)
        self._mask: NDArray[np.uint8] | None = None
        self._curved_link_count = 0
        self._w0_vec = self._base_w0_vec.copy()
        self._base_coeffs: tuple[float, ...] | None = None
        self._base_raw_wrench = np.zeros(6, dtype=np.float64)
        self._last_metrics = np.array([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32)
        self._ep_step = 0

    def _define_spaces(self) -> None:
        d, b = self._geom.ffd.n_params, _OBS_BOUND
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(d,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "xy_mid": spaces.Box(-b, b, shape=(5, self._ny, self._nx), dtype=np.float32),
                "xz_mid": spaces.Box(-b, b, shape=(5, self._nz, self._nx), dtype=np.float32),
                "yz_wake": spaces.Box(-b, b, shape=(4, self._nz, self._ny), dtype=np.float32),
                "ffd_params": spaces.Box(-1.0, 1.0, shape=(d,), dtype=np.float32),
                "aero_metrics": spaces.Box(-b, b, shape=(5,), dtype=np.float32),
            }
        )

    def _build_mask_and_links(
        self, body_mesh: TriangleMesh
    ) -> tuple[
        NDArray[np.uint8],
        tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]] | None,
    ]:
        min_y = self._geom.min_body_y
        if min_y is not None and float(body_mesh.bounds_min[1]) < min_y:
            raise ValueError(
                f"Deformed body penetrated ground clearance (y_min={body_mesh.bounds_min[1]:.3f}"
                f" < {min_y:.3f})."
            )
        # Painter's order: rigid fixed parts first, deformable main body overwrites overlap.
        parts = [*self._geom.fixed_parts, (body_mesh, self._body_id)]
        mask = voxelize_assembly(
            parts,
            self._nx,
            self._ny,
            self._nz,
            margin=self._margin,
            allow_ground_touch=self._allow_ground_touch,
            include_surface=self._include_surface,
        )
        if not self._use_curved:
            return mask, None
        merged = TriangleMesh.merge([body_mesh, *[m for m, _ in self._geom.fixed_parts]])
        return mask, mesh_curved_links(merged, mask)

    def _apply_geometry(
        self,
        body_mesh: TriangleMesh,
        disp: NDArray[np.float64],
        mask: NDArray[np.uint8],
        links: tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]] | None,
        *,
        reset_solver: bool,
    ) -> None:
        self._current_mesh, self._current_disp, self._mask = body_mesh, disp, mask
        self._solver.set_obstacle_mask(mask)
        if links is not None and links[0].shape[0] > 0:
            self._solver.set_curved_boundary_links(*links)
            self._curved_link_count = int(links[0].shape[0])
        else:
            self._solver.clear_curved_boundaries()
            self._curved_link_count = 0
        if reset_solver:
            self._solver.reset()
        if self._allow_ground_touch and not np.array_equal(
            mask[:, 0, :], self._base_ground_footprint
        ):
            self._w0_vec = quiescent_gauge_offset(
                self._backend,
                (self._nx, self._ny, self._nz),
                mask,
                self._geom.ref_point,
                self._boundary,
                links,
            )
        else:
            self._w0_vec = self._base_w0_vec

    def _advance_and_sample_wrench(self, total_steps: int) -> tuple[NDArray[np.float64], bool]:
        """Ladd (1994) 2-step even/odd paired sampling eliminates bounce-back (-1)^t modes."""
        stride = max(2, self._force_sample_stride)
        n_pairs = max(1, min(total_steps, self._force_avg_window) // stride)
        settle = max(0, total_steps - n_pairs * stride)
        if settle > 0:
            self._solver.step(settle)
            if self._solver.is_diverged():
                return np.zeros(6, dtype=np.float64), True

        w_sum = np.zeros(6, dtype=np.float64)
        ref_pt = self._geom.ref_point
        for _ in range(n_pairs):
            self._solver.step(stride - 1)
            if self._solver.is_diverged():
                return np.zeros(6, dtype=np.float64), True
            wa = wrench_vec(self._solver.compute_wrench(*ref_pt))
            self._solver.step(1)
            if self._solver.is_diverged():
                return np.zeros(6, dtype=np.float64), True
            wb = wrench_vec(self._solver.compute_wrench(*ref_pt))
            w_sum += 0.5 * (wa + wb) - self._w0_vec
        return w_sum / float(n_pairs), False

    def _volume_and_area_ratios(self) -> tuple[float, float]:
        bv = self._geom.base_volume
        vol_ratio = float(self._current_mesh.volume / bv) if bv > 0.0 else 1.0
        full = TriangleMesh.merge([self._current_mesh, *[m for m, _ in self._geom.fixed_parts]])
        area_ratio = float(
            full.projected_area(self._ref_area_axis, resolution=128) / self._geom.diag_base_area
        )
        return round(vol_ratio, 6), round(area_ratio, 6)

    def _compute_coeffs_and_reward(
        self, wrench: NDArray[np.float64], diverged: bool
    ) -> tuple[tuple[float, ...], float, float, float, bool]:
        if diverged or self._solver.is_diverged() or not np.all(np.isfinite(wrench)):
            return (0.0,) * 6, 1.0, 1.0, _DIVERGENCE_PENALTY, True

        q_a = 0.5 * self._rho0 * (self._u_inlet**2) * self._geom.ref_area
        q_al = q_a * self._geom.ref_length
        raw_c = (
            wrench[0] / q_a,
            wrench[1] / q_a,
            wrench[2] / q_a,
            wrench[3] / q_al,
            wrench[4] / q_al,
            wrench[5] / q_al,
        )
        if not all(np.isfinite(v) for v in raw_c):
            return (0.0,) * 6, 1.0, 1.0, _DIVERGENCE_PENALTY, True
        # Round to 11 decimals to eliminate ~1e-15 OpenMP reduction-order jitter in check_env.
        coeffs = tuple(round(float(v), 11) for v in raw_c)
        cd, cl, _, _, _, cmz = coeffs
        vol_ratio, area_ratio = self._volume_and_area_ratios()

        vol_pen = 0.0
        if self._geom.base_volume > 0.0 and vol_ratio < self._min_volume_ratio:
            vol_pen = self._vol_pen_weight * (self._min_volume_ratio - vol_ratio)

        if self._objective == "drag":
            raw_r = -cd - vol_pen
        elif self._objective == "lift_to_drag":
            raw_r = (cl / max(cd, _CD_FLOOR)) - vol_pen
        else:
            raw_r = -(cd + self._lift_weight * max(0.0, cl) + self._pitch_weight * abs(cmz))
            raw_r -= vol_pen

        reward = float(np.clip(raw_r, -_REWARD_CLIP, _REWARD_CLIP))
        self._last_metrics = np.clip(
            np.array([cd, cl, cmz, vol_ratio, area_ratio], dtype=np.float32),
            -_OBS_BOUND,
            _OBS_BOUND,
        )
        return coeffs, vol_ratio, area_ratio, reward, False

    def _pack_slice(self, arrays: tuple[NDArray[np.floating], ...]) -> NDArray[np.float32]:
        out = np.empty((len(arrays), *arrays[0].shape), dtype=np.float32)
        for i, arr in enumerate(arrays):
            out[i] = arr
        if self._solver.is_diverged() or not np.all(np.isfinite(out)):
            np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(out, -_OBS_BOUND, _OBS_BOUND, out=out)
        return out

    def _build_observation(self) -> dict[str, NDArray[np.float32]]:
        assert self._mask is not None
        rho, ux = self._solver.density(), self._solver.velocity_x()
        uy, uz = self._solver.velocity_y(), self._solver.velocity_z()
        inv_u, r0 = np.float32(1.0 / self._u_inlet), np.float32(self._rho0)
        zm, ym, xw = self._z_mid, self._y_mid, self._x_wake
        mask_f = (self._mask != 0).astype(np.float32)
        return {
            "xy_mid": self._pack_slice(
                (rho[zm] - r0, ux[zm] * inv_u, uy[zm] * inv_u, uz[zm] * inv_u, mask_f[zm])
            ),
            "xz_mid": self._pack_slice(
                (
                    rho[:, ym] - r0,
                    ux[:, ym] * inv_u,
                    uy[:, ym] * inv_u,
                    uz[:, ym] * inv_u,
                    mask_f[:, ym],
                )
            ),
            "yz_wake": self._pack_slice(
                (
                    rho[:, :, xw] - r0,
                    ux[:, :, xw] * inv_u,
                    uy[:, :, xw] * inv_u,
                    uz[:, :, xw] * inv_u,
                )
            ),
            "ffd_params": np.clip(self._z.astype(np.float32), -1.0, 1.0),
            "aero_metrics": self._last_metrics.copy(),
        }

    def _info(
        self,
        wrench: NDArray[np.float64],
        coeffs: tuple[float, ...],
        vol_ratio: float,
        area_ratio: float,
        diverged: bool,
        *,
        geometry_valid: bool = True,
        geometry_error: str | None = None,
    ) -> dict[str, Any]:
        return build_stl_info(
            wrench=wrench,
            coeffs=coeffs,
            vol_ratio=vol_ratio,
            area_ratio=area_ratio,
            current_disp=self._current_disp,
            z_vec=self._z,
            use_curved=self._use_curved,
            curved_links=self._curved_link_count,
            step_count=int(self._solver.step_count()),
            diverged=diverged,
            geometry_valid=geometry_valid,
            geometry_error=geometry_error,
        )

    @property
    def ffd(self) -> FFDParameterization:
        return self._geom.ffd

    @property
    def current_mesh(self) -> TriangleMesh:
        return self._current_mesh

    @property
    def current_disp(self) -> NDArray[np.float64]:
        return self._current_disp

    @property
    def fixed_parts(self) -> tuple[tuple[TriangleMesh, int], ...]:
        return self._geom.fixed_parts

    @property
    def ref_point(self) -> tuple[float, float, float]:
        return self._geom.ref_point

    @property
    def ref_area(self) -> float:
        return self._geom.ref_area

    @property
    def ref_length(self) -> float:
        return self._geom.ref_length

    def flow_gpu_tensor(self, device_id: int | None = None) -> Any:
        """Export full 3D (4, nz, ny, nx) [rho, ux, uy, uz] tensor via zero-copy 3D DLPack."""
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

    def export_vtk(
        self,
        out_dir: str | Path,
        *,
        prefix: str = "stl_opt",
        include_vorticity: bool = True,
    ) -> tuple[Path, Path]:
        """Export current 3D flow (.vti) and smooth deformed surface with Cp & disp_mag (.vtp)."""
        if self._mask is None:
            raise RuntimeError("Environment must be reset() before calling export_vtk().")
        return export_stl_opt_vtk(
            out_dir,
            prefix=prefix,
            solver=self._solver,
            mask=self._mask,
            body_mesh=self._current_mesh,
            body_id=self._body_id,
            body_disp=self._current_disp,
            fixed_parts=self._geom.fixed_parts,
            rho0=self._rho0,
            u_inlet=self._u_inlet,
            include_vorticity=include_vorticity,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray[np.float32]], dict[str, Any]]:
        super().reset(seed=seed)
        self._ep_step = 0
        self._z = np.zeros(self._geom.ffd.n_params, dtype=np.float64)

        if self._use_snapshot and self._solver.has_snapshot() and self._base_coeffs is not None:
            self._solver.restore_snapshot()
            self._current_mesh = self._geom.base_mesh
            self._current_disp = np.zeros(self._geom.base_mesh.n_triangles, dtype=np.float64)
            self._mask = self._base_mask
            n_links = 0 if self._base_links is None else int(self._base_links[0].shape[0])
            self._curved_link_count = n_links
            self._w0_vec = self._base_w0_vec
            wrench, coeffs, diverged = self._base_raw_wrench, self._base_coeffs, False
            vol_r, area_r = 1.0, 1.0
            self._last_metrics = np.clip(
                np.array([coeffs[0], coeffs[1], coeffs[5], vol_r, area_r], dtype=np.float32),
                -_OBS_BOUND,
                _OBS_BOUND,
            )
        else:
            zeros = np.zeros(self._geom.base_mesh.n_triangles, dtype=np.float64)
            self._apply_geometry(
                self._geom.base_mesh, zeros, self._base_mask, self._base_links, reset_solver=True
            )
            wrench, div = self._advance_and_sample_wrench(self._warmup_steps)
            coeffs, vol_r, area_r, _, diverged = self._compute_coeffs_and_reward(wrench, div)
            if not diverged and self._use_snapshot:
                self._solver.save_snapshot()
                self._base_coeffs = coeffs
                self._base_raw_wrench = wrench.copy()

        if self._randomize_init and not diverged:
            z0 = self.np_random.uniform(
                -self._init_noise, self._init_noise, size=self._geom.ffd.n_params
            ).astype(np.float64)
            try:
                mesh0, disp0 = self._geom.ffd.deform(z0)
                mask0, links0 = self._build_mask_and_links(mesh0)
                self._z = z0
                self._apply_geometry(mesh0, disp0, mask0, links0, reset_solver=False)
                wrench, div = self._advance_and_sample_wrench(self._n_substeps)
                coeffs, vol_r, area_r, _, diverged = self._compute_coeffs_and_reward(wrench, div)
            except ValueError:
                pass

        return self._build_observation(), self._info(wrench, coeffs, vol_r, area_r, diverged)

    def _invalid_geometry_step(
        self, error_msg: str
    ) -> tuple[dict[str, NDArray[np.float32]], float, bool, bool, dict[str, Any]]:
        self._ep_step += 1
        vol_r, area_r = self._volume_and_area_ratios()
        coeffs = (
            float(self._last_metrics[0]),
            float(self._last_metrics[1]),
            0.0,
            0.0,
            0.0,
            float(self._last_metrics[2]),
        )
        info = self._info(
            np.zeros(6, dtype=np.float64),
            coeffs,
            vol_r,
            area_r,
            False,
            geometry_valid=False,
            geometry_error=error_msg,
        )
        return (
            self._build_observation(),
            _GEOMETRY_PENALTY,
            False,
            self._ep_step >= self._max_steps,
            info,
        )

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[dict[str, NDArray[np.float32]], float, bool, bool, dict[str, Any]]:
        if self._mask is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        act = np.asarray(action, dtype=np.float64)
        if act.shape != (self._geom.ffd.n_params,):
            raise ValueError(
                f"Action must have shape ({self._geom.ffd.n_params},), got {act.shape}."
            )
        if not np.all(np.isfinite(act)):
            raise ValueError("Action contains non-finite values.")
        act = np.clip(act, -1.0, 1.0)

        z_cand = (
            act.copy()
            if self._action_mode == "absolute"
            else np.clip(self._z + act * self._max_action_delta, -1.0, 1.0)
        )
        try:
            new_mesh, new_disp = self._geom.ffd.deform(z_cand)
            new_mask, new_links = self._build_mask_and_links(new_mesh)
        except ValueError as exc:
            return self._invalid_geometry_step(str(exc))

        self._z = z_cand
        self._apply_geometry(
            new_mesh, new_disp, new_mask, new_links, reset_solver=self._reset_flow_on_step
        )
        wrench, div = self._advance_and_sample_wrench(self._n_substeps)
        self._ep_step += 1
        coeffs, vol_r, area_r, reward, diverged = self._compute_coeffs_and_reward(wrench, div)
        terminated = diverged
        truncated = (not terminated) and (self._ep_step >= self._max_steps)
        return (
            self._build_observation(),
            reward,
            terminated,
            truncated,
            self._info(wrench, coeffs, vol_r, area_r, diverged),
        )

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


__all__ = ["ActionMode", "ObjectiveSTL", "STLShapeOptEnv"]
