"""Internal validation, geometry placement, quiescent offset, and VTK helpers for STLShapeOptEnv."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from aero_rl._core import (
    BoundaryCondition,
    CollisionModel,
    ISolver,
    SolverConfig,
    WrenchResult,
    create_solver,
)
from aero_rl._fastback_mesh import make_fastback_body_meshes
from aero_rl.ffd_3d import FFDParameterization, make_default_rear_ffd
from aero_rl.io_vtk import export_solver_vti, export_vtp
from aero_rl.mesh_3d import TriangleMesh, place_mesh_in_tunnel, sample_surface_cp

_CD_FLOOR: float = 0.05


@dataclass(frozen=True, slots=True)
class ResolvedSTLGeometry:
    """Validated lattice-space meshes, FFD map, and permanently locked reference scales."""

    base_mesh: TriangleMesh
    fixed_parts: tuple[tuple[TriangleMesh, int], ...]
    ffd: FFDParameterization
    ref_area: float
    diag_base_area: float
    ref_length: float
    ref_point: tuple[float, float, float]
    base_volume: float
    min_body_y: float | None


def wrench_vec(w: WrenchResult) -> NDArray[np.float64]:
    return np.array([w.fx, w.fy, w.fz, w.mx, w.my, w.mz], dtype=np.float64)


def validate_stl_env_args(
    *,
    u_inlet: float,
    reynolds: float,
    objective: str,
    action_mode: str,
    max_action_delta: float,
    min_volume_ratio: float,
    warmup_steps: int,
    n_substeps: int,
    force_avg_window: int,
    force_sample_stride: int,
    max_steps: int,
    render_mode: str | None,
) -> None:
    if objective not in ("aero_balance", "drag", "lift_to_drag"):
        raise ValueError(
            f"Unknown objective {objective!r}; expected 'aero_balance', 'drag', or 'lift_to_drag'."
        )
    if action_mode not in ("delta", "absolute"):
        raise ValueError(f"Unknown action_mode {action_mode!r}; expected 'delta' or 'absolute'.")
    if render_mode not in (None, "rgb_array"):
        raise ValueError(f"Unsupported render_mode {render_mode!r}; expected None or 'rgb_array'.")
    if u_inlet <= 0.0 or reynolds <= 0.0 or max_action_delta <= 0.0:
        raise ValueError("u_inlet, reynolds, and max_action_delta must all be > 0.")
    if not (0.0 < min_volume_ratio <= 1.0):
        raise ValueError(f"min_volume_ratio must be in (0, 1], got {min_volume_ratio}.")
    if warmup_steps < 2 or n_substeps < 2 or max_steps < 1:
        raise ValueError("warmup_steps and n_substeps must be >= 2; max_steps must be >= 1.")
    if not (2 <= force_avg_window <= min(warmup_steps, n_substeps)):
        raise ValueError("force_avg_window must be in [2, min(warmup_steps, n_substeps)].")
    if not (2 <= force_sample_stride <= force_avg_window):
        raise ValueError("force_sample_stride must be in [2, force_avg_window].")


def quiescent_gauge_offset(
    backend: str,
    grid: tuple[int, int, int],
    mask: NDArray[np.uint8],
    ref_pt: tuple[float, float, float],
    boundary: BoundaryCondition,
    curved_links: tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]] | None,
) -> NDArray[np.float64]:
    """Measure exact ambient hydrostatic wrench on open ground-contacting faces (u_inlet = 0)."""
    if not mask[:, 0, :].any():
        return np.zeros(6, dtype=np.float64)
    nx, ny, nz = grid
    cfg0 = SolverConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        nu=0.05,
        u_inlet=0.0,
        collision=CollisionModel.RR,
        boundary=boundary,
    )
    s0 = create_solver(backend, cfg0)
    s0.set_obstacle_mask(mask)
    if curved_links is not None and curved_links[0].shape[0] > 0:
        s0.set_curved_boundary_links(*curved_links)
    s0.reset()
    s0.step(1)
    return wrench_vec(s0.compute_wrench(*ref_pt))


def resolve_stl_geometry(
    *,
    grid: tuple[int, int, int],
    allow_ground_touch: bool,
    ref_area_axis: Literal["x", "y"],
    base_mesh: TriangleMesh | None,
    fixed_parts: Sequence[tuple[TriangleMesh, int]] | None,
    ffd: FFDParameterization | None,
    target_length: float,
    slant_deg: float,
    stilt_diameter: float,
    ref_area: float | None,
    ref_length: float | None,
    ref_point: tuple[float, float, float] | None,
    min_body_y: float | None,
) -> ResolvedSTLGeometry:
    """Resolve default fastback or custom STL + FFD geometry and lock reference aero scales."""
    nx, ny, nz = grid
    if ffd is not None:
        if base_mesh is not None and base_mesh is not ffd.base_mesh:
            raise ValueError(
                "Pass either base_mesh or ffd (or ensure base_mesh is ffd.base_mesh)."
            )
        placed_body = ffd.base_mesh
        placed_fixed = tuple((m, int(bid)) for m, bid in (fixed_parts or ()))
        resolved_ffd = ffd
    elif base_mesh is None:
        raw_body, raw_stilts = make_fastback_body_meshes(
            slant_deg=slant_deg, stilt_diameter=stilt_diameter
        )
        placement = place_mesh_in_tunnel(
            TriangleMesh.merge([raw_body, raw_stilts]),
            nx,
            ny,
            nz,
            target_length=target_length,
            x_front=0.18 * nx,
            ground_clearance=0.0 if allow_ground_touch else None,
        )
        placed_body = placement.apply(raw_body)
        placed_fixed = ((placement.apply(raw_stilts), 2),)
        resolved_ffd = make_default_rear_ffd(placed_body)
    else:
        raw_fixed = list(fixed_parts) if fixed_parts else []
        placement = place_mesh_in_tunnel(
            TriangleMesh.merge([base_mesh, *[m for m, _ in raw_fixed]]),
            nx,
            ny,
            nz,
            target_length=target_length,
            x_front=0.18 * nx,
            ground_clearance=0.0 if allow_ground_touch else None,
        )
        placed_body = placement.apply(base_mesh)
        placed_fixed = tuple((placement.apply(m), int(bid)) for m, bid in raw_fixed)
        resolved_ffd = make_default_rear_ffd(placed_body)

    full_base = TriangleMesh.merge([placed_body, *[m for m, _ in placed_fixed]])
    locked_area = (
        float(full_base.projected_area(ref_area_axis)) if ref_area is None else float(ref_area)
    )
    diag_area = float(full_base.projected_area(ref_area_axis, resolution=128))
    locked_len = (
        float(full_base.bounds_max[0] - full_base.bounds_min[0])
        if ref_length is None
        else float(ref_length)
    )
    if locked_area <= 0.0 or locked_len <= 0.0 or diag_area <= 0.0:
        raise ValueError("Reference area and length must be strictly positive.")
    if ref_point is None:
        mid = 0.5 * (full_base.bounds_min + full_base.bounds_max)
        locked_pt = (float(mid[0]), float(mid[1]), float(mid[2]))
    else:
        locked_pt = (float(ref_point[0]), float(ref_point[1]), float(ref_point[2]))

    # Keep >=2 fluid cells under chassis on moving-ground grids to prevent 1-cell cavity artifacts.
    default_min_y = (
        min(1.5, 0.75 * float(placed_body.bounds_min[1]))
        if (allow_ground_touch and placed_fixed)
        else None
    )
    resolved_min_y = default_min_y if min_body_y is None else float(min_body_y)
    return ResolvedSTLGeometry(
        base_mesh=placed_body,
        fixed_parts=placed_fixed,
        ffd=resolved_ffd,
        ref_area=locked_area,
        diag_base_area=diag_area,
        ref_length=locked_len,
        ref_point=locked_pt,
        base_volume=float(placed_body.volume),
        min_body_y=resolved_min_y,
    )


def build_stl_info(
    *,
    wrench: NDArray[np.float64],
    coeffs: tuple[float, ...],
    vol_ratio: float,
    area_ratio: float,
    current_disp: NDArray[np.float64],
    z_vec: NDArray[np.float64],
    use_curved: bool,
    curved_links: int,
    step_count: int,
    diverged: bool,
    geometry_valid: bool = True,
    geometry_error: str | None = None,
) -> dict[str, Any]:
    cd, cl, cs, cmx, cmy, cmz = coeffs
    w_out = np.zeros(6, dtype=np.float64) if diverged else wrench
    # Round raw wrenches to 11 decimals (4 orders finer than float32 LBM) to suppress ~1e-16
    # CUDA atomicAdd / OpenMP reduction-order jitter that trips Gymnasium check_env exact `==`.
    w_r = tuple(round(float(v), 11) for v in w_out)
    info: dict[str, Any] = {
        "cd": cd,
        "cl": cl,
        "cs": cs,
        "cmx": cmx,
        "cmy": cmy,
        "cmz": cmz,
        "lift_to_drag": round(float(cl / max(cd, _CD_FLOOR)), 11) if not diverged else 0.0,
        "fx": w_r[0],
        "fy": w_r[1],
        "fz": w_r[2],
        "mx": w_r[3],
        "my": w_r[4],
        "mz": w_r[5],
        "volume_ratio": vol_ratio,
        "area_ratio": area_ratio,
        "max_disp": float(current_disp.max()) if current_disp.size else 0.0,
        "mean_disp": float(current_disp.mean()) if current_disp.size else 0.0,
        "geometry_valid": geometry_valid,
        "diverged": diverged,
        "use_curved_boundary": use_curved,
        "curved_links": curved_links,
        "step_count": int(step_count),
        "ffd_params": [float(v) for v in z_vec],
    }
    if geometry_error is not None:
        info["geometry_error"] = geometry_error
    return info


def export_stl_opt_vtk(
    out_dir: str | Path,
    *,
    prefix: str,
    solver: ISolver,
    mask: NDArray[np.uint8],
    body_mesh: TriangleMesh,
    body_id: int,
    body_disp: NDArray[np.float64],
    fixed_parts: Sequence[tuple[TriangleMesh, int]],
    rho0: float,
    u_inlet: float,
    include_vorticity: bool,
) -> tuple[Path, Path]:
    """Export 3D flow (.vti) and deformed multi-part surface (.vtp with Cp, disp_mag, body_id)."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    vti_path = export_solver_vti(
        target_dir / f"{prefix}_flow.vti",
        solver,
        mask=mask,
        include_vorticity=include_vorticity,
    )
    rho = solver.density()
    meshes = [body_mesh, *[m for m, _ in fixed_parts]]
    cps = [sample_surface_cp(m, rho, mask, rho0=rho0, u_inlet=u_inlet) for m in meshes]
    disps = [
        body_disp.astype(np.float32),
        *[np.zeros(m.n_triangles, dtype=np.float32) for m, _ in fixed_parts],
    ]
    ids = [
        np.full(body_mesh.n_triangles, body_id, dtype=np.uint8),
        *[np.full(m.n_triangles, bid, dtype=np.uint8) for m, bid in fixed_parts],
    ]
    vtp_path = export_vtp(
        target_dir / f"{prefix}_surface.vtp",
        TriangleMesh.merge(meshes),
        cell_scalars={
            "Cp": np.concatenate(cps),
            "disp_mag": np.concatenate(disps),
            "body_id": np.concatenate(ids),
        },
    )
    return vti_path, vtp_path
