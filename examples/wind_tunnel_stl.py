"""Reusable GPU 3D virtual wind tunnel for arbitrary external STL CAD models.

Drop in any Binary/ASCII ``.stl`` vehicle or aircraft model to run a high-resolution D3Q19
``CollisionModel.RR + Smagorinsky LES + BoundaryCondition.ChannelMovingGround`` simulation,
compute 6-DoF aerodynamic coefficients (Cd, Cl/downforce, Cm), export ParaView ``.vti/.vtp``,
and render studio-grade 3D surface-Cp + animated flow-tracer visuals.

Example:
    python examples/wind_tunnel_stl.py --stl outputs/models/aston_martin_amr23.stl \\
        --name "Aston Martin F1 AMR23" --nose-axis -y --up-axis z --export-vtk
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from _stl_viz import render_stl_showcase, save_mask_diagnostic
from numpy.typing import NDArray

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    ISolver,
    SolverConfig,
    TriangleMesh,
    WrenchResult,
    available_backends,
    create_solver,
    export_solver_vti,
    export_vtp,
    load_stl,
    mesh_curved_links,
    place_mesh_in_tunnel,
    sample_surface_cp,
    voxelize_mesh,
)

_AXIS_VECTORS: dict[str, NDArray[np.float64]] = {
    "x": np.array([1.0, 0.0, 0.0]),
    "+x": np.array([1.0, 0.0, 0.0]),
    "-x": np.array([-1.0, 0.0, 0.0]),
    "y": np.array([0.0, 1.0, 0.0]),
    "+y": np.array([0.0, 1.0, 0.0]),
    "-y": np.array([0.0, -1.0, 0.0]),
    "z": np.array([0.0, 0.0, 1.0]),
    "+z": np.array([0.0, 0.0, 1.0]),
    "-z": np.array([0.0, 0.0, -1.0]),
}
_AXIS_NAMES = ("x", "y", "z")


def align_mesh_axes(
    mesh: TriangleMesh, nose_axis: str = "auto", up_axis: str = "auto"
) -> tuple[TriangleMesh, str, str]:
    """Rotate external CAD mesh so nose points to -x (into +x wind) and roof points to +y."""
    ext = mesh.bounds_max - mesh.bounds_min
    order = np.argsort(ext)  # ascending: shortest -> middle -> longest
    resolved_up = f"+{_AXIS_NAMES[int(order[0])]}" if up_axis == "auto" else up_axis.lower()
    if nose_axis == "auto":
        up_idx = int(np.argmax(np.abs(_AXIS_VECTORS[resolved_up])))
        long_candidates = [int(i) for i in order[::-1] if int(i) != up_idx]
        resolved_nose = f"-{_AXIS_NAMES[long_candidates[0]]}"
    else:
        resolved_nose = nose_axis.lower()

    if resolved_nose not in _AXIS_VECTORS or resolved_up not in _AXIS_VECTORS:
        raise ValueError(f"Invalid axis spec: nose={nose_axis!r}, up={up_axis!r}.")
    e_nose = _AXIS_VECTORS[resolved_nose]
    e_up = _AXIS_VECTORS[resolved_up]
    if abs(float(np.dot(e_nose, e_up))) > 1e-6:
        raise ValueError(
            f"nose_axis ({resolved_nose}) and up_axis ({resolved_up}) must be orthogonal."
        )

    # Target basis in source coords: +x_tgt = -e_nose (aft), +y_tgt = +e_up, +z_tgt = x X y.
    x_tgt = -e_nose
    y_tgt = e_up
    z_tgt = np.cross(x_tgt, y_tgt)
    rot = np.vstack([x_tgt, y_tgt, z_tgt])  # det == +1 right-handed orthonormal matrix
    new_verts = np.einsum("ij,nkj->nki", rot, mesh.vertices)
    new_norms = np.einsum("ij,nj->ni", rot, mesh.normals)
    return TriangleMesh.from_triangles(new_verts, new_norms), resolved_nose, resolved_up


def _wrench_vec(w: WrenchResult) -> NDArray[np.float64]:
    return np.array([w.fx, w.fy, w.fz, w.mx, w.my, w.mz], dtype=np.float64)


def _quiescent_gauge_offset(
    backend: str,
    grid: tuple[int, int, int],
    mask: NDArray[np.uint8],
    ref_pt: tuple[float, float, float],
    boundary: BoundaryCondition,
    curved_links: tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]] | None = None,
) -> NDArray[np.float64]:
    """Measure exact ambient hydrostatic wrench on open ground-contacting faces (u_inlet = 0)."""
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
    if curved_links is not None:
        s0.set_curved_boundary_links(*curved_links)
    s0.reset()
    s0.step(1)
    return _wrench_vec(s0.compute_wrench(*ref_pt))


def _sample_window(
    solver: ISolver,
    ref_pt: tuple[float, float, float],
    w0_vec: NDArray[np.float64],
    avg_steps: int,
    sample_stride: int,
) -> tuple[NDArray[np.float64], tuple[NDArray[np.float32], ...], int]:
    """Ladd (1994) 2-step even/odd paired wrench & field averaging over the trailing window."""
    cfg = solver.config()
    stride = max(2, int(sample_stride))
    n_pairs = max(1, avg_steps // stride)
    w_sum = np.zeros(6, dtype=np.float64)
    field_acc = [np.zeros((cfg.nz, cfg.ny, cfg.nx), dtype=np.float64) for _ in range(4)]
    field_every = max(1, n_pairs // 12)
    n_fields = 0

    for k in range(n_pairs):
        solver.step(stride - 1)
        if solver.is_diverged():
            raise RuntimeError(f"Solver diverged during averaging pair {k}.")
        wa = _wrench_vec(solver.compute_wrench(*ref_pt))
        solver.step(1)
        if solver.is_diverged():
            raise RuntimeError(f"Solver diverged during averaging pair {k} (+1).")
        wb = _wrench_vec(solver.compute_wrench(*ref_pt))
        w_sum += 0.5 * (wa + wb) - w0_vec
        if k % field_every == 0 or k == n_pairs - 1:
            field_acc[0] += solver.density()
            field_acc[1] += solver.velocity_x()
            field_acc[2] += solver.velocity_y()
            field_acc[3] += solver.velocity_z()
            n_fields += 1

    avg_fields = tuple((acc / n_fields).astype(np.float32) for acc in field_acc)
    return w_sum / n_pairs, avg_fields, n_pairs * stride


def run_stl_wind_tunnel(
    stl_path: str | Path,
    *,
    model_name: str | None = None,
    backend: str = "auto",
    nose_axis: str = "auto",
    up_axis: str = "auto",
    rotate_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    grid: tuple[int, int, int] = (320, 92, 120),
    target_length: float = 132.0,
    x_front: float | None = None,
    ground_clearance: float | None = 0.0,
    include_surface: bool = True,
    curved: bool = False,
    reynolds_l: float = 2000.0,
    u_inlet: float = 0.06,
    smagorinsky_cs: float = 0.18,
    sponge: tuple[int, float] = (28, 0.5),
    warmup_steps: int = 2800,
    avg_steps: int = 2220,
    sample_stride: int = 20,
    out_dir: Path | None = None,
    png_path: Path | None = None,
    gif_path: Path | None = None,
    n_frames: int = 36,
    export_vtk: bool = False,
    mask_check: bool = False,
    use_pyvista: bool = True,
    keyframes_dir: Path | None = None,
) -> dict[str, Any]:
    """Load an external STL, run 3D LBM virtual wind tunnel, and export metrics/VTK/visuals."""
    stl_p = Path(stl_path)
    label = model_name or stl_p.stem.replace("_", " ")
    resolved_backend = (
        ("cuda" if "cuda" in available_backends() else "cpu") if backend == "auto" else backend
    )
    nx, ny, nz = grid

    t_load = time.perf_counter()
    raw_mesh = load_stl(stl_p)
    aligned, r_nose, r_up = align_mesh_axes(raw_mesh, nose_axis=nose_axis, up_axis=up_axis)
    x_lead = float(round(0.17 * nx)) if x_front is None else float(x_front)
    placement = place_mesh_in_tunnel(
        aligned,
        nx,
        ny,
        nz,
        target_length=target_length,
        rotate_deg=rotate_deg,
        x_front=x_lead,
        ground_clearance=ground_clearance,
    )
    placed = placement.mesh
    ground_touch = ground_clearance is not None and ground_clearance <= 0.5
    mask = voxelize_mesh(
        placed,
        nx,
        ny,
        nz,
        body_id=1,
        margin=1,
        allow_ground_touch=ground_touch,
        include_surface=include_surface,
    )
    curved_links: tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]] | None = None
    if curved:
        curved_links = mesh_curved_links(placed, mask)
    dt_prep = time.perf_counter() - t_load

    ext = placed.bounds_max - placed.bounds_min
    curved_tag = (
        f" | bouzidi_links={curved_links[0].shape[0]:,}" if curved_links is not None else ""
    )
    print(
        f"[{label}] loaded {raw_mesh.n_triangles:,} tris, aligned (nose={r_nose}, up={r_up}) -> "
        f"L={ext[0]:.1f}, H={ext[1]:.1f}, W={ext[2]:.1f} | A_front={placement.frontal_area:.1f} "
        f"(blockage={placement.blockage_ratio:.2%}) | solid={int(np.count_nonzero(mask)):,}"
        f"{curved_tag} ({dt_prep:.2f}s)"
    )

    if mask_check and out_dir is not None:
        mc_path = save_mask_diagnostic(mask, out_dir / "mask_check.png")
        print(f"Saved mask diagnostic: {mc_path}")

    boundary = (
        BoundaryCondition.ChannelMovingGround
        if ground_clearance is not None
        else BoundaryCondition.ChannelFreeSlip
    )
    w0_vec = (
        _quiescent_gauge_offset(
            resolved_backend, grid, mask, placement.ref_point, boundary, curved_links=curved_links
        )
        if ground_touch
        else np.zeros(6, dtype=np.float64)
    )

    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        nu=(u_inlet * target_length) / reynolds_l,
        u_inlet=u_inlet,
        rho0=1.0,
        collision=CollisionModel.RR,
        boundary=boundary,
        smagorinsky_cs=smagorinsky_cs,
        sponge_width=sponge[0],
        sponge_strength=sponge[1],
    )
    solver = create_solver(resolved_backend, cfg)
    solver.set_obstacle_mask(mask)
    if curved_links is not None:
        solver.set_curved_boundary_links(*curved_links)
    solver.reset()

    t_sim = time.perf_counter()
    solver.step(warmup_steps)
    if solver.is_diverged():
        raise RuntimeError(f"Solver diverged during {warmup_steps}-step warmup.")
    w_mean, avg_fields, sampled_steps = _sample_window(
        solver, placement.ref_point, w0_vec, avg_steps, sample_stride
    )
    sim_sec = time.perf_counter() - t_sim
    total_steps = warmup_steps + sampled_steps
    mlups = (nx * ny * nz * total_steps) / (max(sim_sec, 1e-6) * 1e6)

    q_a = 0.5 * (u_inlet**2) * placement.frontal_area
    cd = float(w_mean[0] / q_a)
    cl = float(w_mean[1] / q_a)
    cs = float(w_mean[2] / q_a)
    cm = float(w_mean[5] / (q_a * target_length))
    print(
        f"[{resolved_backend.upper()}] {nx}x{ny}x{nz} | {total_steps} steps in {sim_sec:.2f}s "
        f"({mlups:.0f} MLUPS) | Cd={cd:.4f}, Cl={cl:+.4f}, Cs={cs:+.4f}, Cm={cm:+.4f}"
    )

    rho_avg = avg_fields[0]
    surface_cp = sample_surface_cp(
        placed, rho_avg, mask, rho0=1.0, u_inlet=u_inlet, offset_cells=1.5
    )

    vtk_paths: dict[str, str] = {}
    if export_vtk and out_dir is not None:
        vtk_dir = out_dir / "vtk"
        vti_p = export_solver_vti(
            vtk_dir / f"{stl_p.stem}_flow.vti", solver, mask=mask, include_vorticity=True
        )
        vtp_p = export_vtp(
            vtk_dir / f"{stl_p.stem}_surface.vtp", placed, cell_scalars={"Cp": surface_cp}
        )
        vtk_paths = {"vti": str(vti_p), "vtp": str(vtp_p)}
        print(f"Exported ParaView VTK: {vti_p} & {vtp_p}")

    header_text = (
        f"aero-rl  -  {label} ({nx}x{ny}x{nz}, Re={reynolds_l:.0f}, "
        f"{resolved_backend.upper()} {mlups:.0f} MLUPS)\n"
        f"D3Q19 RR+LES Moving Ground  -  Cd={cd:.3f}, Cl={cl:+.3f}, Cm={cm:+.3f}  "
        "(Surface Cp + 3D Flow Tracers)"
    )
    saved_png, saved_gif = render_stl_showcase(
        placed,
        surface_cp,
        avg_fields,
        mask,
        u_inlet=u_inlet,
        header_text=header_text,
        png_path=png_path,
        gif_path=gif_path,
        n_frames=n_frames,
        use_pyvista=use_pyvista,
        keyframes_dir=keyframes_dir,
    )
    if saved_png is not None:
        print(f"Saved cover PNG: {saved_png} ({saved_png.stat().st_size / 1024:.1f} KB)")
    if saved_gif is not None:
        gif_mb = saved_gif.stat().st_size / (1024 * 1024)
        print(f"Saved animated GIF: {saved_gif} ({gif_mb:.2f} MB)")

    summary: dict[str, Any] = {
        "model_name": label,
        "stl_path": str(stl_p),
        "n_triangles": raw_mesh.n_triangles,
        "nose_axis": r_nose,
        "up_axis": r_up,
        "backend": resolved_backend,
        "grid": list(grid),
        "target_length": target_length,
        "frontal_area": placement.frontal_area,
        "planform_area": placement.planform_area,
        "blockage_ratio": placement.blockage_ratio,
        "solid_cells": int(np.count_nonzero(mask)),
        "curved": curved,
        "curved_links": int(curved_links[0].shape[0]) if curved_links is not None else 0,
        "reynolds_l": reynolds_l,
        "smagorinsky_cs": smagorinsky_cs,
        "total_steps": total_steps,
        "sim_sec": sim_sec,
        "mlups": mlups,
        "cd": cd,
        "cl": cl,
        "cs": cs,
        "cm": cm,
        "cp_min": float(surface_cp.min()),
        "cp_max": float(surface_cp.max()),
        "vtk": vtk_paths,
        "png_path": str(saved_png) if saved_png is not None else None,
        "gif_path": str(saved_gif) if saved_gif is not None else None,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run GPU 3D virtual wind tunnel on any external STL.")
    p.add_argument("--stl", type=Path, required=True, help="Input Binary or ASCII .stl file.")
    p.add_argument("--name", type=str, default=None, help="Display model name for titles.")
    p.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--nose-axis", default="auto", help="CAD nose axis (auto,x,-x,y,-y,z,-z).")
    p.add_argument("--up-axis", default="auto", help="CAD up axis (auto,x,-x,y,-y,z,-z).")
    p.add_argument("--grid", type=int, nargs=3, default=[320, 92, 120], metavar=("NX", "NY", "NZ"))
    p.add_argument("--target-length", type=float, default=132.0)
    p.add_argument("--ground-clearance", type=float, default=0.0)
    p.add_argument("--free-stream", action="store_true", help="Center in tunnel without road.")
    p.add_argument("--reynolds", type=float, default=2000.0)
    p.add_argument("--u-inlet", type=float, default=0.06)
    p.add_argument("--cs", type=float, default=0.18)
    p.add_argument("--warmup-steps", type=int, default=2800)
    p.add_argument("--avg-steps", type=int, default=2220)
    p.add_argument("--sample-stride", type=int, default=20)
    p.add_argument("--frames", type=int, default=36)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/stl_wind_tunnel"))
    p.add_argument("--png-path", type=Path, default=Path("docs/assets/stl_car_wind_tunnel.png"))
    p.add_argument("--gif-path", type=Path, default=Path("docs/assets/stl_car_wind_tunnel.gif"))
    p.add_argument("--keyframes-dir", type=Path, default=None)
    p.add_argument("--export-vtk", action="store_true")
    p.add_argument("--curved", action="store_true", help="Enable 2nd-order Bouzidi STL boundaries.")
    p.add_argument("--mask-check", action="store_true")
    p.add_argument("--no-pyvista", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_stl_wind_tunnel(
        a.stl,
        model_name=a.name,
        backend=a.backend,
        nose_axis=a.nose_axis,
        up_axis=a.up_axis,
        grid=tuple(a.grid),
        target_length=a.target_length,
        ground_clearance=None if a.free_stream else a.ground_clearance,
        curved=a.curved,
        reynolds_l=a.reynolds,
        u_inlet=a.u_inlet,
        smagorinsky_cs=a.cs,
        warmup_steps=a.warmup_steps,
        avg_steps=a.avg_steps,
        sample_stride=a.sample_stride,
        out_dir=a.out_dir,
        png_path=a.png_path,
        gif_path=a.gif_path,
        n_frames=a.frames,
        export_vtk=a.export_vtk,
        mask_check=a.mask_check,
        use_pyvista=not a.no_pyvista,
        keyframes_dir=a.keyframes_dir,
    )
