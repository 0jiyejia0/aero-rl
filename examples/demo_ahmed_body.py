"""3D Ahmed Body multi-part automotive virtual wind tunnel using zero-dependency STL + VTK.

Exercises the full v0.5a + v0.5b pipeline (zero PyTorch required):
  1. Generate watertight multi-part Ahmed Body STL meshes (body_id=1 + 4 stilts id=2).
  2. Run the true CAD workflow: save_stl_binary -> load_stl -> place_mesh_in_tunnel ->
     voxelize_assembly(allow_ground_touch=True).
  3. Solve with BoundaryCondition.ChannelMovingGround + CollisionModel.RR + Smagorinsky LES.
  4. Apply exact 1-step quiescent hydrostatic gauge-pressure correction (for ground-touching
     open faces) and Ladd (1994) 2-step even/odd paired sampling over full acoustic periods.
  5. Export optional standard ParaView .vti/.vtp files and render a PyVista Cp + Q-criterion
     comparison figure (automatic render_3d fallback when PyVista is absent).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from _ahmed_mesh import AHMED_LS, AHMED_STILT_D, build_ahmed_body_meshes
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
    place_mesh_in_tunnel,
    sample_surface_cp,
    save_stl_binary,
    voxelize_assembly,
)


def _wrench_vec(w: WrenchResult) -> NDArray[np.float64]:
    return np.array([w.fx, w.fy, w.fz, w.mx, w.my, w.mz], dtype=np.float64)


def _quiescent_gauge_offset(
    backend: str,
    grid: tuple[int, int, int],
    mask: NDArray[np.uint8],
    ref_pt: tuple[float, float, float],
) -> tuple[NDArray[np.float64], dict[int, NDArray[np.float64]]]:
    """Measure exact ambient hydrostatic wrench on ground-contacting open faces (u_inlet = 0)."""
    nx, ny, nz = grid
    cfg0 = SolverConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        nu=0.05,
        u_inlet=0.0,
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelMovingGround,
    )
    s0 = create_solver(backend, cfg0)
    s0.set_obstacle_mask(mask)
    s0.reset()
    s0.step(1)
    w0 = _wrench_vec(s0.compute_wrench(*ref_pt))
    p0 = {int(p.body_id): _wrench_vec(p.wrench) for p in s0.compute_body_wrenches(*ref_pt)}
    return w0, p0


def _sample_trailing_window(
    solver: ISolver,
    ref_pt: tuple[float, float, float],
    w0_vec: NDArray[np.float64],
    p0_map: dict[int, NDArray[np.float64]],
    avg_steps: int,
    sample_stride: int,
    keep_fields: bool,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[NDArray[np.float32], ...] | None,
    int,
]:
    """Ladd (1994) 2-step even/odd paired sampling eliminates bounce-back (-1)^t parity modes."""
    cfg = solver.config()
    stride = max(2, int(sample_stride))
    n_pairs = max(1, avg_steps // stride)
    w_sum = np.zeros(6, dtype=np.float64)
    p1_sum = np.zeros(6, dtype=np.float64)
    p2_sum = np.zeros(6, dtype=np.float64)

    field_acc = (
        [np.zeros((cfg.nz, cfg.ny, cfg.nx), dtype=np.float64) for _ in range(4)]
        if keep_fields
        else None
    )
    field_every = max(1, n_pairs // 12)
    n_fields = 0

    for k in range(n_pairs):
        solver.step(stride - 1)
        if solver.is_diverged():
            raise RuntimeError(f"Solver diverged during averaging pair {k}.")
        wa = _wrench_vec(solver.compute_wrench(*ref_pt))
        pa = {int(p.body_id): _wrench_vec(p.wrench) for p in solver.compute_body_wrenches(*ref_pt)}

        solver.step(1)
        if solver.is_diverged():
            raise RuntimeError(f"Solver diverged during averaging pair {k} (+1).")
        wb = _wrench_vec(solver.compute_wrench(*ref_pt))
        pb = {int(p.body_id): _wrench_vec(p.wrench) for p in solver.compute_body_wrenches(*ref_pt)}

        w_sum += 0.5 * (wa + wb) - w0_vec
        p1_sum += 0.5 * (pa[1] + pb[1]) - p0_map[1]
        p2_sum += 0.5 * (pa[2] + pb[2]) - p0_map[2]
        if field_acc is not None and (k % field_every == 0 or k == n_pairs - 1):
            field_acc[0] += solver.density()
            field_acc[1] += solver.velocity_x()
            field_acc[2] += solver.velocity_y()
            field_acc[3] += solver.velocity_z()
            n_fields += 1

    avg_fields = (
        tuple((acc / n_fields).astype(np.float32) for acc in field_acc)
        if (field_acc is not None and n_fields > 0)
        else None
    )
    return w_sum / n_pairs, p1_sum / n_pairs, p2_sum / n_pairs, avg_fields, n_pairs * stride


def _export_case_vtk(
    vtk_dir: Path,
    slant_deg: float,
    solver: ISolver,
    mask: NDArray[np.uint8],
    placed_body: TriangleMesh,
    placed_stilts: TriangleMesh,
    body_cp: NDArray[np.float32],
    stilts_cp: NDArray[np.float32],
) -> None:
    tag = f"ahmed_{int(slant_deg)}deg"
    export_solver_vti(vtk_dir / f"{tag}_flow.vti", solver, mask=mask, include_vorticity=True)
    full_placed = TriangleMesh.merge([placed_body, placed_stilts])
    full_cp = np.concatenate([body_cp, stilts_cp])
    full_ids = np.concatenate(
        [
            np.full(placed_body.n_triangles, 1, dtype=np.uint8),
            np.full(placed_stilts.n_triangles, 2, dtype=np.uint8),
        ]
    )
    export_vtp(
        vtk_dir / f"{tag}_surface.vtp",
        full_placed,
        cell_scalars={"Cp": full_cp, "body_id": full_ids},
    )


def run_ahmed_case(
    slant_deg: float,
    *,
    backend: str,
    grid: tuple[int, int, int],
    target_length: float,
    reynolds_l: float,
    u_inlet: float,
    smagorinsky_cs: float,
    sponge: tuple[int, float],
    warmup_steps: int,
    avg_steps: int,
    sample_stride: int,
    stl_dir: Path,
    stilt_diameter: float = AHMED_STILT_D,
    vtk_dir: Path | None = None,
    keep_fields: bool = False,
) -> dict[str, Any]:
    """Run one slant angle through STL -> Voxel -> RR+MovingGround -> 6-DoF wrench pipeline."""
    nx, ny, nz = grid
    raw_body, raw_stilts = build_ahmed_body_meshes(slant_deg, stilt_diameter=stilt_diameter)
    body_stl = save_stl_binary(raw_body, stl_dir / f"ahmed_{int(slant_deg)}deg_body.stl")
    stilts_stl = save_stl_binary(raw_stilts, stl_dir / f"ahmed_{int(slant_deg)}deg_stilts.stl")

    # Exercise the true user CAD pipeline: load_stl -> place_mesh_in_tunnel -> voxelize_assembly.
    loaded_body = load_stl(body_stl)
    loaded_stilts = load_stl(stilts_stl)
    placement = place_mesh_in_tunnel(
        TriangleMesh.merge([loaded_body, loaded_stilts]),
        nx,
        ny,
        nz,
        target_length=target_length,
        x_front=0.18 * nx,
        ground_clearance=0.0,
    )
    placed_body, placed_stilts = placement.apply(loaded_body), placement.apply(loaded_stilts)
    mask = voxelize_assembly(
        [(placed_stilts, 2), (placed_body, 1)], nx, ny, nz, margin=2, allow_ground_touch=True
    )
    if not (np.any(mask == 1) and np.any(mask == 2)):
        raise ValueError(
            "Grid too coarse to resolve both body (id=1) and stilts (id=2); "
            "increase target_length or stilt_diameter."
        )

    ref_pt = placement.ref_point
    w0_vec, p0_map = _quiescent_gauge_offset(backend, grid, mask, ref_pt)
    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        nu=float(u_inlet * target_length / reynolds_l),
        u_inlet=u_inlet,
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelMovingGround,
        smagorinsky_cs=smagorinsky_cs,
        sponge_width=sponge[0],
        sponge_strength=sponge[1],
    )
    solver = create_solver(backend, cfg)
    solver.set_obstacle_mask(mask)
    solver.reset()

    t0 = time.perf_counter()
    solver.step(warmup_steps)
    if solver.is_diverged():
        raise RuntimeError(f"Ahmed {slant_deg} deg diverged during warmup.")
    w_avg, p1_avg, p2_avg, avg_fields, n_avg_steps = _sample_trailing_window(
        solver, ref_pt, w0_vec, p0_map, avg_steps, sample_stride, keep_fields=True
    )
    wall_s = time.perf_counter() - t0
    mlups = (nx * ny * nz * (warmup_steps + n_avg_steps)) / wall_s / 1e6

    q_a = 0.5 * cfg.rho0 * u_inlet * u_inlet * placement.frontal_area
    q_al = q_a * target_length
    cd, cl, cs_c = float(w_avg[0] / q_a), float(w_avg[1] / q_a), float(w_avg[2] / q_a)
    c_roll, c_yaw, cm = float(w_avg[3] / q_al), float(w_avg[4] / q_al), float(w_avg[5] / q_al)
    cd_body, cd_stilts = float(p1_avg[0] / q_a), float(p2_avg[0] / q_a)

    assert avg_fields is not None
    rho_f, ux_f, uy_f, uz_f = avg_fields
    body_cp = sample_surface_cp(placed_body, rho_f, mask, rho0=cfg.rho0, u_inlet=u_inlet)
    stilts_cp = sample_surface_cp(placed_stilts, rho_f, mask, rho0=cfg.rho0, u_inlet=u_inlet)
    x_slant_lat = placed_body.bounds_max[0] - (
        AHMED_LS * math.cos(math.radians(slant_deg)) * placement.scale
    )
    from _ahmed_viz import compute_wake_q_and_omega_x

    q_crit, omega_x = compute_wake_q_and_omega_x(
        ux_f, uy_f, uz_f, mask, placed_body.bounds_min[0], x_slant_lat, sponge[0]
    )
    xb = int(round(placed_body.bounds_max[0]))
    x_hi = min(nx - 2, xb + max(4, int(round(0.16 * target_length))))
    y_hi = min(ny - 2, int(round(placed_body.bounds_max[1] + 0.35 * target_length)))
    wx_roi = -omega_x[nz // 2 : nz - 2, 2:y_hi, xb:x_hi]
    gamma_c = float(np.mean(np.sum(np.maximum(0.0, wx_roi), axis=(0, 1))))
    cx = placed_body.centroids[:, 0]
    sl_mask = (cx > x_slant_lat + 0.5) & (placed_body.normals[:, 1] > 0.15)
    slant_cp = float(body_cp[sl_mask].mean()) if np.any(sl_mask) else 0.0

    if vtk_dir is not None:
        _export_case_vtk(
            vtk_dir, slant_deg, solver, mask, placed_body, placed_stilts, body_cp, stilts_cp
        )

    res: dict[str, Any] = {
        "slant_deg": float(slant_deg),
        "cd": cd,
        "cl": cl,
        "cs": cs_c,
        "c_roll": c_roll,
        "c_yaw": c_yaw,
        "cm": cm,
        "cd_body": cd_body,
        "cd_stilts": cd_stilts,
        "body_drag_pct": 100.0 * cd_body / max(abs(cd), 1e-12),
        "stilts_drag_pct": 100.0 * cd_stilts / max(abs(cd), 1e-12),
        "slant_cp": slant_cp,
        "gamma_c": gamma_c,
        "blockage_pct": 100.0 * placement.blockage_ratio,
        "frontal_area": placement.frontal_area,
        "wall_s": wall_s,
        "mlups": mlups,
        "dims": grid,
        "ref_point": ref_pt,
        "wx_scale": float(target_length / u_inlet),
    }
    if keep_fields:
        res.update(
            {
                "body_mesh": placed_body,
                "stilts_mesh": placed_stilts,
                "body_cp": body_cp,
                "stilts_cp": stilts_cp,
                "mask": mask,
                "ux": ux_f,
                "uy": uy_f,
                "uz": uz_f,
                "q_crit": q_crit,
                "omega_x": omega_x,
            }
        )
    return res


def run_demo(
    *,
    backend: str = "auto",
    angles: tuple[float, ...] = (15.0, 25.0, 30.0, 35.0),
    hero_angles: tuple[float, float] = (25.0, 35.0),
    grid: tuple[int, int, int] = (256, 88, 104),
    target_length: float = 84.0,
    stilt_diameter: float = AHMED_STILT_D,
    reynolds_l: float = 1500.0,
    u_inlet: float = 0.08,
    smagorinsky_cs: float = 0.16,
    sponge: tuple[int, float] = (28, 0.8),
    warmup_steps: int = 3000,
    avg_steps: int = 3550,
    sample_stride: int = 25,
    out_dir: Path = Path("outputs/ahmed_body"),
    fig_path: Path | None = None,
    export_vtk: bool = True,
    use_pyvista: bool = True,
) -> tuple[list[dict[str, Any]], Path]:
    """Run full Ahmed Body slant-angle sweep and export comparison figure + JSON summary."""
    from _ahmed_viz import export_ahmed_comparison_figure

    backends = available_backends()
    resolved = ("cuda" if "cuda" in backends else "cpu") if backend == "auto" else backend
    out_dir.mkdir(parents=True, exist_ok=True)
    stl_dir = out_dir / "stl"
    vtk_dir = (out_dir / "vtk") if export_vtk else None

    results: list[dict[str, Any]] = []
    hero_map: dict[float, dict[str, Any]] = {}
    for phi in angles:
        is_hero = phi in hero_angles
        r = run_ahmed_case(
            phi,
            backend=resolved,
            grid=grid,
            target_length=target_length,
            stilt_diameter=stilt_diameter,
            reynolds_l=reynolds_l,
            u_inlet=u_inlet,
            smagorinsky_cs=smagorinsky_cs,
            sponge=sponge,
            warmup_steps=warmup_steps,
            avg_steps=avg_steps,
            sample_stride=sample_stride,
            stl_dir=stl_dir,
            vtk_dir=vtk_dir if is_hero else None,
            keep_fields=is_hero,
        )
        print(
            f"[phi={phi:4.1f} deg] Cd={r['cd']:.4f} "
            f"(Body {r['cd_body']:.4f} [{r['body_drag_pct']:.1f}%] "
            f"+ Stilts {r['cd_stilts']:.4f} [{r['stilts_drag_pct']:.1f}%]) | "
            f"Cl={r['cl']:+.4f} | Cm={r['cm']:+.4f} | |Cs|={abs(r['cs']):.2e} | "
            f"{r['mlups']:.1f} MLUPS ({r['wall_s']:.2f}s)"
        )
        if is_hero:
            r["regime_label"] = "C-Pillar Vortex Regime" if phi <= 28.0 else "Separated Wake Regime"
            hero_map[phi] = r
        results.append({k: v for k, v in r.items() if isinstance(v, int | float | str | tuple)})

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    target_fig = (out_dir / "ahmed_body_wind_tunnel.png") if fig_path is None else fig_path
    meta = (
        f"Grid {grid[0]}x{grid[1]}x{grid[2]} (L={target_length:.0f}, blockage "
        f"{results[0]['blockage_pct']:.1f}%) | Re_L={reynolds_l:.0f} | "
        f"CollisionModel.RR + LES Cs={smagorinsky_cs:.2f} | ChannelMovingGround | "
        f"Backend: {resolved.upper()} ({results[0]['mlups']:.0f} MLUPS)"
    )
    saved = export_ahmed_comparison_figure(
        results,
        (hero_map[hero_angles[0]], hero_map[hero_angles[1]]),
        target_fig,
        meta_subtitle=meta,
        use_pyvista=use_pyvista,
    )
    return results, saved


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Ahmed Body multi-part virtual wind tunnel.")
    parser.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--angles", type=float, nargs="+", default=[15.0, 25.0, 30.0, 35.0])
    parser.add_argument("--reynolds", type=float, default=1500.0)
    parser.add_argument("--smagorinsky-cs", type=float, default=0.16)
    parser.add_argument("--warmup-steps", type=int, default=3000)
    parser.add_argument("--avg-steps", type=int, default=3550)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ahmed_body"))
    parser.add_argument("--fig-path", type=Path, default=None)
    parser.add_argument("--no-vtk", action="store_true")
    parser.add_argument("--no-pyvista", action="store_true")
    args = parser.parse_args()

    angles = tuple(args.angles)
    hero = (25.0, 35.0) if (25.0 in angles and 35.0 in angles) else (angles[0], angles[-1])
    _, fig = run_demo(
        backend=args.backend,
        angles=angles,
        hero_angles=hero,
        reynolds_l=args.reynolds,
        smagorinsky_cs=args.smagorinsky_cs,
        warmup_steps=args.warmup_steps,
        avg_steps=args.avg_steps,
        out_dir=args.out_dir,
        fig_path=args.fig_path,
        export_vtk=not args.no_vtk,
        use_pyvista=not args.no_pyvista,
    )
    print(f"Saved Ahmed Body wind tunnel figure -> {fig}")


if __name__ == "__main__":
    main()
