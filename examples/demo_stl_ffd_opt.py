"""3D STL + C1 FFD + 2nd-order Bouzidi automotive rear-shaping RL demo (zero PyTorch).

Demonstrates the complete v0.6a aerodynamic shape-optimization workflow:
  1. 1D sub-grid FFD sweep ablation comparing 2nd-order Bouzidi vs. half-way staircase drag
     smoothness (verifying smooth sub-grid gradients for RL).
  2. Equal-budget CEM vs. Random Search over an 8D C1-continuous, z-symmetric rear-body FFD
     (roof fastback, underbody diffuser, side boat-tailing; locked frontal area & V >= 0.90 V0)
     accelerated by sub-ms 3D VRAM snapshot hot-resets.
  3. Independent cold-start steady 6-DoF verification on Baseline / Random / CEM-Optimized.
  4. ParaView .vti/.vtp export (to gitignored outputs/) and fixed 3/4-view PyVista PNG + GIF.

Also supports arbitrary external watertight STLs via ``--stl path/to/model.stl``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from _ffd_viz import (
    compute_wake_q_and_omega_x,
    export_ffd_morph_gif,
    export_ffd_summary_figure,
)
from numpy.typing import NDArray
from wind_tunnel_stl import align_mesh_axes

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    STLShapeOptEnv,
    TriangleMesh,
    available_backends,
    create_solver,
    export_solver_vti,
    export_vtp,
    load_stl,
    make_fastback_body_meshes,
    mesh_curved_links,
    place_mesh_in_tunnel,
    sample_surface_cp,
    voxelize_assembly,
)
from aero_rl._stl_opt_utils import quiescent_gauge_offset, wrench_vec
from aero_rl.ffd_3d import make_default_rear_ffd


def _evaluate_cold_start(
    env: STLShapeOptEnv,
    z_vec: NDArray[np.float64],
    *,
    backend: str,
    grid: tuple[int, int, int],
    u_inlet: float,
    reynolds_l: float,
    smagorinsky_cs: float,
    sponge: tuple[int, float],
    warmup_steps: int,
    avg_steps: int,
    sample_stride: int,
    use_curved: bool,
    keep_fields: bool,
    vtk_dir: Path | None = None,
    vtk_prefix: str = "case",
) -> dict[str, Any]:
    """Independent cold-start steady 6-DoF verification with zero hot-start bias."""
    nx, ny, nz = grid
    body_mesh, disp_mag = env.ffd.deform(z_vec)
    fixed_parts = env.fixed_parts
    parts = [*fixed_parts, (body_mesh, 1)]
    boundary = env._boundary
    allow_g = env._allow_ground_touch
    mask = voxelize_assembly(parts, nx, ny, nz, margin=env._margin, allow_ground_touch=allow_g)
    merged = TriangleMesh.merge([body_mesh, *[m for m, _ in fixed_parts]])
    links = mesh_curved_links(merged, mask) if use_curved else None
    w0 = (
        quiescent_gauge_offset(backend, grid, mask, env.ref_point, boundary, links)
        if allow_g
        else np.zeros(6, dtype=np.float64)
    )
    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        nu=float(u_inlet * env.ref_length / reynolds_l),
        u_inlet=u_inlet,
        collision=CollisionModel.RR,
        boundary=boundary,
        smagorinsky_cs=smagorinsky_cs,
        sponge_width=sponge[0],
        sponge_strength=sponge[1],
    )
    solver = create_solver(backend, cfg)
    solver.set_obstacle_mask(mask)
    if links is not None and links[0].shape[0] > 0:
        solver.set_curved_boundary_links(*links)
    solver.reset()

    t0 = time.perf_counter()
    solver.step(warmup_steps)
    if solver.is_diverged():
        raise RuntimeError(f"Cold-start verification diverged during warmup ({vtk_prefix}).")

    stride = max(2, int(sample_stride))
    n_pairs = max(1, avg_steps // stride)
    w_sum = np.zeros(6, dtype=np.float64)
    field_acc = (
        [np.zeros((nz, ny, nx), dtype=np.float64) for _ in range(4)] if keep_fields else None
    )
    field_every = max(1, n_pairs // 10)
    n_fields = 0

    for k in range(n_pairs):
        solver.step(stride - 1)
        wa = wrench_vec(solver.compute_wrench(*env.ref_point))
        solver.step(1)
        wb = wrench_vec(solver.compute_wrench(*env.ref_point))
        if solver.is_diverged():
            raise RuntimeError(f"Cold-start verification diverged in pair {k} ({vtk_prefix}).")
        w_sum += 0.5 * (wa + wb) - w0
        if field_acc is not None and (k % field_every == 0 or k == n_pairs - 1):
            field_acc[0] += solver.density()
            field_acc[1] += solver.velocity_x()
            field_acc[2] += solver.velocity_y()
            field_acc[3] += solver.velocity_z()
            n_fields += 1

    wall_s = time.perf_counter() - t0
    w_avg = w_sum / float(n_pairs)
    q_a = 0.5 * cfg.rho0 * (u_inlet**2) * env.ref_area
    q_al = q_a * env.ref_length
    vol_ratio = (
        float(body_mesh.volume / env.ffd.base_mesh.volume)
        if env.ffd.base_mesh.volume > 0.0
        else 1.0
    )
    mlups = (nx * ny * nz * (warmup_steps + n_pairs * stride)) / max(wall_s, 1e-9) / 1e6

    res: dict[str, Any] = {
        "cd": float(w_avg[0] / q_a),
        "cl": float(w_avg[1] / q_a),
        "cs": float(w_avg[2] / q_a),
        "cmx": float(w_avg[3] / q_al),
        "cmy": float(w_avg[4] / q_al),
        "cmz": float(w_avg[5] / q_al),
        "volume_ratio": vol_ratio,
        "max_disp": float(disp_mag.max()) if disp_mag.size else 0.0,
        "mlups": mlups,
        "wall_s": wall_s,
        "dims": grid,
        "ref_point": env.ref_point,
        "ref_length": env.ref_length,
        "wx_scale": float(env.ref_length / u_inlet),
        "ffd_params": [float(v) for v in z_vec],
    }

    if keep_fields and field_acc is not None and n_fields > 0:
        rho_f, ux_f, uy_f, uz_f = (
            (acc / float(n_fields)).astype(np.float32) for acc in field_acc
        )
        body_cp = sample_surface_cp(body_mesh, rho_f, mask, rho0=cfg.rho0, u_inlet=u_inlet)
        stilts_mesh = fixed_parts[0][0] if fixed_parts else None
        stilts_cp = (
            sample_surface_cp(stilts_mesh, rho_f, mask, rho0=cfg.rho0, u_inlet=u_inlet)
            if stilts_mesh is not None
            else None
        )
        # Isolate rear slant C-pillar vortices & wake bubble cleanly behind front stilts.
        x_cut = float(env.ffd.base_mesh.bounds_max[0] - 0.36 * env.ref_length)
        q_crit, omega_x = compute_wake_q_and_omega_x(ux_f, uy_f, uz_f, mask, x_cut, sponge[0])
        res.update(
            {
                "body_mesh": body_mesh,
                "stilts_mesh": stilts_mesh,
                "body_cp": body_cp,
                "stilts_cp": stilts_cp,
                "disp_mag": disp_mag,
                "mask": mask,
                "ux": ux_f,
                "uy": uy_f,
                "uz": uz_f,
                "q_crit": q_crit,
                "omega_x": omega_x,
            }
        )
        if vtk_dir is not None:
            vtk_dir.mkdir(parents=True, exist_ok=True)
            export_solver_vti(
                vtk_dir / f"{vtk_prefix}_flow.vti", solver, mask=mask, include_vorticity=True
            )
            meshes = [body_mesh] + ([stilts_mesh] if stilts_mesh is not None else [])
            cps = [body_cp] + ([stilts_cp] if stilts_cp is not None else [])
            disps = [disp_mag.astype(np.float32)] + (
                [np.zeros(stilts_mesh.n_triangles, dtype=np.float32)]
                if stilts_mesh is not None
                else []
            )
            ids = [np.full(body_mesh.n_triangles, 1, dtype=np.uint8)] + (
                [np.full(stilts_mesh.n_triangles, 2, dtype=np.uint8)]
                if stilts_mesh is not None
                else []
            )
            export_vtp(
                vtk_dir / f"{vtk_prefix}_surface.vtp",
                TriangleMesh.merge(meshes),
                cell_scalars={
                    "Cp": np.concatenate(cps),
                    "disp_mag": np.concatenate(disps),
                    "body_id": np.concatenate(ids),
                },
            )
    return res


def _run_1d_smoothness_ablation(
    env_kwargs: dict[str, Any],
    *,
    n_sweep: int,
    sweep_span: float = 0.45,
) -> dict[str, Any]:
    """Compare 1D sub-grid FFD drag smoothness: 2nd-order Bouzidi vs. half-way staircase."""
    # Sweep trailing-edge roof height (i3_j1_k0m1_dy) across finely spaced sub-voxel increments.
    zs = np.linspace(-sweep_span, sweep_span, n_sweep, dtype=np.float64)
    results_cd: dict[bool, list[float]] = {False: [], True: []}
    param_idx = -2
    disp_cells: list[float] = []

    for use_curved in (False, True):
        env = STLShapeOptEnv(
            **env_kwargs, use_curved_boundary=use_curved, action_mode="absolute", use_snapshot=True
        )
        env.reset(seed=0)
        p_idx = max(0, env.ffd.n_params + param_idx)
        if not disp_cells:
            max_dy = float(env.ffd.max_disp[1])
            disp_cells = [float(zv * max_dy) for zv in zs]
        for zv in zs:
            env.reset(seed=0)
            act = np.zeros(env.ffd.n_params, dtype=np.float32)
            act[p_idx] = np.float32(zv)
            _, _, _, _, info = env.step(act)
            results_cd[use_curved].append(float(info["cd"]))

    cd_s = np.asarray(results_cd[False], dtype=np.float64)
    cd_b = np.asarray(results_cd[True], dtype=np.float64)
    # Second-difference roughness isolates sub-grid staircase steps from physical smooth slope.
    rough_s = float(np.sqrt(np.mean(np.diff(cd_s, n=2) ** 2))) if n_sweep >= 3 else 0.0
    rough_b = float(np.sqrt(np.mean(np.diff(cd_b, n=2) ** 2))) if n_sweep >= 3 else 0.0
    ratio = rough_s / max(rough_b, 1e-12)
    return {
        "param_index": param_idx,
        "z_values": [float(v) for v in zs],
        "disp_cells": disp_cells,
        "cd_staircase": [float(v) for v in cd_s],
        "cd_bouzidi": [float(v) for v in cd_b],
        "roughness_staircase": rough_s,
        "roughness_bouzidi": rough_b,
        "smoothness_ratio": ratio,
    }


def _run_random_and_cem(
    env: STLShapeOptEnv,
    *,
    seed: int,
    n_iters: int,
    pop_size: int,
    elite_k: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    """Run equal-budget Random Search vs. Cross-Entropy Method on hot-start STLShapeOptEnv."""
    rng = np.random.default_rng(seed)
    d = env.ffd.n_params
    total_evals = n_iters * pop_size

    def eval_z(z_cand: NDArray[np.float64]) -> tuple[float, float, bool]:
        env.reset(seed=seed)
        _, rew, term, _, info = env.step(z_cand.astype(np.float32))
        ok = (not term) and bool(info["geometry_valid"])
        return float(rew), float(info["cd"]), ok

    # Evaluate exact baseline first so Random & CEM curves start cleanly from J(0).
    base_rew, _, _ = eval_z(np.zeros(d, dtype=np.float64))

    # 1. Random Search (same evaluation budget as CEM).
    rand_best_r, rand_best_z = base_rew, np.zeros(d, dtype=np.float64)
    rand_hist: list[float] = []
    for _ in range(total_evals):
        z = rng.uniform(-0.90, 0.90, size=d)
        rew, _, ok = eval_z(z)
        if ok and rew > rand_best_r:
            rand_best_r, rand_best_z = rew, z.copy()
        rand_hist.append(rand_best_r)

    # 2. Per-iteration Elitist Rank-Weighted CEM (fresh generation elites + global-best anchor).
    mean = np.zeros(d, dtype=np.float64)
    std = np.full(d, 0.60, dtype=np.float64)
    cem_best_r, cem_best_z = base_rew, np.zeros(d, dtype=np.float64)
    cem_hist: list[float] = []
    cem_elite_means: list[float] = []
    cem_iter_evals: list[int] = []

    for it in range(n_iters):
        if it == 0:
            pop = rng.uniform(-0.90, 0.90, size=(pop_size, d))
            pop[0] = 0.0
        else:
            pop = np.clip(rng.normal(mean, std, size=(pop_size, d)), -0.95, 0.95)
        scores = np.empty(pop_size, dtype=np.float64)
        valid_z: list[NDArray[np.float64]] = []
        valid_r: list[float] = []
        for p in range(pop_size):
            rew, _, ok = eval_z(pop[p])
            scores[p] = rew if ok else base_rew - 3.0
            if ok:
                valid_z.append(pop[p].copy())
                valid_r.append(rew)
                if rew > cem_best_r:
                    cem_best_r, cem_best_z = rew, pop[p].copy()
            cem_hist.append(cem_best_r)

        # Anchor elites with single best-so-far while keeping fresh generation diversity.
        valid_z.append(cem_best_z.copy())
        valid_r.append(cem_best_r)
        k_use = min(elite_k, len(valid_r))
        top_idx = np.argsort(valid_r)[-k_use:]
        elites = np.asarray([valid_z[i] for i in top_idx], dtype=np.float64)
        top_scores = np.asarray([valid_r[i] for i in top_idx], dtype=np.float64)
        weights = np.arange(1, k_use + 1, dtype=np.float64)
        weights /= weights.sum()
        w_mean = weights @ elites
        w_std = (
            np.sqrt(weights @ ((elites - w_mean) ** 2))
            if k_use > 1
            else np.full(d, 0.25, dtype=np.float64)
        )
        mean = 0.80 * w_mean + 0.20 * mean
        std = np.clip(0.55 * w_std + 0.45 * std, 0.14, 0.65)
        cem_elite_means.append(float(top_scores.mean()))
        cem_iter_evals.append((it + 1) * pop_size)

    history = {
        "n_params": d,
        "baseline_reward": base_rew,
        "random_evals": list(range(1, total_evals + 1)),
        "random_best_reward": rand_hist,
        "cem_evals": list(range(1, total_evals + 1)),
        "cem_best_reward": cem_hist,
        "cem_iter_evals": cem_iter_evals,
        "cem_elite_reward": cem_elite_means,
    }
    return rand_best_z, cem_best_z, history


def run_demo(
    *,
    backend: str = "auto",
    stl_path: Path | None = None,
    nose_axis: str = "auto",
    up_axis: str = "auto",
    seed: int = 42,
    grid: tuple[int, int, int] = (192, 64, 72),
    target_length: float = 64.0,
    stilt_diameter: float = 0.036,
    reynolds_l: float = 1000.0,
    u_inlet: float = 0.07,
    smagorinsky_cs: float = 0.16,
    sponge: tuple[int, float] = (24, 0.9),
    n_sweep: int = 13,
    n_iters: int = 6,
    pop_size: int = 16,
    elite_k: int = 5,
    warmup_steps: int = 2640,
    n_substeps: int = 1560,
    force_avg_window: int = 1320,
    force_sample_stride: int = 20,
    cold_warmup: int = 2640,
    cold_avg: int = 2640,
    cold_stride: int = 20,
    n_morph_keyframes: int = 6,
    out_dir: Path = Path("outputs/stl_ffd_opt"),
    png_path: Path | None = None,
    gif_path: Path | None = None,
    export_vtk: bool = True,
    use_pyvista: bool = True,
) -> dict[str, Any]:
    """Run full 1D smoothness ablation, CEM vs Random FFD opt, cold verify, and visuals."""
    backends = available_backends()
    resolved = ("cuda" if "cuda" in backends else "cpu") if backend == "auto" else backend
    out_dir.mkdir(parents=True, exist_ok=True)
    vtk_dir = (out_dir / "vtk") if export_vtk else None

    nx, ny, nz = grid
    if stl_path is not None:
        raw = load_stl(stl_path)
        aligned, _, _ = align_mesh_axes(raw, nose_axis=nose_axis, up_axis=up_axis)
        pl = place_mesh_in_tunnel(
            aligned,
            nx,
            ny,
            nz,
            target_length=target_length,
            x_front=0.18 * nx,
            ground_clearance=0.0,
        )
        placed_body = pl.mesh
        fixed_parts: list[tuple[TriangleMesh, int]] = []
    else:
        raw_body, raw_stilts = make_fastback_body_meshes(25.0, stilt_diameter=stilt_diameter)
        pl = place_mesh_in_tunnel(
            TriangleMesh.merge([raw_body, raw_stilts]),
            nx,
            ny,
            nz,
            target_length=target_length,
            x_front=0.18 * nx,
            ground_clearance=0.0,
        )
        placed_body = pl.apply(raw_body)
        fixed_parts = [(pl.apply(raw_stilts), 2)]

    # 8D C1-continuous, z-symmetric rear FFD: roof camber, underbody diffuser & side boat-tail.
    ffd = make_default_rear_ffd(
        placed_body, rear_fraction=0.58, dy_fraction=0.38, dz_fraction=0.38, dx_fraction=0.0
    )

    env_kwargs: dict[str, Any] = dict(
        nx=nx,
        ny=ny,
        nz=nz,
        u_inlet=u_inlet,
        reynolds=reynolds_l,
        smagorinsky_cs=smagorinsky_cs,
        sponge_width=sponge[0],
        sponge_strength=sponge[1],
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelMovingGround,
        ffd=ffd,
        fixed_parts=fixed_parts,
        objective="aero_balance",
        lift_weight=0.50,
        pitch_weight=0.10,
        min_volume_ratio=0.90,
        warmup_steps=warmup_steps,
        n_substeps=n_substeps,
        force_avg_window=force_avg_window,
        force_sample_stride=force_sample_stride,
        max_steps=4,
        margin=2,
        backend=resolved,
    )

    t_start = time.perf_counter()
    print(f"[1/4] 1D FFD sub-grid smoothness ablation ({n_sweep} pts, {resolved.upper()})...")
    ablation = _run_1d_smoothness_ablation(env_kwargs, n_sweep=n_sweep)
    print(
        f"      Staircase roughness={ablation['roughness_staircase']:.5f} vs "
        f"Bouzidi={ablation['roughness_bouzidi']:.5f} "
        f"({ablation['smoothness_ratio']:.2f}x smoother)"
    )

    print(
        f"[2/4] Equal-budget Random vs CEM {ffd.n_params}D C1-FFD search "
        f"({n_iters}x{pop_size} evals)..."
    )
    env = STLShapeOptEnv(
        **env_kwargs, use_curved_boundary=True, action_mode="absolute", use_snapshot=True
    )
    env.reset(seed=seed)
    z_rand, z_cem, history = _run_random_and_cem(
        env, seed=seed, n_iters=n_iters, pop_size=pop_size, elite_k=elite_k
    )

    print("[3/4] Independent cold-start steady 6-DoF verification (Baseline / Random / CEM)...")
    cold_kw = dict(
        backend=resolved,
        grid=grid,
        u_inlet=u_inlet,
        reynolds_l=reynolds_l,
        smagorinsky_cs=smagorinsky_cs,
        sponge=sponge,
        warmup_steps=cold_warmup,
        avg_steps=cold_avg,
        sample_stride=cold_stride,
        use_curved=True,
    )
    z_zero = np.zeros(env.ffd.n_params, dtype=np.float64)
    base_res = _evaluate_cold_start(
        env, z_zero, **cold_kw, keep_fields=True, vtk_dir=vtk_dir, vtk_prefix="baseline"
    )
    rand_res = _evaluate_cold_start(
        env, z_rand, **cold_kw, keep_fields=False, vtk_dir=None, vtk_prefix="random"
    )
    cem_res = _evaluate_cold_start(
        env, z_cem, **cold_kw, keep_fields=True, vtk_dir=vtk_dir, vtk_prefix="optimized"
    )
    for tag, r in (("Baseline", base_res), ("Random  ", rand_res), ("CEM Opt ", cem_res)):
        print(
            f"      {tag}: Cd={r['cd']:.4f}, Cl={r['cl']:+.4f}, Cmz={r['cmz']:+.4f}, "
            f"|Cs|={abs(r['cs']):.2e}, V/V0={100*r['volume_ratio']:.1f}% ({r['mlups']:.0f} MLUPS)"
        )

    print(f"[4/4] Capturing {n_morph_keyframes} morph keyframes and rendering PNG + GIF...")
    cp_base = env.ffd.control_points(z_zero)
    cp_opt = env.ffd.control_points(z_cem)
    alphas = np.linspace(0.0, 1.0, max(2, n_morph_keyframes))
    keyframes: list[dict[str, Any]] = []
    for i, a in enumerate(alphas):
        if i == 0:
            kf = dict(base_res)
        elif i == len(alphas) - 1:
            kf = dict(cem_res)
        else:
            kf_kw = {
                **cold_kw,
                "warmup_steps": max(4, cold_warmup // 2),
                "avg_steps": max(4, cold_avg // 2),
            }
            kf = _evaluate_cold_start(env, float(a) * z_cem, **kf_kw, keep_fields=True)
        kf["alpha"] = float(a)
        kf["cp_grid"] = env.ffd.control_points(float(a) * z_cem)
        keyframes.append(kf)

    cold_clean = {
        k: {mk: mv for mk, mv in r.items() if isinstance(mv, int | float | str | list | tuple)}
        for k, r in (("baseline", base_res), ("random", rand_res), ("cem", cem_res))
    }
    total_wall = time.perf_counter() - t_start
    meta = (
        f"Grid {grid[0]}x{grid[1]}x{grid[2]} (L={target_length:.0f}) | Re_L={reynolds_l:.0f} | "
        f"RR + LES Cs={smagorinsky_cs:.2f} + Bouzidi 2nd-Order + MovingGround | "
        f"{resolved.upper()} ({cem_res['mlups']:.0f} MLUPS, total {total_wall:.1f}s)"
    )
    target_png = (out_dir / "stl_ffd_optimization.png") if png_path is None else png_path
    target_gif = (out_dir / "stl_ffd_optimization.gif") if gif_path is None else gif_path
    saved_png = export_ffd_summary_figure(
        base_case=base_res,
        opt_case=cem_res,
        cp_base=cp_base,
        cp_opt=cp_opt,
        ablation=ablation,
        history=history,
        cold_results=cold_clean,
        meta_subtitle=meta,
        out_path=target_png,
        use_pyvista=use_pyvista,
    )
    saved_gif = export_ffd_morph_gif(
        keyframes=keyframes, cp_base=cp_base, out_path=target_gif, use_pyvista=use_pyvista
    )

    summary = {
        "backend": resolved,
        "grid": list(grid),
        "reynolds_l": reynolds_l,
        "total_wall_s": total_wall,
        "ablation": ablation,
        "cold_start": cold_clean,
        "png_path": str(saved_png),
        "gif_path": str(saved_gif),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="3D STL + FFD + Bouzidi automotive shaping demo.")
    parser.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--stl", type=Path, default=None, help="Optional external watertight STL.")
    parser.add_argument("--nose-axis", default="auto")
    parser.add_argument("--up-axis", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-iters", type=int, default=6)
    parser.add_argument("--pop-size", type=int, default=16)
    parser.add_argument("--elite-k", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/stl_ffd_opt"))
    parser.add_argument("--png-path", type=Path, default=None)
    parser.add_argument("--gif-path", type=Path, default=None)
    parser.add_argument("--no-vtk", action="store_true")
    parser.add_argument("--no-pyvista", action="store_true")
    args = parser.parse_args()

    res = run_demo(
        backend=args.backend,
        stl_path=args.stl,
        nose_axis=args.nose_axis,
        up_axis=args.up_axis,
        seed=args.seed,
        n_iters=args.n_iters,
        pop_size=args.pop_size,
        elite_k=args.elite_k,
        out_dir=args.out_dir,
        png_path=args.png_path,
        gif_path=args.gif_path,
        export_vtk=not args.no_vtk,
        use_pyvista=not args.no_pyvista,
    )
    print(f"Saved PNG -> {res['png_path']} | GIF -> {res['gif_path']}")


if __name__ == "__main__":
    main()
