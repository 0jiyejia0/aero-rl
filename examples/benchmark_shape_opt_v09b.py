"""RTX 4070 Ti SUPER GPU 2D CST & 3D Local B-Spline shape-optimization benchmark (v0.9b).

Zero external optimizer/ML dependencies (pure Python stdlib + NumPy + aero_rl; lazy matplotlib).
Runs two equal-budget CFD shape-optimization studies with independent cold-start verification:
  - Benchmark A (2D): NACA 0012 vs. 4D NACA CMA-ES vs. 9D CST (CEM / CMA-ES / GP-BO)
    under identical Re=300, Bouzidi 2nd-order, NSCBC outlet, and locked t_max >= 12% thickness.
  - Benchmark B (3D): NSCBC per-eval speedup calibration + Global Bernstein (8D) CEM vs.
    Local B-Spline (16D) CEM / CMA-ES / GP-BO on 192x64x72 Fastback (V >= 0.90 V0, Bouzidi+NSCBC).

Example:
    python examples/benchmark_shape_opt_v09b.py --backend auto
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from _shape_opt_viz import export_shape_opt_v09b_figure  # noqa: E402

from aero_rl import (  # noqa: E402
    AirfoilOptEnv,
    AirfoilParams,
    BoundaryCondition,
    CollisionModel,
    CSTAirfoilParams,
    FFDLattice3D,
    OutletModel,
    SolverConfig,
    STLShapeOptEnv,
    TriangleMesh,
    available_backends,
    create_solver,
    cst_airfoil_mask,
    cst_curved_links,
    cst_surface_coords,
    fit_naca4_to_cst,
    make_fastback_body_meshes,
    mesh_curved_links,
    naca4_curved_links,
    naca4_mask,
    place_mesh_in_tunnel,
    voxelize_assembly,
)
from aero_rl._stl_opt_utils import quiescent_gauge_offset, wrench_vec  # noqa: E402
from aero_rl.ffd_3d import make_default_rear_ffd  # noqa: E402
from aero_rl.opt import CMAES, DiagonalCEM, GPBayesianOptimizer  # noqa: E402


def _norm_from_phys(phys: NDArray[np.float64], env: AirfoilOptEnv) -> NDArray[np.float64]:
    low = env._param_low.astype(np.float64)
    high = env._param_high.astype(np.float64)
    return np.clip(2.0 * (phys - low) / (high - low) - 1.0, -1.0, 1.0)


def _run_opt_loop(
    eval_fn,
    *,
    kind: str,
    dim: int,
    x0: NDArray[np.float64],
    budget: int,
    pop_size: int,
    seed: int,
    base_score: float,
    bo_init: int,
    bo_batch: int = 1,
    bo_init_radius: float = 0.85,
) -> tuple[NDArray[np.float64], list[float]]:
    """Run equal-budget black-box optimization returning (best_feasible_x, best_feasible_curve)."""
    best_x = x0.copy()
    best_v = float(base_score)
    curve: list[float] = []

    if kind == "random":
        rng = np.random.default_rng(seed)
        for idx in range(budget):
            x = x0.copy() if idx == 0 else rng.uniform(-0.95, 0.95, size=dim)
            val, feas = eval_fn(x)
            if feas and val > best_v:
                best_v, best_x = val, x.copy()
            curve.append(best_v)
        return best_x, curve

    if kind == "cem":
        opt: Any = DiagonalCEM(
            dim,
            pop_size=pop_size,
            elite_k=max(2, pop_size // 3),
            x0=x0,
            init_std=0.50,
            maximize=True,
            seed=seed,
        )
        batch_q = pop_size
    elif kind == "cmaes":
        opt = CMAES(dim, x0=x0, sigma0=0.35, pop_size=pop_size, maximize=True, seed=seed)
        batch_q = pop_size
    elif kind == "bo":
        opt = GPBayesianOptimizer(
            dim,
            x0=x0,
            n_init=min(bo_init, max(4, budget // 3)),
            init_radius=bo_init_radius,
            acquisition="ei",
            n_candidates=1536,
            maximize=True,
            seed=seed,
        )
        batch_q = bo_batch
    else:
        raise ValueError(f"Unknown optimizer kind {kind!r}.")

    done = 0
    while done < budget:
        q = min(batch_q, budget - done)
        xs = opt.ask(batch_size=q)
        vals = np.empty(q, dtype=np.float64)
        for i in range(q):
            v, feas = eval_fn(xs[i])
            vals[i] = v
            if feas and v > best_v:
                best_v, best_x = v, xs[i].copy()
            curve.append(best_v)
        opt.tell(xs, vals)
        done += q
    return best_x, curve


def _cold_verify_2d(
    backend: str,
    *,
    nx: int,
    ny: int,
    chord: float,
    reynolds: float,
    u_inlet: float,
    warmup: int,
    avg: int,
    naca: AirfoilParams | None = None,
    cst: CSTAirfoilParams | None = None,
) -> dict[str, Any]:
    xp, yp = 0.30 * nx, 0.5 * (ny - 1)
    nu = (u_inlet * chord) / reynolds
    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nu=nu,
        u_inlet=u_inlet,
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelFreeSlip,
        outlet=OutletModel.NSCBC,
        outlet_sigma=0.25,
    )
    if cst is not None:
        mask = cst_airfoil_mask(nx, ny, chord, xp, yp, cst)
        links = cst_curved_links(mask, chord, xp, yp, cst)
        surf = cst_surface_coords(np.linspace(0.0, 1.0, 201), cst)
        max_t, min_int = surf.max_thickness, surf.min_interior_thickness
        alpha_deg = cst.alpha_deg
    else:
        assert naca is not None
        mask = naca4_mask(nx, ny, chord, xp, yp, naca)
        links = naca4_curved_links(mask, chord, xp, yp, naca)
        max_t, min_int = naca.t, naca.t
        alpha_deg = naca.alpha_deg

    s = create_solver(backend, cfg)
    s.set_obstacle_mask(mask)
    if links[0].shape[0] > 0:
        s.set_curved_boundary_links(*links)
    s.reset()
    stats = s.step_and_sample_forces(warmup + avg, avg, 2)
    q_inf = 0.5 * cfg.rho0 * (u_inlet**2) * chord
    cd = float(stats.fx_mean / q_inf)
    cl = float(stats.fy_mean / q_inf)
    return {
        "cd": cd,
        "cl": cl,
        "ld": float(cl / max(cd, 0.05)),
        "alpha_deg": float(alpha_deg),
        "max_thickness": float(max_t),
        "min_interior_thickness": float(min_int),
        "diverged": bool(s.is_diverged() or stats.diverged),
    }


def _run_benchmark_2d(
    backend: str,
    *,
    grid: tuple[int, int],
    chord: float,
    reynolds: float,
    budget: int,
    pop_size: int,
    eval_steps: tuple[int, int, int],
    cold_steps: tuple[int, int],
    seed: int,
) -> dict[str, Any]:
    nx, ny = grid
    u_inlet = 0.06
    warmup, substeps, avg_win = eval_steps
    common_kw: dict[str, Any] = dict(
        nx=nx,
        ny=ny,
        chord=chord,
        u_inlet=u_inlet,
        reynolds=reynolds,
        objective="lift_to_drag",
        backend=backend,
        warmup_steps=warmup,
        n_substeps=substeps,
        force_avg_window=avg_win,
        max_steps=2,
        randomize_init=False,
        use_curved_boundary=True,
        min_thickness_ratio=0.12,
        action_mode="absolute",
        outlet=OutletModel.NSCBC,
        outlet_sigma=0.25,
        collision=CollisionModel.RR,
        use_snapshot=True,
    )
    env_naca = AirfoilOptEnv(**common_kw, param_mode="naca4")
    env_cst = AirfoilOptEnv(**common_kw, param_mode="cst", cst_order=3)
    env_naca.reset(seed=seed)
    env_cst.reset(seed=seed)

    base_naca = AirfoilParams(m=0.0, p=0.4, t=0.12, alpha_deg=0.0)
    base_cst = fit_naca4_to_cst(base_naca, order=3)
    x0_naca = _norm_from_phys(np.array([0.0, 0.4, 0.12, 0.0], dtype=np.float64), env_naca)

    # Bijective (thickness_weights > 0, camber_weights, alpha) CST coordinates -> guaranteed
    # non-self-intersecting anywhere in [-1, 1]^9 while superseding high-camber NACA4 shapes.
    ct_low = np.array([0.22, 0.22, 0.20, 0.16, -0.05, -0.05, -0.05, -0.05, -15.0], dtype=np.float64)
    ct_high = np.array([0.52, 0.50, 0.46, 0.44, 0.36, 0.42, 0.46, 0.48, 15.0], dtype=np.float64)
    wu0 = np.asarray(base_cst.upper_weights, dtype=np.float64)
    wl0 = np.asarray(base_cst.lower_weights, dtype=np.float64)
    ct0 = np.concatenate([wu0 - wl0, 0.5 * (wu0 + wl0), [0.0]])
    x0_cst = np.clip(2.0 * (ct0 - ct_low) / (ct_high - ct_low) - 1.0, -1.0, 1.0)

    def ct_to_env_action(z_ct: NDArray[np.float64]) -> NDArray[np.float32]:
        phys = ct_low + 0.5 * (np.clip(z_ct, -1.0, 1.0) + 1.0) * (ct_high - ct_low)
        tw, cw, alp = phys[:4], phys[4:8], phys[8]
        raw_p = np.concatenate([cw + 0.5 * tw, cw - 0.5 * tw, [alp]])
        return _norm_from_phys(raw_p, env_cst).astype(np.float32)

    def eval_naca(x: NDArray[np.float64]) -> tuple[float, bool]:
        env_naca.reset(seed=seed)
        _, rew, term, _, info = env_naca.step(x.astype(np.float32))
        feas = (
            (not term)
            and bool(info["geometry_valid"])
            and bool(info["thickness_valid"])
            and float(info["max_thickness"]) >= 0.12 - 1e-6
        )
        return float(rew), feas

    def eval_cst(x: NDArray[np.float64]) -> tuple[float, bool]:
        env_cst.reset(seed=seed)
        _, rew, term, _, info = env_cst.step(ct_to_env_action(x))
        feas = (
            (not term)
            and bool(info["geometry_valid"])
            and bool(info["thickness_valid"])
            and float(info["max_thickness"]) >= 0.12 - 1e-6
        )
        return float(rew), feas

    base_rew, _ = eval_cst(x0_cst)

    t0 = time.perf_counter()
    x_naca, c_naca = _run_opt_loop(
        eval_naca,
        kind="cmaes",
        dim=4,
        x0=x0_naca,
        budget=budget,
        pop_size=pop_size,
        seed=seed,
        base_score=base_rew,
        bo_init=10,
    )
    _, c_rnd = _run_opt_loop(
        eval_cst,
        kind="random",
        dim=9,
        x0=x0_cst,
        budget=budget,
        pop_size=pop_size,
        seed=seed,
        base_score=base_rew,
        bo_init=16,
    )
    x_cem, c_cem = _run_opt_loop(
        eval_cst,
        kind="cem",
        dim=9,
        x0=x0_cst,
        budget=budget,
        pop_size=pop_size,
        seed=seed,
        base_score=base_rew,
        bo_init=16,
    )
    x_cma, c_cma = _run_opt_loop(
        eval_cst,
        kind="cmaes",
        dim=9,
        x0=x0_cst,
        budget=budget,
        pop_size=pop_size,
        seed=seed,
        base_score=base_rew,
        bo_init=16,
    )
    x_bo, c_bo = _run_opt_loop(
        eval_cst,
        kind="bo",
        dim=9,
        x0=x0_cst,
        budget=budget,
        pop_size=pop_size,
        seed=seed,
        base_score=base_rew,
        bo_init=18,
        bo_batch=1,
        bo_init_radius=0.80,
    )
    opt_wall_s = time.perf_counter() - t0

    # Decode champion parameters and run independent cold-start verification.
    p_naca = env_naca._action_to_naca4(x_naca.astype(np.float32))
    p_cem = env_cst._action_to_cst(ct_to_env_action(x_cem))
    p_cma = env_cst._action_to_cst(ct_to_env_action(x_cma))
    p_bo = env_cst._action_to_cst(ct_to_env_action(x_bo))

    cold_kw = dict(
        nx=nx, ny=ny, chord=chord, reynolds=reynolds, u_inlet=u_inlet,
        warmup=cold_steps[0], avg=cold_steps[1],
    )
    cold = {
        "baseline": _cold_verify_2d(backend, **cold_kw, naca=base_naca),
        "naca_cmaes": _cold_verify_2d(backend, **cold_kw, naca=p_naca),
        "cst_cem": _cold_verify_2d(backend, **cold_kw, cst=p_cem),
        "cst_cmaes": _cold_verify_2d(backend, **cold_kw, cst=p_cma),
        "cst_bo": _cold_verify_2d(backend, **cold_kw, cst=p_bo),
    }

    # Export clean unrotated profile coordinates for Panel (a).
    xs = np.linspace(0.0, 1.0, 201, dtype=np.float64)
    from aero_rl.geometry import _naca4_camber_line, _naca4_half_thickness

    def _naca_prof(p: AirfoilParams) -> dict[str, list[float]]:
        yc = np.broadcast_to(_naca4_camber_line(xs, p.m, p.p), xs.shape).astype(np.float64)
        yt = _naca4_half_thickness(xs, p.t)
        return {
            "y_upper": (yc + yt).tolist(),
            "y_lower": (yc - yt).tolist(),
            "camber": yc.tolist(),
            "thickness": (2.0 * yt).tolist(),
        }

    def _cst_prof(p: CSTAirfoilParams) -> dict[str, list[float]]:
        sf = cst_surface_coords(xs, p)
        return {
            "y_upper": sf.y_upper.tolist(),
            "y_lower": sf.y_lower.tolist(),
            "camber": sf.camber.tolist(),
            "thickness": sf.thickness.tolist(),
        }

    cst_keys = ("cst_cem", "cst_cmaes", "cst_bo")
    best_cst_key = max(cst_keys, key=lambda k: cold[k]["ld"])
    return {
        "grid": [nx, ny],
        "chord": chord,
        "reynolds": reynolds,
        "budget": budget,
        "opt_wall_s": opt_wall_s,
        "baseline_reward": float(base_rew),
        "eval_axis": list(range(1, budget + 1)),
        "curves": {
            "random_cst": c_rnd,
            "naca_cmaes": c_naca,
            "cst_cem": c_cem,
            "cst_cmaes": c_cma,
            "cst_bo": c_bo,
        },
        "cold": cold,
        "best_cst_method": best_cst_key,
        "method_labels": {
            "cst_cem": "9D CST CEM",
            "cst_cmaes": "9D CST CMA-ES",
            "cst_bo": "9D CST GP-BO",
        },
        "profiles": {
            "x": xs.tolist(),
            "baseline": _naca_prof(base_naca),
            "naca_cmaes": _naca_prof(p_naca),
            "cst_cem": _cst_prof(p_cem),
            "cst_cmaes": _cst_prof(p_cma),
            "cst_bo": _cst_prof(p_bo),
        },
    }


def _cold_verify_3d(
    env: STLShapeOptEnv,
    z_vec: NDArray[np.float64],
    *,
    backend: str,
    grid: tuple[int, int, int],
    u_inlet: float,
    reynolds_l: float,
    smagorinsky_cs: float,
    warmup: int,
    avg: int,
    stride: int,
) -> dict[str, float]:
    nx, ny, nz = grid
    body_mesh, _ = env.ffd.deform(z_vec)
    fixed_parts = env.fixed_parts
    mask = voxelize_assembly(
        [*fixed_parts, (body_mesh, 1)], nx, ny, nz, margin=env._margin, allow_ground_touch=True
    )
    merged = TriangleMesh.merge([body_mesh, *[m for m, _ in fixed_parts]])
    links = mesh_curved_links(merged, mask)
    w0 = quiescent_gauge_offset(
        backend, grid, mask, env.ref_point, BoundaryCondition.ChannelMovingGround, links
    )
    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        nu=float(u_inlet * env.ref_length / reynolds_l),
        u_inlet=u_inlet,
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelMovingGround,
        smagorinsky_cs=smagorinsky_cs,
        outlet=OutletModel.NSCBC,
        outlet_sigma=0.25,
        sponge_width=0,
        sponge_strength=0.0,
    )
    s = create_solver(backend, cfg)
    s.set_obstacle_mask(mask)
    if links[0].shape[0] > 0:
        s.set_curved_boundary_links(*links)
    s.reset()
    s.step(warmup)
    st = max(2, int(stride))
    n_pairs = max(1, avg // st)
    w_sum = np.zeros(6, dtype=np.float64)
    for _ in range(n_pairs):
        s.step(st - 1)
        wa = wrench_vec(s.compute_wrench(*env.ref_point))
        s.step(1)
        wb = wrench_vec(s.compute_wrench(*env.ref_point))
        w_sum += 0.5 * (wa + wb) - w0
    w_avg = w_sum / float(n_pairs)
    q_a = 0.5 * cfg.rho0 * (u_inlet**2) * env.ref_area
    q_al = q_a * env.ref_length
    return {
        "cd": float(w_avg[0] / q_a),
        "cl": float(w_avg[1] / q_a),
        "cs": float(w_avg[2] / q_a),
        "cmz": float(w_avg[5] / q_al),
        "volume_ratio": float(body_mesh.volume / env.ffd.base_mesh.volume),
        "diverged": float(s.is_diverged()),
    }


def _run_benchmark_3d(
    backend: str,
    *,
    grid: tuple[int, int, int],
    target_length: float,
    stilt_diameter: float,
    reynolds_l: float,
    budget: int,
    pop_size: int,
    nscbc_steps: tuple[int, int, int, int],
    zouhe_steps: tuple[int, int, int, int],
    cold_steps: tuple[int, int, int],
    seed: int,
) -> dict[str, Any]:
    nx, ny, nz = grid
    u_inlet = 0.07
    smag_cs = 0.16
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
    body = pl.apply(raw_body)
    stilts = pl.apply(raw_stilts)

    ffd_bern = make_default_rear_ffd(
        body, rear_fraction=0.58, basis="bernstein", dy_fraction=0.38, dz_fraction=0.38
    )
    ffd_bspl = make_default_rear_ffd(
        body, rear_fraction=0.58, basis="bspline", dy_fraction=0.38, dz_fraction=0.38
    )

    # Local-support diagnostic profile for Panel (c) top.
    sx = np.linspace(0.0, 1.0, 81, dtype=np.float64)
    pts_1d = np.column_stack([sx, np.full_like(sx, 0.5), np.full_like(sx, 0.5)])
    lat_bn = FFDLattice3D((0, 0, 0), (1, 1, 1), n_cp=(4, 2, 2), basis="bernstein")
    lat_bs = FFDLattice3D((0, 0, 0), (1, 1, 1), n_cp=(6, 2, 2), basis="bspline", degree=(2, 1, 1))
    d_bn = np.zeros((4, 2, 2, 3), dtype=np.float64)
    d_bs = np.zeros((6, 2, 2, 3), dtype=np.float64)
    d_bn[-1, :, :, 1] = 1.0
    d_bs[-1, :, :, 1] = 1.0
    local_demo = {
        "s": sx.tolist(),
        "bernstein_disp": (lat_bn.deform_points(pts_1d, d_bn) - pts_1d)[:, 1].tolist(),
        "bspline_disp": (lat_bs.deform_points(pts_1d, d_bs) - pts_1d)[:, 1].tolist(),
    }

    def _make_stl_env(ffd, outlet: OutletModel, sponge: tuple[int, float], steps_t):
        return STLShapeOptEnv(
            nx=nx,
            ny=ny,
            nz=nz,
            u_inlet=u_inlet,
            reynolds=reynolds_l,
            smagorinsky_cs=smag_cs,
            sponge_width=sponge[0],
            sponge_strength=sponge[1],
            collision=CollisionModel.RR,
            boundary=BoundaryCondition.ChannelMovingGround,
            outlet=outlet,
            outlet_sigma=0.25,
            ffd=ffd,
            fixed_parts=[(stilts, 2)],
            objective="aero_balance",
            action_mode="absolute",
            lift_weight=0.50,
            pitch_weight=0.10,
            min_volume_ratio=0.90,
            warmup_steps=steps_t[0],
            n_substeps=steps_t[1],
            force_avg_window=steps_t[2],
            force_sample_stride=steps_t[3],
            max_steps=4,
            margin=2,
            use_curved_boundary=True,
            use_snapshot=True,
            backend=backend,
        )

    # 1. Calibrate NSCBC vs ZouHe+Sponge per-evaluation wall-time speedup.
    env_z = _make_stl_env(ffd_bern, OutletModel.ZouHePressure, (min(24, nx // 7), 0.9), zouhe_steps)
    env_n_bn = _make_stl_env(ffd_bern, OutletModel.NSCBC, (0, 0.0), nscbc_steps)
    env_n_bs = _make_stl_env(ffd_bspl, OutletModel.NSCBC, (0, 0.0), nscbc_steps)
    env_z.reset(seed=seed)
    env_n_bn.reset(seed=seed)
    env_n_bs.reset(seed=seed)

    probe_z = np.zeros(ffd_bern.n_params, dtype=np.float32)
    probe_z[-2] = 0.25
    t_z0 = time.perf_counter()
    for _ in range(2):
        env_z.reset(seed=seed)
        _, _, _, _, info_z = env_z.step(probe_z)
    zouhe_eval_s = (time.perf_counter() - t_z0) / 2.0

    t_n0 = time.perf_counter()
    for _ in range(2):
        env_n_bn.reset(seed=seed)
        _, _, _, _, info_n = env_n_bn.step(probe_z)
    nscbc_eval_s = (time.perf_counter() - t_n0) / 2.0
    nscbc_speedup = {
        "zouhe_eval_s": float(zouhe_eval_s),
        "nscbc_eval_s": float(nscbc_eval_s),
        "speedup_x": float(zouhe_eval_s / max(nscbc_eval_s, 1e-9)),
        "probe_cd_zouhe": float(info_z["cd"]),
        "probe_cd_nscbc": float(info_n["cd"]),
    }

    # 2. Equal-budget optimization (8D Bernstein CEM vs 16D B-Spline CEM / CMA-ES / GP-BO).
    def make_eval_3d(env: STLShapeOptEnv):
        def _eval(x: NDArray[np.float64]) -> tuple[float, bool]:
            env.reset(seed=seed)
            _, rew, term, _, info = env.step(x.astype(np.float32))
            ok = (
                (not term)
                and bool(info["geometry_valid"])
                and float(info["volume_ratio"]) >= 0.90 - 1e-4
            )
            return float(rew), ok

        return _eval

    ev_bn = make_eval_3d(env_n_bn)
    ev_bs = make_eval_3d(env_n_bs)
    z0_bn = np.zeros(ffd_bern.n_params, dtype=np.float64)
    z0_bs = np.zeros(ffd_bspl.n_params, dtype=np.float64)
    base_rew, _ = ev_bs(z0_bs)

    t_opt = time.perf_counter()
    z_bn_cem, c_bn_cem = _run_opt_loop(
        ev_bn, kind="cem", dim=ffd_bern.n_params, x0=z0_bn,
        budget=budget, pop_size=pop_size, seed=seed, base_score=base_rew, bo_init=16,
    )
    z_bs_cem, c_bs_cem = _run_opt_loop(
        ev_bs, kind="cem", dim=ffd_bspl.n_params, x0=z0_bs,
        budget=budget, pop_size=pop_size, seed=seed, base_score=base_rew, bo_init=24,
    )
    z_bs_cma, c_bs_cma = _run_opt_loop(
        ev_bs, kind="cmaes", dim=ffd_bspl.n_params, x0=z0_bs,
        budget=budget, pop_size=pop_size, seed=seed, base_score=base_rew, bo_init=24,
    )
    z_bs_bo, c_bs_bo = _run_opt_loop(
        ev_bs,
        kind="bo",
        dim=ffd_bspl.n_params,
        x0=z0_bs,
        budget=budget,
        pop_size=pop_size,
        seed=seed,
        base_score=base_rew,
        bo_init=18,
        bo_batch=1,
        bo_init_radius=0.55,
    )
    opt_wall_s = time.perf_counter() - t_opt

    # 3. Independent cold-start 6-DoF verification on all champions.
    cold_kw = dict(
        backend=backend, grid=grid, u_inlet=u_inlet, reynolds_l=reynolds_l,
        smagorinsky_cs=smag_cs, warmup=cold_steps[0], avg=cold_steps[1], stride=cold_steps[2],
    )
    cold = {
        "baseline": _cold_verify_3d(env_n_bs, z0_bs, **cold_kw),
        "bernstein_cem": _cold_verify_3d(env_n_bn, z_bn_cem, **cold_kw),
        "bspline_cem": _cold_verify_3d(env_n_bs, z_bs_cem, **cold_kw),
        "bspline_cmaes": _cold_verify_3d(env_n_bs, z_bs_cma, **cold_kw),
        "bspline_bo": _cold_verify_3d(env_n_bs, z_bs_bo, **cold_kw),
    }
    return {
        "grid": list(grid),
        "reynolds_l": reynolds_l,
        "budget": budget,
        "opt_wall_s": opt_wall_s,
        "baseline_reward": float(base_rew),
        "nscbc_speedup": nscbc_speedup,
        "local_support_demo": local_demo,
        "eval_axis": list(range(1, budget + 1)),
        "curves": {
            "bernstein_cem": c_bn_cem,
            "bspline_cem": c_bs_cem,
            "bspline_cmaes": c_bs_cma,
            "bspline_bo": c_bs_bo,
        },
        "cold": cold,
    }


def run_benchmark(
    *,
    backend: str = "auto",
    seed: int = 42,
    grid_2d: tuple[int, int] = (256, 112),
    chord_2d: float = 48.0,
    reynolds_2d: float = 300.0,
    budget_2d: int = 120,
    pop_2d: int = 12,
    eval_steps_2d: tuple[int, int, int] = (1000, 1000, 300),
    cold_steps_2d: tuple[int, int] = (2400, 1000),
    grid_3d: tuple[int, int, int] = (192, 64, 72),
    length_3d: float = 64.0,
    stilt_diam_3d: float = 0.036,
    reynolds_3d: float = 1000.0,
    budget_3d: int = 96,
    pop_3d: int = 16,
    nscbc_steps_3d: tuple[int, int, int, int] = (1800, 640, 320, 20),
    zouhe_steps_3d: tuple[int, int, int, int] = (2640, 1560, 1320, 20),
    cold_steps_3d: tuple[int, int, int] = (2400, 1200, 20),
    out_dir: Path | None = Path("outputs/shape_opt_v09b"),
    fig_path: Path = Path("docs/assets/shape_opt_v09b.png"),
) -> tuple[dict[str, Any], Path]:
    resolved = (
        ("cuda" if "cuda" in available_backends() else "cpu") if backend == "auto" else backend
    )
    print(f"=== aero-rl v0.9b Shape Optimization Benchmark ({resolved.upper()}) ===")
    b2 = _run_benchmark_2d(
        resolved,
        grid=grid_2d,
        chord=chord_2d,
        reynolds=reynolds_2d,
        budget=budget_2d,
        pop_size=pop_2d,
        eval_steps=eval_steps_2d,
        cold_steps=cold_steps_2d,
        seed=seed,
    )
    print(f"[2D CST vs NACA4, {b2['opt_wall_s']:.1f}s] Cold-start Cl/Cd (t >= 12%):")
    for k, r in b2["cold"].items():
        print(
            f"  {k:12s}: Cd={r['cd']:.4f}, Cl={r['cl']:+.4f}, L/D={r['ld']:.3f}, "
            f"t_max={100*r['max_thickness']:.1f}%, AoA={r['alpha_deg']:+.1f} deg"
        )

    b3 = _run_benchmark_3d(
        resolved,
        grid=grid_3d,
        target_length=length_3d,
        stilt_diameter=stilt_diam_3d,
        reynolds_l=reynolds_3d,
        budget=budget_3d,
        pop_size=pop_3d,
        nscbc_steps=nscbc_steps_3d,
        zouhe_steps=zouhe_steps_3d,
        cold_steps=cold_steps_3d,
        seed=seed,
    )
    sp = b3["nscbc_speedup"]
    print(
        f"[3D NSCBC Speedup] {sp['speedup_x']:.2f}x "
        f"({sp['zouhe_eval_s']:.2f}s -> {sp['nscbc_eval_s']:.2f}s/eval)"
    )
    print(f"[3D Local B-Spline vs Bernstein, {b3['opt_wall_s']:.1f}s] Cold-start 6-DoF:")
    base_cd = b3["cold"]["baseline"]["cd"]
    for k, r in b3["cold"].items():
        pct = 100.0 * (r["cd"] - base_cd) / max(base_cd, 1e-12)
        print(
            f"  {k:15s}: Cd={r['cd']:.4f} ({pct:+.1f}%), Cl={r['cl']:+.4f}, "
            f"Cmz={r['cmz']:+.4f}, V/V0={100*r['volume_ratio']:.1f}%"
        )

    summary: dict[str, Any] = {"backend": resolved, "seed": seed, "bench_2d": b2, "bench_3d": b3}
    saved = export_shape_opt_v09b_figure(summary, fig_path)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved figure: {saved} ({saved.stat().st_size / 1024:.1f} KB)")
    return summary, saved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run v0.9b 2D CST & 3D Local B-Spline GPU benchmark.")
    p.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fig-path", type=Path, default=Path("docs/assets/shape_opt_v09b.png"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/shape_opt_v09b"))
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_benchmark(backend=a.backend, seed=a.seed, out_dir=a.out_dir, fig_path=a.fig_path)
