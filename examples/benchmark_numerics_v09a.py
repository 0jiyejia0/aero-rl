"""Benchmark v0.9a CFD numerics: NSCBC/Convective outlets, Vreman SGS, and HRR collision.

Generates a 3-column publication figure (`docs/assets/cfd_numerics_v09a.png`):
  - (a) 2D & 3D acoustic pulse reflection waveform and reflected energy ratio
        (`ZouHePressure` vs. `Convective` vs. `NSCBC`).
  - (b) 3D Fastback bluff-body (`ChannelMovingGround` + Bouzidi, zero sponge) Cd(t)
        transient convergence showing elimination of longitudinal standing-wave ringing.
  - (c) Laminar Poiseuille velocity-profile error (`Vreman` zero near-wall viscosity vs.
        static `Smagorinsky` at Cs=0.18) + RTX 4070 Ti SUPER CUDA MLUPS & high-Re stability.

Example:
    python examples/benchmark_numerics_v09a.py --backend auto
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    OutletModel,
    SolverConfig,
    SubgridModel,
    TriangleMesh,
    available_backends,
    create_batched_solver,
    create_solver,
    cylinder_mask,
    make_fastback_body_meshes,
    mesh_curved_links,
    place_mesh_in_tunnel,
    sphere_mask,
    voxelize_assembly,
)


def _measure_acoustic_2d(
    backend: str, nx: int = 96, nx_ref: int = 256, ny: int = 12
) -> dict[str, Any]:
    pulse_steps = 24
    meas_x0, meas_x1 = 40, nx - 2
    t_inc, t_refl = 135, 210

    def run_wave(dom_nx: int, outlet: OutletModel, target_t: int):
        cfg = SolverConfig(
            nx=dom_nx,
            ny=ny,
            nu=0.02,
            u_inlet=0.0,
            boundary=BoundaryCondition.ChannelFreeSlip,
            outlet=outlet,
            outlet_sigma=0.25,
        )
        s = create_solver(backend, cfg)
        mask = np.zeros((ny, dom_nx), dtype=np.uint8)
        mask[:, 2] = 1
        wall_idx = np.flatnonzero(mask.ravel()).astype(np.uint64)
        s.set_obstacle_mask(mask)
        s.reset()
        wuy = np.zeros_like(wall_idx, dtype=np.float32)
        for t in range(pulse_steps):
            amp = float(0.025 * math.sin(math.pi * (t + 0.5) / pulse_steps) ** 2)
            s.set_wall_velocity_cells(wall_idx, np.full(wall_idx.shape, amp, dtype=np.float32), wuy)
            s.step(1)
        s.clear_wall_velocities()
        s.step(target_t - pulse_steps)
        return s

    ref_inc = run_wave(nx_ref, OutletModel.ZouHePressure, t_inc)
    ref_after = run_wave(nx_ref, OutletModel.ZouHePressure, t_refl)
    solvers = {
        "zouhe": run_wave(nx, OutletModel.ZouHePressure, t_refl),
        "convective": run_wave(nx, OutletModel.Convective, t_refl),
        "nscbc": run_wave(nx, OutletModel.NSCBC, t_refl),
    }

    sl = slice(meas_x0, meas_x1 + 1)
    yc = ny // 2
    dr_inc_peak = float(np.max(np.abs(ref_inc.density()[yc, sl] - 1.0)))

    def wave_energy(s, ref, vs_quiet: bool = False) -> float:
        dr = (s.density()[:, sl] - 1.0) if vs_quiet else (s.density()[:, sl] - ref.density()[:, sl])
        du = (
            s.velocity_x()[:, sl]
            if vs_quiet
            else (s.velocity_x()[:, sl] - ref.velocity_x()[:, sl])
        )
        dv = (
            s.velocity_y()[:, sl]
            if vs_quiet
            else (s.velocity_y()[:, sl] - ref.velocity_y()[:, sl])
        )
        return float(np.sum((1.0 / 3.0) * dr**2 + du**2 + dv**2))

    e_inc = wave_energy(ref_inc, ref_inc, vs_quiet=True)
    energies = {k: wave_energy(s, ref_after) for k, s in solvers.items()}
    waveforms = {
        k: ((s.density()[yc, sl] - ref_after.density()[yc, sl]) / max(dr_inc_peak, 1e-12)).tolist()
        for k, s in solvers.items()
    }
    return {
        "x": list(range(meas_x0, meas_x1 + 1)),
        "e_inc": e_inc,
        "energies": energies,
        "energy_pct": {k: 100.0 * v / max(e_inc, 1e-30) for k, v in energies.items()},
        "amp_pct": {k: 100.0 * math.sqrt(v / max(e_inc, 1e-30)) for k, v in energies.items()},
        "nscbc_energy_ratio": energies["zouhe"] / max(energies["nscbc"], 1e-30),
        "conv_energy_ratio": energies["zouhe"] / max(energies["convective"], 1e-30),
        "waveforms": waveforms,
    }


def _measure_acoustic_3d(
    backend: str, nx: int = 80, nx_ref: int = 200, ny: int = 8, nz: int = 8
) -> dict[str, Any]:
    pulse_steps = 20
    meas_x0, meas_x1 = 32, nx - 2
    t_inc, t_refl = 105, 175

    def run_wave(dom_nx: int, outlet: OutletModel, target_t: int):
        cfg = SolverConfig(
            nx=dom_nx,
            ny=ny,
            nz=nz,
            nu=0.02,
            u_inlet=0.0,
            boundary=BoundaryCondition.ChannelFreeSlip,
            outlet=outlet,
            outlet_sigma=0.25,
        )
        s = create_solver(backend, cfg)
        mask = np.zeros((nz, ny, dom_nx), dtype=np.uint8)
        mask[:, :, 2] = 1
        wall_idx = np.flatnonzero(mask.ravel()).astype(np.uint64)
        s.set_obstacle_mask(mask)
        s.reset()
        zeros = np.zeros_like(wall_idx, dtype=np.float32)
        for t in range(pulse_steps):
            amp = float(0.025 * math.sin(math.pi * (t + 0.5) / pulse_steps) ** 2)
            s.set_wall_velocity_cells(
                wall_idx, np.full(wall_idx.shape, amp, dtype=np.float32), zeros, zeros
            )
            s.step(1)
        s.clear_wall_velocities()
        s.step(target_t - pulse_steps)
        return s

    ref_inc = run_wave(nx_ref, OutletModel.ZouHePressure, t_inc)
    ref_after = run_wave(nx_ref, OutletModel.ZouHePressure, t_refl)
    solvers = {
        "zouhe": run_wave(nx, OutletModel.ZouHePressure, t_refl),
        "convective": run_wave(nx, OutletModel.Convective, t_refl),
        "nscbc": run_wave(nx, OutletModel.NSCBC, t_refl),
    }
    sl = slice(meas_x0, meas_x1 + 1)

    def energy_3d(s, ref, vs_quiet: bool = False) -> float:
        dr = (
            (s.density()[:, :, sl] - 1.0)
            if vs_quiet
            else (s.density()[:, :, sl] - ref.density()[:, :, sl])
        )
        dux = (
            s.velocity_x()[:, :, sl]
            if vs_quiet
            else (s.velocity_x()[:, :, sl] - ref.velocity_x()[:, :, sl])
        )
        duy = (
            s.velocity_y()[:, :, sl]
            if vs_quiet
            else (s.velocity_y()[:, :, sl] - ref.velocity_y()[:, :, sl])
        )
        duz = (
            s.velocity_z()[:, :, sl]
            if vs_quiet
            else (s.velocity_z()[:, :, sl] - ref.velocity_z()[:, :, sl])
        )
        return float(np.sum((1.0 / 3.0) * dr**2 + dux**2 + duy**2 + duz**2))

    e_inc = energy_3d(ref_inc, ref_inc, vs_quiet=True)
    energies = {k: energy_3d(s, ref_after) for k, s in solvers.items()}
    return {
        "e_inc": e_inc,
        "energies": energies,
        "energy_pct": {k: 100.0 * v / max(e_inc, 1e-30) for k, v in energies.items()},
        "amp_pct": {k: 100.0 * math.sqrt(v / max(e_inc, 1e-30)) for k, v in energies.items()},
        "nscbc_energy_ratio": energies["zouhe"] / max(energies["nscbc"], 1e-30),
        "conv_energy_ratio": energies["zouhe"] / max(energies["convective"], 1e-30),
    }


def _measure_bluff_body_transient_3d(
    backend: str,
    grid: tuple[int, int, int] = (192, 64, 72),
    target_length: float = 64.0,
    stilt_diameter: float = 0.036,
    reynolds_l: float = 1000.0,
    total_steps: int = 4400,
    sample_every: int = 20,
) -> dict[str, Any]:
    nx, ny, nz = grid
    u_inlet = 0.06
    body_raw, stilts_raw = make_fastback_body_meshes(
        slant_deg=25.0, stilt_diameter=stilt_diameter
    )
    placement = place_mesh_in_tunnel(
        TriangleMesh.merge([body_raw, stilts_raw]),
        nx,
        ny,
        nz,
        target_length=target_length,
        x_front=0.18 * nx,
        ground_clearance=0.0,
    )
    body_m = placement.apply(body_raw)
    stilts_m = placement.apply(stilts_raw)
    combined_mesh = TriangleMesh.merge([body_m, stilts_m])
    mask = voxelize_assembly(
        [(body_m, 1), (stilts_m, 2)],
        nx,
        ny,
        nz,
        margin=2,
        allow_ground_touch=True,
    )
    cells, dirs, qs = mesh_curved_links(combined_mesh, mask)
    ref_area = float(combined_mesh.projected_area("x"))
    q_area = 0.5 * (u_inlet**2) * ref_area
    nu = (u_inlet * target_length) / reynolds_l

    # Measure open-ground base pressure offset in 1 step (same convention as STLShapeOptEnv).
    steps_axis = list(range(sample_every, total_steps + 1, sample_every))
    curves: dict[str, list[float]] = {}
    metrics: dict[str, dict[str, float]] = {}

    for key, outlet in (
        ("zouhe", OutletModel.ZouHePressure),
        ("convective", OutletModel.Convective),
        ("nscbc", OutletModel.NSCBC),
    ):
        cfg = SolverConfig(
            nx=nx,
            ny=ny,
            nz=nz,
            nu=nu,
            u_inlet=u_inlet,
            collision=CollisionModel.RR,
            boundary=BoundaryCondition.ChannelMovingGround,
            smagorinsky_cs=0.16,
            subgrid=SubgridModel.Smagorinsky,
            outlet=outlet,
            outlet_sigma=0.25,
            sponge_width=0,
            sponge_strength=0.0,
        )
        solver = create_solver(backend, cfg)
        solver.set_obstacle_mask(mask)
        solver.set_curved_boundary_links(cells, dirs, qs)
        solver.reset()

        cd_trace: list[float] = []
        for _ in steps_axis:
            st = solver.step_and_sample_forces(sample_every, sample_every, 2)
            cd_trace.append(float(st.fx_mean / q_area))
        arr = np.asarray(cd_trace, dtype=np.float64)
        curves[key] = cd_trace

        # Rolling average over 1 transverse acoustic cycle (~2*ny/c_s) isolates longitudinal wave.
        ma_win = max(1, min(len(arr) // 3, round((2.0 * math.sqrt(3.0) * ny) / sample_every)))
        kernel = np.ones(ma_win, dtype=np.float64) / float(ma_win)
        arr_ma = np.convolve(arr, kernel, mode="valid")
        tail_idx = len(arr_ma) // 2
        tail_ma = arr_ma[tail_idx:]
        tail_raw = arr[len(arr) // 2 :]
        metrics[key] = {
            "tail_mean": float(np.mean(tail_ma)),
            "tail_std_raw": float(np.std(tail_raw)),
            "tail_std": float(np.std(tail_ma)),
            "tail_ptp": float(np.ptp(tail_ma)),
            "ma_window_steps": float(ma_win * sample_every),
            "diverged": float(solver.is_diverged()),
        }

    ma_win = max(1, min(len(steps_axis) // 3, round((2.0 * math.sqrt(3.0) * ny) / sample_every)))
    kernel = np.ones(ma_win, dtype=np.float64) / float(ma_win)
    ma_steps = steps_axis[ma_win - 1 :]
    curves_ma: dict[str, list[float]] = {}
    cd_ref = metrics["nscbc"]["tail_mean"]
    for key in curves:
        arr_ma = np.convolve(np.asarray(curves[key], dtype=np.float64), kernel, mode="valid")
        curves_ma[key] = arr_ma.tolist()
        outside = np.where(np.abs(arr_ma - cd_ref) > 0.05 * abs(cd_ref))[0]
        if outside.size == 0:
            settle_step = ma_steps[0]
        elif int(outside[-1]) + 1 < len(ma_steps):
            settle_step = ma_steps[int(outside[-1]) + 1]
        else:
            settle_step = ma_steps[-1]
        metrics[key]["settle_step_5pct"] = float(settle_step)

    return {
        "grid": list(grid),
        "reynolds_l": reynolds_l,
        "t_acoustic": float(4.0 * math.sqrt(3.0) * nx),
        "ma_window_steps": int(ma_win * sample_every),
        "steps": steps_axis,
        "ma_steps": ma_steps,
        "curves": curves,
        "curves_ma": curves_ma,
        "metrics": metrics,
        "std_reduction_x": metrics["zouhe"]["tail_std"]
        / max(metrics["nscbc"]["tail_std"], 1e-12),
        "ptp_reduction_x": metrics["zouhe"]["tail_ptp"]
        / max(metrics["nscbc"]["tail_ptp"], 1e-12),
    }


def _measure_poiseuille_vreman(
    backend: str, nx: int = 140, ny: int = 12, steps: int = 6000
) -> dict[str, Any]:
    nu = 0.0045
    u_inlet = 0.03

    def run_case(cs: float, subgrid: SubgridModel):
        cfg = SolverConfig(
            nx=nx,
            ny=ny,
            nu=nu,
            u_inlet=u_inlet,
            collision=CollisionModel.TRT,
            trt_magic=3.0 / 16.0,
            boundary=BoundaryCondition.ChannelNoSlip,
            outlet=OutletModel.NSCBC,
            smagorinsky_cs=cs,
            subgrid=subgrid,
        )
        s = create_solver(backend, cfg)
        s.step(steps)
        return s

    s_lam = run_case(0.0, SubgridModel.Smagorinsky)
    s_smag = run_case(0.18, SubgridModel.Smagorinsky)
    s_vrem = run_case(0.18, SubgridModel.Vreman)

    x_probe = nx - 16
    x1, x2 = nx - 40, nx - 12
    h = float(ny)
    eta = (np.arange(ny, dtype=np.float64) + 0.5) / h
    disc_norm = (1.0 / 6.0) + 1.0 / (12.0 * h * h)
    shape = eta * (1.0 - eta) / disc_norm

    out: dict[str, Any] = {"eta": eta.tolist(), "cases": {}}
    for name, s in (("laminar", s_lam), ("vreman", s_vrem), ("smagorinsky", s_smag)):
        ux_prof = s.velocity_x()[:, x_probe].astype(np.float64)
        u_bar = float(np.mean(ux_prof))
        u_ana = u_bar * shape
        u_max = float(np.max(u_ana))
        rel_err_pct = (100.0 * np.abs(ux_prof - u_ana) / max(u_max, 1e-12)).tolist()
        r1 = float(np.mean(s.density()[:, x1]))
        r2 = float(np.mean(s.density()[:, x2]))
        dp_dx = (1.0 / 3.0) * (r1 - r2) / float(x2 - x1)
        nu_app = dp_dx * h * h / (12.0 * 0.5 * (r1 + r2) * u_bar)
        out["cases"][name] = {
            "ux": ux_prof.tolist(),
            "rel_err_pct": rel_err_pct,
            "max_rel_err_pct": float(np.max(rel_err_pct)),
            "l2_rel_err_pct": float(
                100.0 * np.linalg.norm(ux_prof - u_ana) / np.linalg.norm(u_ana)
            ),
            "nu_app_ratio": float(nu_app / nu),
        }
    return out


def _measure_high_re_and_mlups(
    backend: str,
    grid_2d: tuple[int, int] = (512, 256),
    grid_3d: tuple[int, int, int] = (128, 64, 64),
    grid_batched: tuple[int, int, int] = (320, 128, 16),
    warmup: int = 200,
    timed: int = 600,
    stab_steps_2d: int = 1200,
    stab_steps_3d: int = 500,
) -> dict[str, Any]:
    def bench_single(cfg: SolverConfig, mask: np.ndarray, n_timed: int) -> float:
        s = create_solver(backend, cfg)
        s.set_obstacle_mask(mask)
        s.reset()
        s.step(warmup)
        _ = s.compute_forces()
        samples: list[float] = []
        cells = cfg.nx * cfg.ny * cfg.nz
        for _ in range(3):
            t0 = time.perf_counter()
            s.step(n_timed)
            _ = s.compute_forces()
            dt = time.perf_counter() - t0
            samples.append((cells * n_timed) / (max(dt, 1e-9) * 1e6))
        return float(np.median(samples))

    def bench_batched(
        cfg: SolverConfig, mask: np.ndarray, batch_size: int, n_timed: int
    ) -> float:
        s = create_batched_solver(backend, cfg, batch_size)
        s.set_obstacle_mask_all(mask)
        s.reset_all()
        s.step(warmup)
        _ = s.compute_forces()
        samples: list[float] = []
        cells = cfg.nx * cfg.ny * batch_size
        for _ in range(3):
            t0 = time.perf_counter()
            s.step(n_timed)
            _ = s.compute_forces()
            dt = time.perf_counter() - t0
            samples.append((cells * n_timed) / (max(dt, 1e-9) * 1e6))
        return float(np.median(samples))

    # 3D throughput configs (pre-warm GPU boost clocks before first timed config)
    nx3, ny3, nz3 = grid_3d
    mask3 = sphere_mask(nx3, ny3, nz3, 0.30 * nx3, 0.5 * (ny3 - 1), 0.5 * (nz3 - 1), ny3 * 0.18)
    _ = bench_single(
        SolverConfig(nx=nx3, ny=ny3, nz=nz3, nu=0.012, u_inlet=0.06), mask3, min(timed, 120)
    )
    configs_3d = [
        (
            "TRT (default)",
            CollisionModel.TRT,
            SubgridModel.Smagorinsky,
            0.0,
            OutletModel.ZouHePressure,
        ),
        (
            "RR + Smag",
            CollisionModel.RR,
            SubgridModel.Smagorinsky,
            0.16,
            OutletModel.ZouHePressure,
        ),
        ("RR + Smag + NSCBC", CollisionModel.RR, SubgridModel.Smagorinsky, 0.16, OutletModel.NSCBC),
        ("RR + Vreman + NSCBC", CollisionModel.RR, SubgridModel.Vreman, 0.16, OutletModel.NSCBC),
        ("HRR + Vreman + NSCBC", CollisionModel.HRR, SubgridModel.Vreman, 0.16, OutletModel.NSCBC),
    ]
    mlups_3d: dict[str, float] = {}
    for label, cm, sg, cs, om in configs_3d:
        cfg = SolverConfig(
            nx=nx3,
            ny=ny3,
            nz=nz3,
            nu=0.012,
            u_inlet=0.06,
            collision=cm,
            subgrid=sg,
            smagorinsky_cs=cs,
            hrr_sigma=0.98,
            outlet=om,
        )
        mlups_3d[label] = bench_single(cfg, mask3, timed)

    # 2D single throughput configs (longer step count when running full GPU benchmarks)
    nx2, ny2 = grid_2d
    mask2 = cylinder_mask(nx2, ny2, 0.25 * nx2, 0.5 * (ny2 - 1), ny2 * 0.12)
    n_timed_2d = max(timed, 800) if timed >= 100 else timed
    mlups_2d: dict[str, float] = {}
    for label, cm, sg, cs, om in configs_3d:
        cfg = SolverConfig(
            nx=nx2,
            ny=ny2,
            nu=0.012,
            u_inlet=0.06,
            collision=cm,
            subgrid=sg,
            smagorinsky_cs=cs,
            hrr_sigma=0.98,
            outlet=om,
        )
        mlups_2d[label] = bench_single(cfg, mask2, n_timed_2d)

    # 2D batched throughput configs
    nxb, nyb, bsz = grid_batched
    maskb = cylinder_mask(nxb, nyb, 0.25 * nxb, 0.5 * (nyb - 1), nyb * 0.14)
    mlups_batched: dict[str, float] = {}
    for label, cm, sg, cs, om in configs_3d[1:]:
        cfg = SolverConfig(
            nx=nxb,
            ny=nyb,
            nu=0.012,
            u_inlet=0.06,
            collision=cm,
            subgrid=sg,
            smagorinsky_cs=cs,
            hrr_sigma=0.98,
            outlet=om,
        )
        mlups_batched[label] = bench_batched(cfg, maskb, bsz, timed)

    # High-Re stability matrix: 2D cylinder (Re=5000) & 3D sphere (Re=2000)
    stab_2d_nx, stab_2d_ny, stab_2d_d = 192, 96, 16.0
    stab_mask2 = cylinder_mask(
        stab_2d_nx, stab_2d_ny, 48.0, 0.5 * (stab_2d_ny - 1), 0.5 * stab_2d_d
    )
    stab_3d_nx, stab_3d_ny, stab_3d_nz, stab_3d_d = 80, 40, 40, 10.0
    stab_mask3 = sphere_mask(
        stab_3d_nx,
        stab_3d_ny,
        stab_3d_nz,
        24.0,
        0.5 * (stab_3d_ny - 1),
        0.5 * (stab_3d_nz - 1),
        0.5 * stab_3d_d,
    )
    stab_cases = [
        ("TRT (no LES)", CollisionModel.TRT, SubgridModel.Smagorinsky, 0.0, 0.98),
        ("RR + Smag", CollisionModel.RR, SubgridModel.Smagorinsky, 0.16, 0.98),
        ("RR + Vreman", CollisionModel.RR, SubgridModel.Vreman, 0.16, 0.98),
        ("HRR + Vreman", CollisionModel.HRR, SubgridModel.Vreman, 0.16, 0.98),
    ]
    stability_2d: dict[str, dict[str, Any]] = {}
    stability_3d: dict[str, dict[str, Any]] = {}
    for name, cm, sg, cs, hsig in stab_cases:
        c2 = SolverConfig(
            nx=stab_2d_nx,
            ny=stab_2d_ny,
            u_inlet=0.08,
            nu=(0.08 * stab_2d_d) / 5000.0,
            collision=cm,
            subgrid=sg,
            smagorinsky_cs=cs,
            hrr_sigma=hsig,
            outlet=OutletModel.NSCBC,
        )
        s2 = create_solver(backend, c2)
        s2.set_obstacle_mask(stab_mask2)
        s2.reset()
        win2 = max(1, min(200, stab_steps_2d // 3))
        st2 = s2.step_and_sample_forces(stab_steps_2d, win2, min(5, win2))
        stability_2d[name] = {
            "stable": not s2.is_diverged(),
            "steps": int(s2.step_count()),
            "fx_mean": float(st2.fx_mean) if not s2.is_diverged() else float("nan"),
        }

        c3 = SolverConfig(
            nx=stab_3d_nx,
            ny=stab_3d_ny,
            nz=stab_3d_nz,
            u_inlet=0.08,
            nu=(0.08 * stab_3d_d) / 2000.0,
            collision=cm,
            subgrid=sg,
            smagorinsky_cs=cs,
            hrr_sigma=hsig,
            outlet=OutletModel.NSCBC,
        )
        s3 = create_solver(backend, c3)
        s3.set_obstacle_mask(stab_mask3)
        s3.reset()
        win3 = max(1, min(100, stab_steps_3d // 3))
        st3 = s3.step_and_sample_forces(stab_steps_3d, win3, min(5, win3))
        stability_3d[name] = {
            "stable": not s3.is_diverged(),
            "steps": int(s3.step_count()),
            "fx_mean": float(st3.fx_mean) if not s3.is_diverged() else float("nan"),
        }

    return {
        "grid_2d": list(grid_2d),
        "grid_3d": list(grid_3d),
        "grid_batched": list(grid_batched),
        "mlups_2d": mlups_2d,
        "mlups_3d": mlups_3d,
        "mlups_batched": mlups_batched,
        "stability_2d_re5000": stability_2d,
        "stability_3d_re2000": stability_3d,
    }


def _plot_figure(summary: dict[str, Any], fig_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.4,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )

    fig = plt.figure(figsize=(17.6, 5.75), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    outer = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.0, 1.08, 1.02],
        wspace=0.34,
        left=0.046,
        right=0.988,
        top=0.87,
        bottom=0.11,
    )

    c_zouhe = "#d95f02"
    c_conv = "#7570b3"
    c_nscbc = "#1b7837"
    c_hrr = "#2166ac"

    # Panel (a): Acoustic pulse reflection (top: 2D waveform, bottom: 2D & 3D energy log bars)
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0], height_ratios=[1.35, 1.0], hspace=0.40
    )
    ax_aw = fig.add_subplot(gs_a[0])
    ax_ab = fig.add_subplot(gs_a[1])

    a2 = summary["acoustic_2d"]
    a3 = summary["acoustic_3d"]
    xs = np.asarray(a2["x"], dtype=np.float64)
    ax_aw.axhline(0.0, color="#888888", lw=0.9, ls=":")
    ax_aw.plot(xs, a2["waveforms"]["zouhe"], "--", color=c_zouhe, lw=1.8, label="Zou-He Pressure")
    ax_aw.plot(xs, a2["waveforms"]["convective"], "-.", color=c_conv, lw=1.8, label="Convective")
    ax_aw.plot(
        xs, a2["waveforms"]["nscbc"], "-", color=c_nscbc, lw=2.2, label=r"NSCBC ($\sigma=0.25$)"
    )
    ax_aw.set_xlim(xs[0], xs[-1])
    ax_aw.set_xlabel("Channel x (east outlet at x = 95)")
    ax_aw.set_ylabel(r"Reflected $\Delta\rho / \Delta\rho_{\mathrm{inc}}$")
    ax_aw.set_title("(a) 2D & 3D Acoustic Pulse Reflection", fontweight="bold")
    ax_aw.grid(True, ls=":", alpha=0.45)
    ax_aw.legend(loc="lower left", frameon=True, framealpha=0.94, ncol=1)

    labels_o = ["Zou-He", "Convective", "NSCBC"]
    keys_o = ["zouhe", "convective", "nscbc"]
    x_pos = np.arange(len(labels_o))
    w_bar = 0.34
    e2_vals = [a2["energy_pct"][k] for k in keys_o]
    e3_vals = [a3["energy_pct"][k] for k in keys_o]
    bars2 = ax_ab.bar(x_pos - w_bar / 2, e2_vals, w_bar, color="#2b83ba", label="2D D2Q9")
    bars3 = ax_ab.bar(
        x_pos + w_bar / 2, e3_vals, w_bar, color="#1b7837", alpha=0.85, label="3D D3Q19"
    )
    ax_ab.set_yscale("log")
    ax_ab.set_ylim(0.15, 260.0)
    ax_ab.set_xticks(x_pos, labels_o)
    ax_ab.set_ylabel(r"Reflected Energy $E_r / E_i$ (%)")
    ax_ab.grid(True, which="both", axis="y", ls=":", alpha=0.45)
    ax_ab.legend(loc="upper right", frameon=True, framealpha=0.94)
    for bar, val in zip(bars2, e2_vals, strict=True):
        ax_ab.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.18,
            f"{val:.2f}%" if val < 1.0 else f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )
    for bar, val in zip(bars3, e3_vals, strict=True):
        ax_ab.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.18,
            f"{val:.2f}%" if val < 1.0 else f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )
    ax_ab.text(
        0.98,
        0.58,
        (
            f"NSCBC vs. Zou-He:\n"
            f"2D: {a2['nscbc_energy_ratio']:.0f}x lower E\n"
            f"3D: {a3['nscbc_energy_ratio']:.0f}x lower E"
        ),
        transform=ax_ab.transAxes,
        ha="right",
        va="center",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f3f9f4", "edgecolor": "#8bc49a"},
    )

    # ---- Panel (b): 3D Fastback Bluff-Body Cd(t) Transient Convergence ----
    ax_b = fig.add_subplot(outer[1])
    bb = summary["bluff_3d"]
    t_raw = np.asarray(bb["steps"], dtype=np.float64)
    t_ma = np.asarray(bb["ma_steps"], dtype=np.float64)
    t_cut = max(float(t_ma[0]), 0.10 * float(t_raw[-1]))
    s_raw = int(np.searchsorted(t_raw, t_cut))
    s_ma = int(np.searchsorted(t_ma, t_cut))

    cd_z_raw = np.asarray(bb["curves"]["zouhe"][s_raw:], dtype=np.float64)
    cd_n_raw = np.asarray(bb["curves"]["nscbc"][s_raw:], dtype=np.float64)
    cd_z = np.asarray(bb["curves_ma"]["zouhe"][s_ma:], dtype=np.float64)
    cd_c = np.asarray(bb["curves_ma"]["convective"][s_ma:], dtype=np.float64)
    cd_n = np.asarray(bb["curves_ma"]["nscbc"][s_ma:], dtype=np.float64)
    ts_ma = t_ma[s_ma:]

    # Light background raw traces + bold longitudinal envelope (1 transverse cycle boxcar).
    ax_b.plot(t_raw[s_raw:], cd_z_raw, color=c_zouhe, lw=0.65, alpha=0.14)
    ax_b.plot(t_raw[s_raw:], cd_n_raw, color=c_nscbc, lw=0.65, alpha=0.14)
    ax_b.plot(
        ts_ma,
        cd_z,
        "--",
        color=c_zouhe,
        lw=2.0,
        label=f"Zou-He (tail std={bb['metrics']['zouhe']['tail_std']:.3f})",
    )
    ax_b.plot(
        ts_ma,
        cd_c,
        "-.",
        color=c_conv,
        lw=1.9,
        label=f"Convective (tail std={bb['metrics']['convective']['tail_std']:.3f})",
    )
    ax_b.plot(
        ts_ma,
        cd_n,
        "-",
        color=c_nscbc,
        lw=2.4,
        label=f"NSCBC (tail std={bb['metrics']['nscbc']['tail_std']:.3f})",
    )
    cd_ref = bb["metrics"]["nscbc"]["tail_mean"]
    ax_b.axhspan(cd_ref * 0.95, cd_ref * 1.05, color=c_nscbc, alpha=0.10, label=r"$\pm 5\%$ band")
    y_lo = min(float(cd_z.min()), float(cd_c.min()), float(cd_n.min()))
    y_hi = max(float(cd_z.max()), float(cd_c.max()), float(cd_n.max()))
    span = max(0.10, y_hi - y_lo)
    ax_b.set_ylim(y_lo - 0.48 * span, y_hi + 0.34 * span)
    ax_b.set_xlim(ts_ma[0], ts_ma[-1])
    ax_b.set_xlabel(f"LBM Time Steps (Zero Sponge; {bb['ma_window_steps']}-step Envelope)")
    ax_b.set_ylabel(r"3D Fastback Drag Coefficient $C_d(t)$")
    g_bb = "x".join(str(v) for v in bb["grid"])
    ax_b.set_title(
        f"(b) 3D Bluff-Body Convergence ({g_bb}, Re={bb['reynolds_l']:.0f})", fontweight="bold"
    )
    ax_b.grid(True, ls=":", alpha=0.45)
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.94)
    z_set = bb["metrics"]["zouhe"]["settle_step_5pct"]
    n_set = bb["metrics"]["nscbc"]["settle_step_5pct"]
    z_lbl = f">{z_set:.0f}" if z_set >= ts_ma[-1] else f"{z_set:.0f}"
    ax_b.text(
        0.03,
        0.04,
        (
            f"Longitudinal acoustic period T_ac = {bb['t_acoustic']:.0f} steps\n"
            f"NSCBC tail-std: {bb['std_reduction_x']:.1f}x lower "
            f"(ptp {bb['ptp_reduction_x']:.1f}x lower)\n"
            f"+/-5% band settling: Zou-He {z_lbl} vs. NSCBC {n_set:.0f} steps"
        ),
        transform=ax_b.transAxes,
        va="bottom",
        ha="left",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.36", "facecolor": "#f4f7fb", "edgecolor": "#9eb3c8"},
    )

    # Panel (c): Top = Poiseuille Vreman vs Smagorinsky; Bottom = CUDA MLUPS & High-Re
    gs_c = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[2], height_ratios=[1.05, 1.15], hspace=0.52
    )
    ax_cp = fig.add_subplot(gs_c[0])
    ax_cm = fig.add_subplot(gs_c[1])

    pois = summary["poiseuille_2d"]
    eta = np.asarray(pois["eta"], dtype=np.float64)
    ax_cp.plot(
        eta,
        pois["cases"]["smagorinsky"]["rel_err_pct"],
        "s--",
        color=c_zouhe,
        lw=1.8,
        ms=4.5,
        label=f"Smagorinsky Cs=0.18 (nu_app/nu={pois['cases']['smagorinsky']['nu_app_ratio']:.3f})",
    )
    ax_cp.plot(
        eta,
        pois["cases"]["laminar"]["rel_err_pct"],
        ":",
        color="#444444",
        lw=1.8,
        label=f"Laminar Cs=0.00 (nu_app/nu={pois['cases']['laminar']['nu_app_ratio']:.3f})",
    )
    ax_cp.plot(
        eta,
        pois["cases"]["vreman"]["rel_err_pct"],
        "o-",
        color=c_nscbc,
        lw=2.0,
        ms=4.2,
        label=f"Vreman Cs=0.18 (nu_app/nu={pois['cases']['vreman']['nu_app_ratio']:.3f})",
    )
    ax_cp.set_xlim(0.0, 1.0)
    max_err = max(pois["cases"]["smagorinsky"]["max_rel_err_pct"], 0.1)
    ax_cp.set_ylim(-0.05 * max_err, max_err * 1.72)
    ax_cp.set_xlabel(r"Channel Height $\eta = y / H$")
    ax_cp.set_ylabel(r"$|u - u_{\mathrm{exact}}| / u_{\max}$ (%)")
    ax_cp.set_title("(c) Vreman Zero Wall Viscosity & 3D Throughput", fontweight="bold")
    ax_cp.grid(True, ls=":", alpha=0.45)
    ax_cp.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=7.3)

    perf = summary["perf"]
    m3 = perf["mlups_3d"]
    short_names = [
        "TRT\n(default)",
        "RR+Smag",
        "RR+Smag\n+NSCBC",
        "RR+Vreman\n+NSCBC",
        "HRR+Vreman\n+NSCBC",
    ]
    full_keys = list(m3.keys())
    vals_3d = [m3[k] for k in full_keys]
    y_pos = np.arange(len(short_names))
    colors = ["#636363", "#7570b3", c_nscbc, "#2b83ba", c_hrr]
    bars_m = ax_cm.barh(y_pos, vals_3d, height=0.64, color=colors)
    ax_cm.set_yticks(y_pos, short_names, fontsize=7.6)
    ax_cm.invert_yaxis()
    ax_cm.set_xlim(0.0, max(vals_3d) * 1.28)
    g3_str = "x".join(str(v) for v in perf["grid_3d"])
    s2 = perf["stability_2d_re5000"]
    s3 = perf["stability_3d_re2000"]
    trt_ok = "FAIL" if not (s2["TRT (no LES)"]["stable"] and s3["TRT (no LES)"]["stable"]) else "OK"
    hrr_ok = "PASS" if (s2["HRR + Vreman"]["stable"] and s3["HRR + Vreman"]["stable"]) else "FAIL"
    ax_cm.set_title(
        f"High-Re (2D 5k / 3D 2k): TRT={trt_ok}, HRR+Vreman={hrr_ok}",
        fontsize=8.6,
        pad=4.0,
    )
    ax_cm.set_xlabel(f"{summary['backend'].upper()} 3D {g3_str} Throughput (MLUPS, 0-byte spill)")
    ax_cm.grid(True, axis="x", ls=":", alpha=0.45)
    for bar, v in zip(bars_m, vals_3d, strict=True):
        ax_cm.text(
            v + max(vals_3d) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{v:,.0f}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
        )

    fig.suptitle(
        "aero-rl v0.9a — Non-Reflecting NSCBC/Convective Outlets, "
        "Zero-Wall-Viscosity Vreman SGS & HRR Collision",
        fontsize=12.6,
        fontweight="bold",
        y=0.96,
    )
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path


def run_benchmark(
    *,
    backend: str = "auto",
    bluff_grid: tuple[int, int, int] = (192, 64, 72),
    bluff_length: float = 64.0,
    bluff_stilt_diameter: float = 0.036,
    bluff_reynolds: float = 1000.0,
    bluff_steps: int = 4400,
    bluff_stride: int = 20,
    pois_nx: int = 140,
    pois_ny: int = 12,
    pois_steps: int = 6000,
    perf_grid_2d: tuple[int, int] = (512, 256),
    perf_grid_3d: tuple[int, int, int] = (128, 64, 64),
    perf_grid_batched: tuple[int, int, int] = (320, 128, 16),
    perf_warmup: int = 200,
    perf_timed: int = 600,
    stab_steps_2d: int = 1200,
    stab_steps_3d: int = 500,
    out_dir: Path | None = Path("outputs/numerics_v09a"),
    fig_path: Path = Path("docs/assets/cfd_numerics_v09a.png"),
) -> tuple[dict[str, Any], Path]:
    resolved = (
        ("cuda" if "cuda" in available_backends() else "cpu") if backend == "auto" else backend
    )
    print(f"=== aero-rl v0.9a CFD Numerics Benchmark ({resolved.upper()}) ===")

    a2 = _measure_acoustic_2d(resolved)
    a3 = _measure_acoustic_3d(resolved)
    print(
        f"[Acoustic 2D] ZouHe={a2['energy_pct']['zouhe']:.2f}% | "
        f"Conv={a2['energy_pct']['convective']:.2f}% ({a2['conv_energy_ratio']:.1f}x) | "
        f"NSCBC={a2['energy_pct']['nscbc']:.3f}% ({a2['nscbc_energy_ratio']:.1f}x, "
        f"amp={a2['amp_pct']['nscbc']:.2f}%)"
    )
    print(
        f"[Acoustic 3D] ZouHe={a3['energy_pct']['zouhe']:.2f}% | "
        f"Conv={a3['energy_pct']['convective']:.2f}% ({a3['conv_energy_ratio']:.1f}x) | "
        f"NSCBC={a3['energy_pct']['nscbc']:.3f}% ({a3['nscbc_energy_ratio']:.1f}x, "
        f"amp={a3['amp_pct']['nscbc']:.2f}%)"
    )

    bb = _measure_bluff_body_transient_3d(
        resolved,
        grid=bluff_grid,
        target_length=bluff_length,
        stilt_diameter=bluff_stilt_diameter,
        reynolds_l=bluff_reynolds,
        total_steps=bluff_steps,
        sample_every=bluff_stride,
    )
    print(
        f"[3D Fastback {bluff_grid}] tail std: ZouHe={bb['metrics']['zouhe']['tail_std']:.5f}, "
        f"Conv={bb['metrics']['convective']['tail_std']:.5f}, "
        f"NSCBC={bb['metrics']['nscbc']['tail_std']:.5f} "
        f"({bb['std_reduction_x']:.1f}x lower std, {bb['ptp_reduction_x']:.1f}x lower ptp)"
    )

    pois = _measure_poiseuille_vreman(resolved, nx=pois_nx, ny=pois_ny, steps=pois_steps)
    pc = pois["cases"]
    print(
        f"[2D Poiseuille Cs=0.18] max_err%: Lam={pc['laminar']['max_rel_err_pct']:.3f}%, "
        f"Vreman={pc['vreman']['max_rel_err_pct']:.3f}%, "
        f"Smag={pc['smagorinsky']['max_rel_err_pct']:.3f}% | "
        f"nu_app/nu: Lam={pc['laminar']['nu_app_ratio']:.4f}, "
        f"Vreman={pc['vreman']['nu_app_ratio']:.4f}, "
        f"Smag={pc['smagorinsky']['nu_app_ratio']:.4f}"
    )

    perf = _measure_high_re_and_mlups(
        resolved,
        grid_2d=perf_grid_2d,
        grid_3d=perf_grid_3d,
        grid_batched=perf_grid_batched,
        warmup=perf_warmup,
        timed=perf_timed,
        stab_steps_2d=stab_steps_2d,
        stab_steps_3d=stab_steps_3d,
    )
    print("[Throughput 3D MLUPS]", {k: round(v, 1) for k, v in perf["mlups_3d"].items()})
    print("[Throughput 2D MLUPS]", {k: round(v, 1) for k, v in perf["mlups_2d"].items()})
    print(
        "[Throughput 2D Batched MLUPS]", {k: round(v, 1) for k, v in perf["mlups_batched"].items()}
    )
    print("[High-Re 2D Re=5000]", perf["stability_2d_re5000"])
    print("[High-Re 3D Re=2000]", perf["stability_3d_re2000"])

    summary: dict[str, Any] = {
        "backend": resolved,
        "acoustic_2d": a2,
        "acoustic_3d": a3,
        "bluff_3d": bb,
        "poiseuille_2d": pois,
        "perf": perf,
    }
    saved = _plot_figure(summary, fig_path)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved figure: {saved} ({saved.stat().st_size / 1024:.1f} KB)")
    return summary, saved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark v0.9a CFD numerics and export figure.")
    p.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--fig-path", type=Path, default=Path("docs/assets/cfd_numerics_v09a.png"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/numerics_v09a"))
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_benchmark(backend=a.backend, out_dir=a.out_dir, fig_path=a.fig_path)
