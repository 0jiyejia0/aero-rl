"""Unit and physics tests for v0.9a CFD numerics: NSCBC/Convective outlets, Vreman SGS, and HRR."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import aero_rl
from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    OutletModel,
    SolverConfig,
    STLShapeOptEnv,
    SubgridModel,
    available_backends,
    create_batched_solver,
    create_solver,
    cylinder_curved_links,
    cylinder_mask,
    sphere_curved_links,
    sphere_mask,
)


def test_v09a_enums_defaults_and_validation() -> None:
    assert aero_rl.__version__ == "0.9.0"

    cfg = SolverConfig()
    assert cfg.collision == CollisionModel.TRT
    assert cfg.outlet == OutletModel.ZouHePressure
    assert cfg.outlet_sigma == pytest.approx(0.25)
    assert cfg.subgrid == SubgridModel.Smagorinsky
    assert cfg.hrr_sigma == pytest.approx(0.98)
    assert "outlet_sigma=" in repr(cfg)
    assert "hrr_sigma=" in repr(cfg)

    cfg2 = SolverConfig(
        nx=32,
        ny=16,
        collision=CollisionModel.HRR,
        outlet=OutletModel.NSCBC,
        outlet_sigma=0.35,
        subgrid=SubgridModel.Vreman,
        hrr_sigma=0.95,
        smagorinsky_cs=0.16,
    )
    assert cfg2.collision == CollisionModel.HRR
    assert cfg2.outlet == OutletModel.NSCBC
    assert cfg2.outlet_sigma == pytest.approx(0.35)
    assert cfg2.subgrid == SubgridModel.Vreman
    assert cfg2.hrr_sigma == pytest.approx(0.95)

    for bad_sigma in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="outlet_sigma"):
            create_solver("cpu", SolverConfig(outlet_sigma=bad_sigma))

    for bad_hrr in (-0.05, 1.05, float("nan")):
        with pytest.raises(ValueError, match="hrr_sigma"):
            create_solver("cpu", SolverConfig(hrr_sigma=bad_hrr))


@pytest.mark.parametrize("backend", available_backends())
@pytest.mark.parametrize("outlet", [OutletModel.NSCBC, OutletModel.Convective])
def test_2d_and_3d_hrr_vreman_bouzidi_fusion(backend: str, outlet: OutletModel) -> None:
    # 2D cylinder with Bouzidi + HRR + Vreman + custom east outlet
    cfg2 = SolverConfig(
        nx=40,
        ny=22,
        nu=0.015,
        u_inlet=0.06,
        collision=CollisionModel.HRR,
        smagorinsky_cs=0.16,
        subgrid=SubgridModel.Vreman,
        hrr_sigma=0.97,
        outlet=outlet,
        outlet_sigma=0.25,
    )
    mask2 = cylinder_mask(cfg2.nx, cfg2.ny, cx=12.0, cy=10.5, radius=3.2)
    cells2, dirs2, qs2 = cylinder_curved_links(mask2, cx=12.0, cy=10.5, radius=3.2)

    s2_one = create_solver(backend, cfg2)
    s2_bat = create_solver(backend, cfg2)
    for s in (s2_one, s2_bat):
        s.set_obstacle_mask(mask2)
        s.set_curved_boundary_links(cells2, dirs2, qs2)
        s.reset()

    for _ in range(18):
        s2_one.step(1)
    stats2 = s2_bat.step_and_sample_forces(18, 6, 2)
    assert not s2_bat.is_diverged() and not stats2.diverged
    assert stats2.fx_mean > 0.0
    np.testing.assert_allclose(s2_one.density(), s2_bat.density(), atol=1e-6)
    np.testing.assert_allclose(s2_one.velocity_x(), s2_bat.velocity_x(), atol=1e-6)
    np.testing.assert_allclose(s2_one.velocity_y(), s2_bat.velocity_y(), atol=1e-6)

    # 3D sphere with Bouzidi + HRR + Vreman + custom east outlet
    cfg3 = SolverConfig(
        nx=26,
        ny=14,
        nz=14,
        nu=0.02,
        u_inlet=0.06,
        collision=CollisionModel.HRR,
        smagorinsky_cs=0.16,
        subgrid=SubgridModel.Vreman,
        hrr_sigma=0.97,
        boundary=BoundaryCondition.ChannelMovingGround,
        outlet=outlet,
        outlet_sigma=0.25,
    )
    mask3 = sphere_mask(cfg3.nx, cfg3.ny, cfg3.nz, cx=8.0, cy=6.5, cz=6.5, radius=2.4)
    cells3, dirs3, qs3 = sphere_curved_links(mask3, cx=8.0, cy=6.5, cz=6.5, radius=2.4)

    s3_one = create_solver(backend, cfg3)
    s3_bat = create_solver(backend, cfg3)
    for s in (s3_one, s3_bat):
        s.set_obstacle_mask(mask3)
        s.set_curved_boundary_links(cells3, dirs3, qs3)
        s.reset()

    for _ in range(12):
        s3_one.step(1)
    stats3 = s3_bat.step_and_sample_forces(12, 4, 2)
    assert not s3_bat.is_diverged() and not stats3.diverged
    assert stats3.fx_mean > 0.0
    np.testing.assert_allclose(s3_one.density(), s3_bat.density(), atol=1e-6)
    np.testing.assert_allclose(s3_one.velocity_x(), s3_bat.velocity_x(), atol=1e-6)
    np.testing.assert_allclose(s3_one.velocity_z(), s3_bat.velocity_z(), atol=1e-6)


@pytest.mark.parametrize("backend", available_backends())
def test_acoustic_pulse_suppression_2d(backend: str) -> None:
    nx, nx_ref, ny = 96, 256, 10
    pulse_steps, meas_x0, meas_x1 = 24, 40, nx - 2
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
        solver = create_solver(backend, cfg)
        mask = np.zeros((ny, dom_nx), dtype=np.uint8)
        mask[:, 2] = 1
        wall_idx = np.flatnonzero(mask.ravel()).astype(np.uint64)
        solver.set_obstacle_mask(mask)
        solver.reset()
        uy_zero = np.zeros_like(wall_idx, dtype=np.float32)
        for t in range(pulse_steps):
            amp = float(0.025 * math.sin(math.pi * (t + 0.5) / pulse_steps) ** 2)
            ux_wall = np.full(wall_idx.shape, amp, dtype=np.float32)
            solver.set_wall_velocity_cells(wall_idx, ux_wall, uy_zero)
            solver.step(1)
        solver.clear_wall_velocities()
        solver.step(target_t - pulse_steps)
        return solver

    ref_inc = run_wave(nx_ref, OutletModel.ZouHePressure, t_inc)
    ref_after = run_wave(nx_ref, OutletModel.ZouHePressure, t_refl)
    s_zouhe = run_wave(nx, OutletModel.ZouHePressure, t_refl)
    s_conv = run_wave(nx, OutletModel.Convective, t_refl)
    s_nscbc = run_wave(nx, OutletModel.NSCBC, t_refl)

    sl = slice(meas_x0, meas_x1 + 1)

    def energy(s, ref, vs_quiet: bool = False) -> float:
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

    e_inc = energy(ref_inc, ref_inc, vs_quiet=True)
    e_zouhe = energy(s_zouhe, ref_after)
    e_conv = energy(s_conv, ref_after)
    e_nscbc = energy(s_nscbc, ref_after)

    assert e_inc > 1e-4
    assert e_zouhe / max(e_nscbc, 1e-30) > 15.0
    assert math.sqrt(e_nscbc / e_inc) < 0.10
    assert e_conv < e_zouhe


@pytest.mark.parametrize("backend", available_backends())
def test_vreman_zero_wall_viscosity_couette_2d(backend: str) -> None:
    nx, ny = 8, 12
    u_wall = 0.06
    mask = np.zeros((ny, nx), dtype=np.uint8)
    mask[0, :] = 1
    mask[ny - 1, :] = 1
    top_idx = (np.arange(nx, dtype=np.uint64) + (ny - 1) * nx).astype(np.uint64)
    wux = np.full(nx, u_wall, dtype=np.float32)
    wuy = np.zeros(nx, dtype=np.float32)

    def run_couette(cs: float, subgrid: SubgridModel):
        cfg = SolverConfig(
            nx=nx,
            ny=ny,
            nu=0.04,
            u_inlet=0.0,
            boundary=BoundaryCondition.Periodic,
            smagorinsky_cs=cs,
            subgrid=subgrid,
        )
        s = create_solver(backend, cfg)
        s.set_obstacle_mask(mask)
        s.reset()
        s.set_wall_velocity_cells(top_idx, wux, wuy)
        s.step(180)
        return s

    s_lam = run_couette(0.0, SubgridModel.Smagorinsky)
    s_smag = run_couette(0.18, SubgridModel.Smagorinsky)
    s_vrem = run_couette(0.18, SubgridModel.Vreman)

    assert float(np.max(np.abs(s_vrem.velocity_x() - s_lam.velocity_x()))) < 1e-6
    assert float(np.max(np.abs(s_smag.velocity_x() - s_lam.velocity_x()))) > 1e-4


@pytest.mark.parametrize("backend", available_backends())
def test_batched_2d_nscbc_vreman_hrr_parity(backend: str) -> None:
    batch_size = 3
    slot_nu = np.array([0.02, 0.03, 0.016], dtype=np.float32)
    slot_u = np.array([0.05, 0.07, 0.045], dtype=np.float32)
    base_cfg = SolverConfig(
        nx=36,
        ny=20,
        nu=0.02,
        u_inlet=0.05,
        collision=CollisionModel.HRR,
        smagorinsky_cs=0.16,
        subgrid=SubgridModel.Vreman,
        hrr_sigma=0.96,
        outlet=OutletModel.NSCBC,
        outlet_sigma=0.25,
    )
    mask = cylinder_mask(base_cfg.nx, base_cfg.ny, cx=11.0, cy=9.5, radius=3.0)

    batched = create_batched_solver(backend, base_cfg, batch_size)
    batched.set_obstacle_mask_all(mask)
    batched.set_slot_flow_params(slot_nu, slot_u)
    batched.reset_all()

    singles = []
    for b in range(batch_size):
        c = SolverConfig(
            nx=base_cfg.nx,
            ny=base_cfg.ny,
            nu=float(slot_nu[b]),
            u_inlet=float(slot_u[b]),
            collision=base_cfg.collision,
            smagorinsky_cs=base_cfg.smagorinsky_cs,
            subgrid=base_cfg.subgrid,
            hrr_sigma=base_cfg.hrr_sigma,
            outlet=base_cfg.outlet,
            outlet_sigma=base_cfg.outlet_sigma,
        )
        s = create_solver(backend, c)
        s.set_obstacle_mask(mask)
        s.reset()
        singles.append(s)

    active = np.array([1, 0, 1], dtype=np.uint8)
    batched.step_masked(active, 7)
    singles[0].step(7)
    singles[2].step(7)

    batched.save_snapshot_from_env(0)
    b_stats = batched.step_and_sample_forces(12, 6, 2)
    for b in range(batch_size):
        s_stats = singles[b].step_and_sample_forces(12, 6, 2)
        assert not b_stats[b].diverged and not s_stats.diverged
        assert b_stats[b].fx_mean == pytest.approx(s_stats.fx_mean, abs=1e-5)
        np.testing.assert_allclose(batched.density()[b], singles[b].density(), atol=1e-5)
        np.testing.assert_allclose(batched.velocity_x()[b], singles[b].velocity_x(), atol=1e-5)

    batched.restore_snapshot_masked(np.array([0, 1, 0], dtype=np.uint8))
    assert int(batched.step_counts()[1]) == 7
    batched.step(4)
    assert not batched.any_diverged()


@pytest.mark.parametrize("backend", available_backends())
def test_stl_opt_env_with_nscbc_vreman_hrr(backend: str) -> None:
    env = STLShapeOptEnv(
        nx=48,
        ny=20,
        nz=22,
        target_length=18.0,
        stilt_diameter=0.10,
        u_inlet=0.05,
        reynolds=80.0,
        collision=CollisionModel.HRR,
        smagorinsky_cs=0.14,
        subgrid=SubgridModel.Vreman,
        hrr_sigma=0.98,
        outlet=OutletModel.NSCBC,
        outlet_sigma=0.25,
        sponge_width=0,
        sponge_strength=0.0,
        use_curved_boundary=True,
        warmup_steps=10,
        n_substeps=6,
        force_avg_window=4,
        force_sample_stride=2,
        max_steps=2,
        margin=2,
        backend=backend,
    )
    check_env(env, skip_render_check=True)
    obs1, info1 = env.reset(seed=7)
    assert info1["cd"] > 0.0 and np.isfinite(info1["cl"]) and np.isfinite(info1["cmz"])
    act = np.full(env.action_space.shape, 0.2, dtype=np.float32)
    _, rew, term, trunc, info_s = env.step(act)
    assert not term and not trunc and np.isfinite(rew) and info_s["geometry_valid"]
    obs2, info2 = env.reset(seed=7)
    for k in obs1:
        np.testing.assert_array_equal(obs1[k], obs2[k])
    assert info2["cd"] == info1["cd"]


@pytest.mark.skipif("cuda" not in available_backends(), reason="CUDA backend not enabled")
def test_cpu_cuda_python_parity_v09a() -> None:
    cfg3 = SolverConfig(
        nx=24,
        ny=14,
        nz=14,
        nu=0.02,
        u_inlet=0.06,
        collision=CollisionModel.HRR,
        smagorinsky_cs=0.16,
        subgrid=SubgridModel.Vreman,
        hrr_sigma=0.96,
        boundary=BoundaryCondition.ChannelMovingGround,
        outlet=OutletModel.NSCBC,
        outlet_sigma=0.25,
    )
    mask = sphere_mask(cfg3.nx, cfg3.ny, cfg3.nz, cx=8.0, cy=6.5, cz=6.5, radius=2.4)
    cells, dirs, qs = sphere_curved_links(mask, cx=8.0, cy=6.5, cz=6.5, radius=2.4)

    sc = create_solver("cpu", cfg3)
    sg = create_solver("cuda", cfg3)
    for s in (sc, sg):
        s.set_obstacle_mask(mask)
        s.set_curved_boundary_links(cells, dirs, qs)
        s.reset()

    fc = sc.step_and_sample_forces(20, 8, 2)
    fg = sg.step_and_sample_forces(20, 8, 2)
    assert fc.fx_mean == pytest.approx(fg.fx_mean, abs=1e-5)
    np.testing.assert_allclose(sc.density(), sg.density(), atol=1e-5)
    np.testing.assert_allclose(sc.velocity_x(), sg.velocity_x(), atol=1e-5)
    np.testing.assert_allclose(sc.velocity_z(), sg.velocity_z(), atol=1e-5)


def test_zero_heavy_deps_on_import() -> None:
    code = (
        "import sys, aero_rl; "
        "assert hasattr(aero_rl, 'OutletModel') and hasattr(aero_rl, 'SubgridModel'); "
        "assert hasattr(aero_rl.CollisionModel, 'HRR'); "
        "banned = {'torch', 'matplotlib', 'pyvista', 'stable_baselines3'}; "
        "leaked = sorted(banned.intersection(sys.modules)); "
        "assert not leaked, f'Heavy deps imported on import aero_rl: {leaked}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
