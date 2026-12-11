"""Tests for v0.3a Smagorinsky LES (2D/3D CPU/CUDA) and step_and_sample_forces."""

import numpy as np
import pytest

from aero_rl import (
    AirfoilOptEnv,
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    WakeControlEnv,
    Wing3DOptEnv,
    available_backends,
    create_solver,
    cylinder_mask,
    sphere_mask,
)


def _manual_sample_forces(
    solver, total_steps: int, sample_window: int, sample_stride: int
) -> tuple[float, float, float, float, float, float, int]:
    n_samples = sample_window // sample_stride
    settling = total_steps - n_samples * sample_stride
    if settling > 0:
        solver.step(settling)
    fx = np.empty(n_samples, dtype=np.float64)
    fy = np.empty(n_samples, dtype=np.float64)
    fz = np.empty(n_samples, dtype=np.float64)
    for k in range(n_samples):
        solver.step(sample_stride)
        f = solver.compute_forces()
        fx[k], fy[k], fz[k] = f.fx, f.fy, f.fz
    fx_m, fy_m, fz_m = float(fx.mean()), float(fy.mean()), float(fz.mean())
    fx_r = float(np.sqrt(np.mean((fx - fx_m) ** 2)))
    fy_r = float(np.sqrt(np.mean((fy - fy_m) ** 2)))
    fz_r = float(np.sqrt(np.mean((fz - fz_m) ** 2)))
    return fx_m, fy_m, fz_m, fx_r, fy_r, fz_r, n_samples


@pytest.mark.parametrize("backend", list(available_backends()))
@pytest.mark.parametrize("nz", [1, 16])
def test_smagorinsky_invalid_config_raises_value_error(backend: str, nz: int) -> None:
    for bad_cs in (-0.01, -1.0, float("nan"), float("inf"), float("-inf")):
        cfg = SolverConfig(nx=16, ny=12, nz=nz, smagorinsky_cs=bad_cs)
        with pytest.raises(ValueError, match="smagorinsky_cs"):
            create_solver(backend, cfg)


@pytest.mark.parametrize("backend", list(available_backends()))
@pytest.mark.parametrize("window,stride", [(40, 1), (40, 4), (25, 4)])
def test_step_and_sample_forces_matches_manual_2d(
    backend: str, window: int, stride: int
) -> None:
    cfg = SolverConfig(nx=64, ny=32, nu=0.015, u_inlet=0.06, smagorinsky_cs=0.14)
    mask = cylinder_mask(cfg.nx, cfg.ny, cx=18.0, cy=16.5, radius=4.0)

    s_auto = create_solver(backend, cfg)
    s_ref = create_solver(backend, cfg)
    s_auto.set_obstacle_mask(mask)
    s_ref.set_obstacle_mask(mask)
    s_auto.reset()
    s_ref.reset()

    stats = s_auto.step_and_sample_forces(80, window, stride)
    ref = _manual_sample_forces(s_ref, 80, window, stride)
    assert not stats.diverged
    assert s_auto.step_count() == 80
    assert stats.sample_count == ref[6]
    assert stats.fx_mean == pytest.approx(ref[0], abs=1e-11)
    assert stats.fy_mean == pytest.approx(ref[1], abs=1e-11)
    assert stats.fz_mean == 0.0
    assert stats.fx_rms == pytest.approx(ref[3], abs=1e-11)
    assert stats.fy_rms == pytest.approx(ref[4], abs=1e-11)
    assert stats.fz_rms == 0.0


@pytest.mark.parametrize("backend", list(available_backends()))
def test_step_and_sample_forces_matches_manual_3d(backend: str) -> None:
    cfg = SolverConfig(nx=32, ny=20, nz=20, nu=0.02, u_inlet=0.06, smagorinsky_cs=0.14)
    mask = sphere_mask(cfg.nx, cfg.ny, cfg.nz, cx=10.0, cy=10.5, cz=9.0, radius=3.0)

    s_auto = create_solver(backend, cfg)
    s_ref = create_solver(backend, cfg)
    s_auto.set_obstacle_mask(mask)
    s_ref.set_obstacle_mask(mask)
    s_auto.reset()
    s_ref.reset()

    stats = s_auto.step_and_sample_forces(55, 25, 4)
    ref = _manual_sample_forces(s_ref, 55, 25, 4)
    assert not stats.diverged
    assert s_auto.step_count() == 55
    assert stats.sample_count == ref[6] == 6
    assert stats.fx_mean == pytest.approx(ref[0], abs=1e-11)
    assert stats.fy_mean == pytest.approx(ref[1], abs=1e-11)
    assert stats.fz_mean == pytest.approx(ref[2], abs=1e-11)
    assert stats.fx_rms == pytest.approx(ref[3], abs=1e-11)
    assert stats.fy_rms == pytest.approx(ref[4], abs=1e-11)
    assert stats.fz_rms == pytest.approx(ref[5], abs=1e-11)


@pytest.mark.parametrize("backend", list(available_backends()))
@pytest.mark.parametrize("nz", [1, 16])
def test_step_and_sample_forces_validation_and_divergence(backend: str, nz: int) -> None:
    cfg = SolverConfig(
        nx=24, ny=16, nz=nz, nu=1e-4, u_inlet=0.85, collision=CollisionModel.BGK
    )
    solver = create_solver(backend, cfg)
    for bad_args in ((0, 1, 1), (10, 0, 1), (10, 11, 1), (10, 5, 0), (10, 5, 6)):
        with pytest.raises(ValueError):
            solver.step_and_sample_forces(*bad_args)

    mask = (
        sphere_mask(24, 16, nz, cx=8.0, cy=7.5, cz=7.5, radius=3.0)
        if nz > 1
        else cylinder_mask(24, 16, cx=8.0, cy=7.5, radius=3.0)
    )
    solver.set_obstacle_mask(mask)
    solver.reset()
    stats = solver.step_and_sample_forces(200, 120, 2)
    assert stats.diverged and solver.is_diverged()
    assert stats.sample_count == 0
    assert stats.fx_mean == 0.0 and stats.fy_rms == 0.0
    assert solver.step_count() < 200


@pytest.mark.parametrize("backend", list(available_backends()))
def test_high_re_les_stabilizes_2d_and_3d(backend: str) -> None:
    # 2D cylinder Re=1600 (tau0 = 0.50135): BGK & TRT diverge at Cs=0, stabilize with LES.
    mask2 = cylinder_mask(128, 64, cx=32.0, cy=31.5, radius=6.0)
    base2 = SolverConfig(
        nx=128,
        ny=64,
        nu=0.00045,
        u_inlet=0.06,
        collision=CollisionModel.TRT,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    s_bad2 = create_solver(backend, base2)
    s_bad2.set_obstacle_mask(mask2)
    s_bad2.reset()
    s_bad2.step(600)
    assert s_bad2.is_diverged()

    les2 = SolverConfig(
        nx=128,
        ny=64,
        nu=0.00045,
        u_inlet=0.06,
        collision=CollisionModel.TRT,
        boundary=BoundaryCondition.ChannelFreeSlip,
        smagorinsky_cs=0.15,
    )
    s_ok2 = create_solver(backend, les2)
    s_ok2.set_obstacle_mask(mask2)
    s_ok2.reset()
    st2 = s_ok2.step_and_sample_forces(1000, 500, 5)
    assert not st2.diverged and not s_ok2.is_diverged()
    assert st2.fx_mean > 0.0
    assert np.all((s_ok2.density() > 0.90) & (s_ok2.density() < 1.10))

    # 3D sphere Re=800 (tau0 = 0.501875): BGK diverges at Cs=0, stabilizes at Cs=0.16.
    mask3 = sphere_mask(64, 32, 32, cx=18.0, cy=15.5, cz=15.5, radius=5.0)
    base3 = SolverConfig(
        nx=64, ny=32, nz=32, nu=0.000625, u_inlet=0.05, collision=CollisionModel.BGK
    )
    s_bad3 = create_solver(backend, base3)
    s_bad3.set_obstacle_mask(mask3)
    s_bad3.reset()
    s_bad3.step(400)
    assert s_bad3.is_diverged()

    les3 = SolverConfig(
        nx=64,
        ny=32,
        nz=32,
        nu=0.000625,
        u_inlet=0.05,
        collision=CollisionModel.BGK,
        smagorinsky_cs=0.16,
    )
    s_ok3 = create_solver(backend, les3)
    s_ok3.set_obstacle_mask(mask3)
    s_ok3.reset()
    st3 = s_ok3.step_and_sample_forces(500, 200, 5)
    assert not st3.diverged and not s_ok3.is_diverged()
    assert st3.fx_mean > 0.0
    assert np.all(np.isfinite(s_ok3.velocity_z()))


@pytest.mark.skipif("cuda" not in available_backends(), reason="CUDA backend not built")
@pytest.mark.parametrize("model", [CollisionModel.TRT, CollisionModel.BGK])
def test_les_cpu_cuda_parity_2d_and_3d(model: CollisionModel) -> None:
    cfg2 = SolverConfig(
        nx=80, ny=40, nu=0.015, u_inlet=0.06, collision=model, smagorinsky_cs=0.15
    )
    mask2 = cylinder_mask(cfg2.nx, cfg2.ny, cx=20.0, cy=20.5, radius=4.5)
    c2 = create_solver("cpu", cfg2)
    g2 = create_solver("cuda", cfg2)
    c2.set_obstacle_mask(mask2)
    g2.set_obstacle_mask(mask2)
    c2.reset()
    g2.reset()
    sc2 = c2.step_and_sample_forces(200, 60, 3)
    sg2 = g2.step_and_sample_forces(200, 60, 3)
    assert np.max(np.abs(c2.density() - g2.density())) < 2e-5
    assert np.max(np.abs(c2.velocity_x() - g2.velocity_x())) < 2e-5
    assert np.max(np.abs(c2.velocity_y() - g2.velocity_y())) < 2e-5
    assert sc2.fx_mean == pytest.approx(sg2.fx_mean, abs=1e-4)
    assert sc2.fy_rms == pytest.approx(sg2.fy_rms, abs=1e-4)

    cfg3 = SolverConfig(
        nx=36,
        ny=20,
        nz=20,
        nu=0.002,
        u_inlet=0.06,
        collision=model,
        boundary=BoundaryCondition.Periodic,
        smagorinsky_cs=0.15,
    )
    mask3 = sphere_mask(cfg3.nx, cfg3.ny, cfg3.nz, cx=11.0, cy=10.5, cz=9.5, radius=3.5)
    c3 = create_solver("cpu", cfg3)
    g3 = create_solver("cuda", cfg3)
    c3.set_obstacle_mask(mask3)
    g3.set_obstacle_mask(mask3)
    c3.reset()
    g3.reset()
    sc3 = c3.step_and_sample_forces(100, 30, 3)
    sg3 = g3.step_and_sample_forces(100, 30, 3)
    assert np.max(np.abs(c3.density() - g3.density())) < 2e-5
    assert np.max(np.abs(c3.velocity_x() - g3.velocity_x())) < 2e-5
    assert np.max(np.abs(c3.velocity_y() - g3.velocity_y())) < 2e-5
    assert np.max(np.abs(c3.velocity_z() - g3.velocity_z())) < 2e-5
    assert sc3.fx_mean == pytest.approx(sg3.fx_mean, abs=1e-4)
    assert sc3.fz_rms == pytest.approx(sg3.fz_rms, abs=1e-4)


def test_envs_force_sampling_matches_manual_loop() -> None:
    # AirfoilOptEnv (2D, stride=1)
    env2 = AirfoilOptEnv(
        nx=80, ny=36, chord=16.0, warmup_steps=40, n_substeps=30,
        force_avg_window=15, randomize_init=False,
    )
    _, info2 = env2.reset(seed=0)
    ref2 = create_solver("cpu", env2._solver.config())
    ref2.set_obstacle_mask(env2._mask)
    ref2.reset()
    fx_m, fy_m, *_ = _manual_sample_forces(ref2, 40, 15, 1)
    assert info2["fx"] == pytest.approx(fx_m, abs=1e-12)
    assert info2["fy"] == pytest.approx(fy_m, abs=1e-12)

    # WakeControlEnv (2D, stride > 1, mean + fy_rms)
    wake = WakeControlEnv(
        nx=96, ny=44, diameter=8.0, warmup_steps=50, n_substeps=30,
        force_avg_window=25, force_sample_stride=4, randomize_init=False,
    )
    _, winfo = wake.reset(seed=0)
    ref_w = create_solver("cpu", wake._solver.config())
    ref_w.set_obstacle_mask(wake._mask)
    ref_w.reset()
    wfx, wfy, _, _, wfy_rms, _, _ = _manual_sample_forces(ref_w, 50, 25, 4)
    q_w = 0.5 * wake._rho0 * (wake._u_inlet**2) * wake._diameter
    assert winfo["fx_mean"] == pytest.approx(wfx, abs=1e-12)
    assert winfo["fy_mean"] == pytest.approx(wfy, abs=1e-12)
    assert winfo["cl_rms"] == pytest.approx(wfy_rms / q_w, abs=1e-12)

    # Wing3DOptEnv (3D, stride > 1)
    wing = Wing3DOptEnv(
        nx=48, ny=24, nz=24, mean_chord=8.0, span=12.0, warmup_steps=30, n_substeps=20,
        force_avg_window=15, force_sample_stride=3, randomize_init=False,
    )
    _, info3 = wing.reset(seed=0)
    ref3 = create_solver("cpu", wing._solver.config())
    ref3.set_obstacle_mask(wing._mask)
    ref3.reset()
    fx3, fy3, fz3, *_ = _manual_sample_forces(ref3, 30, 15, 3)
    assert info3["fx"] == pytest.approx(fx3, abs=1e-12)
    assert info3["fy"] == pytest.approx(fy3, abs=1e-12)
    assert info3["fz"] == pytest.approx(fz3, abs=1e-12)
