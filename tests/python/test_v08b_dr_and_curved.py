"""Unit tests for v0.8b: per-slot flow params, 6 curved-boundary envs, DR/gust, and refill."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import aero_rl
from aero_rl import (
    AirfoilOptEnv,
    BoundaryCondition,
    CollisionModel,
    CylinderAFCEnv,
    SolverConfig,
    Sphere3DAFCEnv,
    VectorizedCylinderAFCEnv,
    WakeControlEnv,
    Wing3DOptEnv,
    Wing3DParams,
    available_backends,
    create_batched_solver,
    create_solver,
    cylinder_curved_links,
    cylinder_mask,
    wing3d_curved_links,
    wing3d_mask,
)
from aero_rl._afc_utils import build_znmf_cylinder_jets
from aero_rl.curved_boundary import _CX3, _CY3, _CZ3, _wing3d_inside
from aero_rl.geometry_3d import DEFAULT_WING_THICKNESS

HAS_CUDA = "cuda" in available_backends()


def _has_torch_cuda() -> bool:
    try:
        import torch

        return HAS_CUDA and torch.cuda.is_available()
    except ImportError:
        return False


@pytest.mark.parametrize("backend", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
def test_batched_slot_flow_params_binding_and_parity(backend: str) -> None:
    cfg = SolverConfig(
        nx=36, ny=18, nu=0.03, u_inlet=0.05,
        collision=CollisionModel.RR, smagorinsky_cs=0.14,
        sponge_width=6, sponge_strength=0.4,
        boundary=BoundaryCondition.ChannelMovingGround,
    )
    mask = cylinder_mask(cfg.nx, cfg.ny, 10.0, 8.5, 3.0)
    coords, dirs, qs = cylinder_curved_links(mask, 10.0, 8.5, 3.0)
    nu_vals = np.array([0.015, 0.030, 0.055], dtype=np.float32)
    u_vals = np.array([0.04, 0.06, 0.085], dtype=np.float32)

    batched = create_batched_solver(backend, cfg, batch_size=3)
    batched.set_obstacle_mask_all(mask)
    batched.set_curved_boundary_links_all(coords, dirs, qs)
    batched.set_slot_flow_params(nu=nu_vals, u_inlet=u_vals)
    np.testing.assert_allclose(batched.slot_nu(), nu_vals, atol=1e-7)
    np.testing.assert_allclose(batched.slot_u_inlet(), u_vals, atol=1e-7)

    # Strong exception safety on invalid inputs.
    with pytest.raises(ValueError):
        batched.set_slot_flow_params(nu=np.array([0.01, -0.02, 0.03], dtype=np.float32))
    with pytest.raises(ValueError):
        batched.set_slot_flow_params(u_inlet=np.array([0.05, 0.55, 0.06], dtype=np.float32))
    with pytest.raises(ValueError):
        batched.set_slot_flow_params(nu=np.array([0.01, 0.02], dtype=np.float32))
    np.testing.assert_allclose(batched.slot_nu(), nu_vals, atol=1e-7)
    np.testing.assert_allclose(batched.slot_u_inlet(), u_vals, atol=1e-7)

    batched.reset_all()
    batched.step(25)

    for b in range(3):
        cfg_b = SolverConfig(
            nx=cfg.nx, ny=cfg.ny, nu=float(nu_vals[b]), u_inlet=float(u_vals[b]),
            collision=cfg.collision, smagorinsky_cs=cfg.smagorinsky_cs,
            sponge_width=cfg.sponge_width, sponge_strength=cfg.sponge_strength,
            boundary=cfg.boundary,
        )
        single = create_solver(backend, cfg_b)
        single.set_obstacle_mask(mask)
        single.set_curved_boundary_links(coords, dirs, qs)
        single.reset()
        single.step(25)
        np.testing.assert_allclose(batched.density()[b], single.density(), atol=1e-6)
        np.testing.assert_allclose(batched.velocity_x()[b], single.velocity_x(), atol=1e-6)
        np.testing.assert_allclose(batched.velocity_y()[b], single.velocity_y(), atol=1e-6)

    # None reverts individual or both overrides to config defaults.
    batched.set_slot_flow_params(nu=None, u_inlet=u_vals)
    np.testing.assert_allclose(batched.slot_nu(), np.full(3, cfg.nu, dtype=np.float32), atol=1e-7)
    np.testing.assert_allclose(batched.slot_u_inlet(), u_vals, atol=1e-7)
    batched.set_slot_flow_params(nu=None, u_inlet=None)
    np.testing.assert_allclose(
        batched.slot_u_inlet(), np.full(3, cfg.u_inlet, dtype=np.float32), atol=1e-7
    )


def test_wing3d_curved_links_contour_precision_and_symmetry() -> None:
    nx, ny, nz = 40, 24, 24
    mean_chord, span = 10.0, 12.0
    x_pivot, y_pivot = 0.28 * nx, 0.5 * (ny - 1)
    zc = 0.5 * (nz - 1)
    params = Wing3DParams(m=0.03, alpha_deg=5.0, twist_deg=-3.0, taper_ratio=0.7)
    mask, _ = wing3d_mask(nx, ny, nz, mean_chord, span, x_pivot, y_pivot, params=params)
    coords, dirs, qs = wing3d_curved_links(
        mask, mean_chord, span, x_pivot, y_pivot, params=params
    )
    assert coords.shape[0] > 50
    assert np.all((qs > 0.0) & (qs <= 1.0))

    # Every strictly bracketed link must bracket the exact analytical boundary within 1e-4.
    x0 = coords[:, 2].astype(np.float64)
    y0 = coords[:, 1].astype(np.float64)
    z0 = coords[:, 0].astype(np.float64)
    dx = _CX3[dirs].astype(np.float64)
    dy = _CY3[dirs].astype(np.float64)
    dz = _CZ3[dirs].astype(np.float64)
    qf = qs.astype(np.float64)
    interior = (qf > 2e-3) & (qf < 1.0 - 2e-3)
    assert int(np.sum(interior)) > 20
    kw = dict(
        mean_chord=mean_chord, span=span, x_pivot=x_pivot, y_pivot=y_pivot,
        z_center=zc, params=params, thickness=DEFAULT_WING_THICKNESS, sweep_deg=0.0,
    )
    eps = 1e-4
    out_side = _wing3d_inside(
        x0[interior] + (qf[interior] - eps) * dx[interior],
        y0[interior] + (qf[interior] - eps) * dy[interior],
        z0[interior] + (qf[interior] - eps) * dz[interior],
        **kw,
    )
    in_side = _wing3d_inside(
        x0[interior] + (qf[interior] + eps) * dx[interior],
        y0[interior] + (qf[interior] + eps) * dy[interior],
        z0[interior] + (qf[interior] + eps) * dz[interior],
        **kw,
    )
    assert not np.any(out_side)
    assert np.all(in_side)

    # Exact z-symmetry around z_center: mean q on z < zc matches mean q on z > zc.
    lo_z = qs[coords[:, 0] < nz // 2]
    hi_z = qs[coords[:, 0] >= nz // 2]
    assert lo_z.size == hi_z.size
    assert abs(float(np.mean(lo_z)) - float(np.mean(hi_z))) < 1e-6


def test_cylinder_bouzidi_znmf_mass_conservation() -> None:
    nx, ny = 48, 32
    cx, cy, radius = 0.35 * nx, 0.5 * (ny - 1), 5.0
    mask = cylinder_mask(nx, ny, cx, cy, radius)
    coords, dirs, qs = cylinder_curved_links(mask, cx, cy, radius)
    jets = build_znmf_cylinder_jets(mask, cx, cy, 15.0, 0.04, "cosine")

    cfg = SolverConfig(
        nx=nx, ny=ny, nu=0.04, u_inlet=0.0, rho0=1.0,
        collision=CollisionModel.TRT, boundary=BoundaryCondition.ClosedBox,
    )
    solver = create_solver("cpu", cfg)
    solver.set_obstacle_mask(mask)
    solver.set_curved_boundary_links(coords, dirs, qs)
    solver.reset()
    m0 = solver.total_mass()
    solver.set_wall_velocity_cells(jets.flat_indices, jets.ux_unit, jets.uy_unit)
    solver.step(40)
    m1 = solver.total_mass()
    assert not solver.is_diverged()
    assert abs(m1 - m0) / m0 < 1e-5


def test_six_newly_curved_environments_smoke_and_check_env() -> None:
    # 1. AirfoilOptEnv (hot-start morph + Bouzidi)
    airfoil = AirfoilOptEnv(
        nx=48, ny=24, chord=10.0, warmup_steps=8, n_substeps=6, force_avg_window=3,
        max_steps=2, reset_flow_on_step=False, use_curved_boundary=True,
    )
    _, info = airfoil.reset(seed=0)
    assert not info["diverged"]
    _, _, term, _, info = airfoil.step(np.array([0.2, 0.0, 0.0, 0.3], dtype=np.float32))
    assert not term and not info["diverged"]

    # 2. WakeControlEnv (cylinder curved links only, splitter stays half-way)
    wake = WakeControlEnv(
        nx=64, ny=32, diameter=8.0, warmup_steps=8, n_substeps=6, force_avg_window=3,
        force_sample_stride=1, max_steps=2, use_curved_boundary=True,
    )
    _, info = wake.reset(seed=1)
    assert not info["diverged"]
    _, _, term, _, info = wake.step(np.array([0.1, -0.1, 0.2], dtype=np.float32))
    assert not term and not info["diverged"]

    # 3. CylinderAFCEnv + Gymnasium check_env
    cyl = CylinderAFCEnv(
        nx=64, ny=32, diameter=8.0, sponge_width=8, warmup_steps=12, baseline_window=6,
        n_substeps=6, ramp_chunks=2, force_sample_stride=2, max_steps=3,
        max_phase_steps=4, probe_layout="surface", use_curved_boundary=True,
    )
    check_env(cyl, skip_render_check=True)

    # 4. VectorizedCylinderAFCEnv
    vec = VectorizedCylinderAFCEnv(
        num_envs=2, nx=64, ny=32, diameter=8.0, sponge_width=8, warmup_steps=12,
        baseline_window=6, n_substeps=6, ramp_chunks=2, force_sample_stride=2,
        max_steps=3, max_phase_steps=4, probe_layout="surface", use_curved_boundary=True,
    )
    obs, info = vec.reset(seed=2)
    assert obs.shape == (2, vec.single_observation_space.shape[0])
    assert not np.any(info["diverged"])
    _, _, term, _, info = vec.step(np.array([[0.2], [-0.2]], dtype=np.float32))
    assert not np.any(term)

    # 5. Wing3DOptEnv
    wing = Wing3DOptEnv(
        nx=32, ny=18, nz=18, mean_chord=7.0, span=8.0, warmup_steps=6, n_substeps=4,
        force_avg_window=2, force_sample_stride=1, max_steps=2, use_curved_boundary=True,
    )
    _, info = wing.reset(seed=3)
    assert not info["diverged"]
    _, _, term, _, info = wing.step(np.array([0.1, 0.2, 0.0, 0.0], dtype=np.float32))
    assert not term and not info["diverged"]

    # 6. Sphere3DAFCEnv
    sphere = Sphere3DAFCEnv(
        nx=32, ny=20, nz=20, diameter=6.0, sponge_width=4, warmup_steps=8,
        baseline_window=4, n_substeps=4, ramp_chunks=2, force_sample_stride=2,
        max_steps=2, max_phase_steps=2, use_curved_boundary=True,
    )
    _, info = sphere.reset(seed=4)
    assert not info["diverged"]
    _, _, term, _, info = sphere.step(np.array([0.2, -0.1], dtype=np.float32))
    assert not term and not info["diverged"]


@pytest.mark.parametrize("backend", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
def test_vectorized_cylinder_dr_and_gust(backend: str) -> None:
    env = VectorizedCylinderAFCEnv(
        num_envs=4, nx=64, ny=32, diameter=8.0, u_inlet=0.07, backend=backend,
        sponge_width=8, smagorinsky_cs=0.14, probe_layout="surface", history_len=1,
        warmup_steps=16, baseline_window=8, n_substeps=8, ramp_chunks=2,
        force_sample_stride=2, max_steps=4, max_phase_steps=6, reset_phase_steps=4,
        use_curved_boundary=True, return_privileged_state=True,
        reynolds_range=(100.0, 400.0), gust_amp=0.15, gust_period_steps=4, gust_type="sine",
    )
    obs, info = env.reset(seed=7)
    assert obs.shape == (4, env.single_observation_space.shape[0])
    assert "slot_reynolds" in info and "slot_u_inlet" in info and "privileged_obs" in info
    assert np.all((info["slot_reynolds"] >= 100.0) & (info["slot_reynolds"] <= 400.0))
    assert len(np.unique(np.round(info["slot_reynolds"], 3))) >= 2

    u_hist = [info["slot_u_inlet"].copy()]
    for _ in range(4):
        obs, rew, term, trunc, info = env.step(np.zeros((4, 1), dtype=np.float32))
        assert np.all(np.isfinite(obs)) and np.all(np.isfinite(rew))
        assert not np.any(term)
        u_hist.append(info["slot_u_inlet"].copy())
    # Verify gust varied inlet velocities across steps and SAME_STEP autoreset worked cleanly.
    assert float(np.max(np.abs(u_hist[2] - u_hist[0]))) > 1e-3
    assert bool(np.all(trunc))
    assert "final_privileged_obs" in info

    if backend == "cuda" and _has_torch_cuda():
        obs_g, info_g = env.reset_gpu(seed=9)
        assert obs_g.is_cuda and info_g["privileged_obs_gpu"].is_cuda
        assert info_g["aux_physics_gpu"].is_cuda
        obs_g, rew_g, term_g, _, info_g = env.step_gpu(np.zeros((4, 1), dtype=np.float32))
        assert obs_g.is_cuda and rew_g.is_cuda and not bool(term_g.any())


def test_cylinder_afc_gust_and_variable_inlet() -> None:
    plain = CylinderAFCEnv(
        nx=48, ny=24, diameter=6.0, sponge_width=6, warmup_steps=8, baseline_window=4,
        n_substeps=4, ramp_chunks=2, force_sample_stride=2, max_steps=2, max_phase_steps=2,
    )
    with pytest.raises(RuntimeError):
        plain.set_inlet_velocity(0.09)

    gust_env = CylinderAFCEnv(
        nx=48, ny=24, diameter=6.0, u_inlet=0.07, sponge_width=6, warmup_steps=10,
        baseline_window=4, n_substeps=4, ramp_chunks=2, force_sample_stride=2,
        max_steps=8, max_phase_steps=2, probe_layout="surface",
        use_curved_boundary=True, collision=CollisionModel.RR,
        gust_amp=0.25, gust_period_steps=8, gust_type="step",
    )
    _, info0 = gust_env.reset(seed=0, options={"phase_steps": 0, "gust_phase": 0.0})
    assert abs(info0["u_inlet"] - 0.07) < 1e-6
    u_trace = []
    for _ in range(8):
        _, _, term, _, info = gust_env.step(np.array([0.0], dtype=np.float32))
        assert not term and not info["diverged"]
        u_trace.append(info["u_inlet"])
    # Step impulse hits +25% and -25% phases across an 8-step cycle.
    assert max(u_trace) > 0.07 * 1.20
    assert min(u_trace) < 0.07 * 0.80


@pytest.mark.parametrize("backend", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
def test_multi_slot_snapshot_binding_and_dr_pool(backend: str) -> None:
    cfg = SolverConfig(nx=32, ny=16, nu=0.03, u_inlet=0.06, collision=CollisionModel.RR)
    mask = cylinder_mask(cfg.nx, cfg.ny, 9.0, 7.5, 2.5)
    solver = create_batched_solver(backend, cfg, batch_size=3)
    solver.set_obstacle_mask_all(mask)
    solver.set_slot_flow_params(
        nu=np.array([0.015, 0.030, 0.055], dtype=np.float32),
        u_inlet=np.array([0.04, 0.06, 0.08], dtype=np.float32),
    )
    solver.reset_all()
    assert not solver.has_snapshot_slot(0) and not solver.has_snapshot_slot(4)
    assert not solver.has_snapshot_slot(32)
    with pytest.raises(IndexError):
        solver.save_snapshot_slot(32, 0)
    with pytest.raises(RuntimeError):
        solver.restore_snapshot_slot_masked(4, np.array([1, 0, 0], dtype=np.uint8))

    solver.step(15)
    ref0 = solver.velocity_x()[0].copy()
    ref2 = solver.velocity_x()[2].copy()
    solver.save_snapshot_from_env(0)
    solver.save_snapshot_slot(4, 2)
    assert solver.has_snapshot() and solver.has_snapshot_slot(0) and solver.has_snapshot_slot(4)

    solver.step(10)
    solver.restore_snapshot_slot_masked(4, np.array([1, 0, 0], dtype=np.uint8))
    solver.restore_snapshot_slot_masked(0, np.array([0, 0, 1], dtype=np.uint8))
    np.testing.assert_allclose(solver.velocity_x()[0], ref2, atol=1e-6)
    np.testing.assert_allclose(solver.velocity_x()[2], ref0, atol=1e-6)

    # DR env populates K=min(8, num_envs) snapshots and restores nearest log-Re slot on reset.
    dr_env = VectorizedCylinderAFCEnv(
        num_envs=4, nx=48, ny=24, diameter=6.0, u_inlet=0.07, backend=backend,
        sponge_width=6, smagorinsky_cs=0.14, probe_layout="surface", history_len=1,
        warmup_steps=12, baseline_window=6, n_substeps=4, ramp_chunks=2,
        force_sample_stride=2, max_steps=4, max_phase_steps=0, reset_phase_steps=0,
        reynolds_range=(100.0, 400.0), gust_amp=0.0,
    )
    dr_env.reset(seed=0)
    assert dr_env._snap_log_re is not None and dr_env._snap_log_re.size == 4
    for sid in range(4):
        assert dr_env._solver.has_snapshot_slot(sid)
    # Resetting all envs to Re=100 vs Re=400 must produce distinct initial flow fields from pool.
    obs_lo, _ = dr_env.reset(seed=1, options={"reynolds": 100.0, "phase_steps": 0})
    obs_hi, _ = dr_env.reset(seed=1, options={"reynolds": 400.0, "phase_steps": 0})
    assert float(np.max(np.abs(obs_hi - obs_lo))) > 1e-4


def test_gust_dynamic_pressure_normalization_and_zero_gust_parity() -> None:
    # Zero gust_amp must keep exact nominal q_inf normalization.
    env0 = CylinderAFCEnv(
        nx=48, ny=24, diameter=6.0, u_inlet=0.07, sponge_width=6, warmup_steps=8,
        baseline_window=4, n_substeps=4, ramp_chunks=2, force_sample_stride=2,
        max_steps=4, max_phase_steps=0, gust_amp=0.0,
    )
    env0.reset(seed=0, options={"phase_steps": 0})
    cd0, cl0, _, div0 = env0._forces_to_coeffs(0.1, 0.02, 0.005)
    q0 = 0.5 * 1.0 * (0.07**2) * 6.0
    assert not div0 and abs(cd0 - 0.1 / q0) < 1e-10 and abs(cl0 - 0.02 / q0) < 1e-10

    # Active gust_amp uses instantaneous step-mean u_inlet(t) for dynamic pressure q_inf(t).
    cd_hi, _, _, _ = env0._forces_to_coeffs(0.1, 0.02, 0.005, u_ref=0.07 * 1.25)
    assert abs(cd_hi - cd0 / (1.25**2)) < 1e-9

    # Single and vectorized gust envs must match force coefficients on identical step-gust rollout.
    kw = dict(
        nx=48, ny=24, diameter=6.0, u_inlet=0.07, reynolds=150.0, sponge_width=6,
        smagorinsky_cs=0.14, probe_layout="surface", history_len=1, warmup_steps=10,
        baseline_window=4, n_substeps=4, ramp_chunks=2, force_sample_stride=2,
        max_steps=6, max_phase_steps=0, use_curved_boundary=True,
        collision=CollisionModel.RR, gust_amp=0.25, gust_period_steps=6, gust_type="step",
    )
    single = CylinderAFCEnv(**kw)
    vec = VectorizedCylinderAFCEnv(num_envs=1, reset_phase_steps=0, **kw)
    single.reset(seed=0, options={"phase_steps": 0, "gust_phase": 0.0})
    vec.reset(seed=0, options={"phase_steps": 0, "gust_phase": 0.0})
    for _ in range(5):
        _, r_s, _, _, i_s = single.step(np.array([0.0], dtype=np.float32))
        _, r_v, _, _, i_v = vec.step(np.array([[0.0]], dtype=np.float32))
        assert abs(i_s["cd_mean"] - float(i_v["cd_mean"][0])) < 1e-5
        assert abs(r_s - float(r_v[0])) < 1e-5


def test_import_aero_rl_has_zero_heavy_dependencies() -> None:
    code = (
        "import sys, aero_rl; "
        "banned = ('torch', 'scipy', 'stable_baselines3', 'matplotlib', 'PIL', 'pyvista'); "
        "found = [m for m in banned if m in sys.modules]; "
        "assert not found, f'Heavy deps imported: {found}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr + res.stdout
    assert aero_rl.__version__
