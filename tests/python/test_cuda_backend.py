"""CUDA backend binding, lifetime, Gymnasium compliance, and CPU-vs-CUDA parity tests."""

import gc

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from aero_rl import (
    AirfoilOptEnv,
    DeviceType,
    SolverConfig,
    available_backends,
    create_solver,
    cylinder_mask,
)

HAS_CUDA = "cuda" in available_backends()


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA backend not enabled (ENABLE_CUDA=OFF)")
def test_cuda_pinned_views_readonly_and_lifetime() -> None:
    cfg = SolverConfig(nx=48, ny=24, nu=0.03, u_inlet=0.05)
    solver = create_solver("cuda", cfg)
    assert solver.device() == DeviceType.CUDA

    mask = cylinder_mask(cfg.nx, cfg.ny, cx=14.0, cy=11.5, radius=3.5)
    solver.set_obstacle_mask(mask)
    solver.reset()

    rho = solver.density()
    ux = solver.velocity_x()
    uy = solver.velocity_y()
    assert rho.dtype == np.float32 and rho.shape == (cfg.ny, cfg.nx)
    assert rho.base is solver and not rho.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        rho[0, 0] = 2.0

    ux_ptr = ux.__array_interface__["data"][0]
    ux_before = ux.copy()
    solver.step(30)
    # Accessing any view triggers lazy D2H sync into the same pinned host buffers.
    assert solver.velocity_x().__array_interface__["data"][0] == ux_ptr
    assert not np.allclose(ux, ux_before)

    ux_slice = ux[4:14, 8:24]
    expected_slice = ux_slice.copy()
    del solver, rho, ux, uy
    gc.collect()
    gc.collect()
    assert np.array_equal(ux_slice, expected_slice)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA backend not enabled (ENABLE_CUDA=OFF)")
def test_cuda_solver_matches_cpu_fields_and_forces() -> None:
    cfg = SolverConfig(nx=96, ny=40, nu=0.015, u_inlet=0.05)
    mask = cylinder_mask(cfg.nx, cfg.ny, cx=24.0, cy=19.5, radius=4.5)

    cpu = create_solver("cpu", cfg)
    cuda = create_solver("cuda", cfg)
    for solver in (cpu, cuda):
        solver.set_obstacle_mask(mask)
        solver.reset()
        solver.step(200)

    assert not cpu.is_diverged() and not cuda.is_diverged()
    assert np.allclose(cpu.density(), cuda.density(), atol=1e-4)
    assert np.allclose(cpu.velocity_x(), cuda.velocity_x(), atol=1e-4)
    assert np.allclose(cpu.velocity_y(), cuda.velocity_y(), atol=1e-4)
    assert abs(cpu.total_mass() - cuda.total_mass()) / cpu.total_mass() < 1e-5

    f_cpu, f_cuda = cpu.compute_forces(), cuda.compute_forces()
    assert f_cpu.fx > 0.0
    assert abs(f_cpu.fx - f_cuda.fx) / max(abs(f_cpu.fx), 1e-3) < 1e-3
    assert abs(f_cpu.fy - f_cuda.fy) < 1e-4


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA backend not enabled (ENABLE_CUDA=OFF)")
def test_cuda_airfoil_env_check_env_and_cpu_parity() -> None:
    env_kwargs = {
        "nx": 80,
        "ny": 32,
        "chord": 16.0,
        "u_inlet": 0.05,
        "reynolds": 80.0,
        "warmup_steps": 40,
        "n_substeps": 30,
        "force_avg_window": 15,
        "max_steps": 4,
        "randomize_init": False,
    }
    env_cuda = AirfoilOptEnv(**env_kwargs, backend="cuda", render_mode="rgb_array")
    check_env(env_cuda, skip_render_check=False)

    env_cpu = AirfoilOptEnv(**env_kwargs, backend="cpu")
    obs_cpu, info_cpu = env_cpu.reset(seed=11)
    obs_cuda, info_cuda = env_cuda.reset(seed=11)
    assert obs_cuda["flow"].flags.owndata and obs_cuda["flow"].base is None
    assert np.allclose(obs_cpu["flow"], obs_cuda["flow"], atol=1e-3)

    action = np.array([0.8, 0.0, -0.5, 0.9], dtype=np.float32)
    obs_c1, r_c, term_c, _, inf_c = env_cpu.step(action)
    obs_g1, r_g, term_g, _, inf_g = env_cuda.step(action)
    assert not term_c and not term_g
    assert np.allclose(obs_c1["flow"], obs_g1["flow"], atol=1e-3)
    assert abs(inf_c["cd"] - inf_g["cd"]) < 2e-3
    assert abs(inf_c["cl"] - inf_g["cl"]) < 2e-3
    assert abs(r_c - r_g) < 5e-3
    env_cpu.close()
    env_cuda.close()
