"""Unit and integration tests for Sphere3DAFCEnv (CPU and optional CUDA)."""

import subprocess
import sys

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    Sphere3DAFCEnv,
    available_backends,
    create_solver,
    sphere_mask,
)
from aero_rl._afc_utils_3d import build_znmf_sphere_jets

_BACKENDS = ["cpu", "cuda"] if "cuda" in available_backends() else ["cpu"]


def _small_sphere_afc_env(
    backend: str = "cpu",
    obs_mode: str = "probes",
    history_len: int = 2,
    randomize_phase: bool = True,
    max_phase_steps: int = 4,
    use_snapshot: bool = True,
    render_mode: str | None = None,
) -> Sphere3DAFCEnv:
    return Sphere3DAFCEnv(
        nx=48,
        ny=24,
        nz=24,
        diameter=6.0,
        u_inlet=0.05,
        reynolds=40.0,
        backend=backend,
        sponge_width=6,
        sponge_strength=0.4,
        smagorinsky_cs=0.14,
        obs_mode=obs_mode,  # type: ignore[arg-type]
        history_len=history_len,
        warmup_steps=15,
        baseline_window=10,
        n_substeps=10,
        ramp_chunks=2,
        force_sample_stride=5,
        max_steps=4,
        randomize_phase=randomize_phase,
        max_phase_steps=max_phase_steps,
        use_snapshot=use_snapshot,
        render_mode=render_mode,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("obs_mode", ["probes", "slices"])
def test_sphere3d_afc_env_passes_gymnasium_check_env(backend: str, obs_mode: str) -> None:
    env = _small_sphere_afc_env(backend=backend, obs_mode=obs_mode)
    check_env(env, skip_render_check=True)
    env.close()


def test_4nozzle_sphere_jets_exact_mirror_symmetry_and_3d_znmf_mass_conservation() -> None:
    nx, ny, nz, diameter = 36, 36, 36, 12.0
    cx, cy, cz = 0.5 * (nx - 1), 0.5 * (ny - 1), 0.5 * (nz - 1)
    mask = sphere_mask(nx, ny, nz, cx, cy, cz, 0.5 * diameter)

    jets = build_znmf_sphere_jets(
        mask, cx, cy, cz, half_angle_deg=18.0, v_jet_max=0.03, jet_profile="cosine"
    )
    ky = jets.pos_y_coords.shape[0]
    kz = jets.pos_z_coords.shape[0]
    assert ky >= 4 and ky == kz
    # Exact y-mirror on +-y caps and exact z-mirror on +-z caps.
    np.testing.assert_array_equal(jets.pos_y_coords[:, 0], jets.neg_y_coords[:, 0])
    np.testing.assert_array_equal(jets.pos_y_coords[:, 2], jets.neg_y_coords[:, 2])
    np.testing.assert_array_equal(jets.pos_y_coords[:, 1] + jets.neg_y_coords[:, 1], ny - 1)
    np.testing.assert_array_equal(jets.pos_z_coords[:, 1], jets.neg_z_coords[:, 1])
    np.testing.assert_array_equal(jets.pos_z_coords[:, 2], jets.neg_z_coords[:, 2])
    np.testing.assert_array_equal(jets.pos_z_coords[:, 0] + jets.neg_z_coords[:, 0], nz - 1)

    # Verify discrete 3D ZNMF mass conservation with simultaneous (a_y, a_z) in a periodic box.
    cfg = SolverConfig(
        nx=nx, ny=ny, nz=nz, nu=0.02, u_inlet=0.0, rho0=1.0,
        collision=CollisionModel.TRT, boundary=BoundaryCondition.Periodic,
    )
    solver = create_solver("cpu", cfg)
    solver.set_obstacle_mask(mask)
    fluid = mask == 0
    mass_init = float(np.sum(solver.density()[fluid], dtype=np.float64))

    ay, az = np.float32(0.85), np.float32(-0.65)
    ux = np.concatenate((ay * jets.ux_y_unit, az * jets.ux_z_unit))
    uy = np.concatenate((ay * jets.uy_y_unit, az * jets.uy_z_unit))
    uz = np.concatenate((ay * jets.uz_y_unit, az * jets.uz_z_unit))
    solver.set_wall_velocity_cells(jets.flat_indices, ux, uy, uz)
    solver.step(80)
    assert not solver.is_diverged()

    mass_after = float(np.sum(solver.density()[fluid], dtype=np.float64))
    assert abs(mass_after - mass_init) / mass_init < 1e-5
    speed_max = float(
        np.max(
            np.sqrt(
                solver.velocity_x()[fluid] ** 2
                + solver.velocity_y()[fluid] ** 2
                + solver.velocity_z()[fluid] ** 2
            )
        )
    )
    assert speed_max > 0.004


@pytest.mark.parametrize("backend", _BACKENDS)
def test_sphere3d_snapshot_hot_reset_and_deterministic_replay(backend: str) -> None:
    env = _small_sphere_afc_env(backend=backend, randomize_phase=True, max_phase_steps=5)
    obs1, info1 = env.reset(seed=77)
    assert env._solver.has_snapshot()
    step_r1 = info1["step_count"]
    assert 15 <= step_r1 <= 20

    act = np.array([0.45, -0.35], dtype=np.float32)
    obs1_s, r1, term1, trunc1, info1_s = env.step(act)
    assert not term1 and not trunc1
    assert info1_s["step_count"] == step_r1 + 10
    assert info1_s["jet_action"] == pytest.approx((0.45, -0.35), abs=1e-6)
    assert np.isfinite(r1)

    obs2, info2 = env.reset(seed=77)
    assert info2["step_count"] == step_r1
    np.testing.assert_array_equal(obs1, obs2)

    obs2_s, r2, _, _, info2_s = env.step(act)
    np.testing.assert_array_equal(obs1_s, obs2_s)
    assert r2 == r1
    assert info2_s == info1_s

    _, info_zero = env.reset(seed=1, options={"phase_steps": 0})
    assert info_zero["step_count"] == 15


def test_sphere3d_slices_observation_owns_independent_memory() -> None:
    env = _small_sphere_afc_env(backend="cpu", obs_mode="slices", randomize_phase=False)
    obs0, _ = env.reset(seed=5)
    copies = {k: v.copy() for k, v in obs0.items()}

    obs1, _, _, _, _ = env.step(np.array([0.6, -0.4], dtype=np.float32))
    for key in copies:
        np.testing.assert_array_equal(obs0[key], copies[key])
        assert not np.shares_memory(obs0[key], obs1[key])
    np.testing.assert_allclose(obs1["state"], np.array([0.6, -0.4], dtype=np.float32), atol=1e-6)


def test_sphere3d_render_and_dlpack_gpu_tensor() -> None:
    torch = pytest.importorskip("torch")
    backend = "cuda" if ("cuda" in available_backends() and torch.cuda.is_available()) else "cpu"
    env = _small_sphere_afc_env(backend=backend, randomize_phase=False, render_mode="rgb_array")
    env.reset(seed=3)
    env.step(np.array([0.5, 0.3], dtype=np.float32))

    frame = env.render()
    assert frame is not None and frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8

    tensor = env.flow_gpu_tensor()
    assert tensor.shape == (4, 24, 24, 48)
    assert tensor.dtype == torch.float32
    if backend == "cuda":
        assert tensor.is_cuda
    host = tensor.cpu().numpy()
    np.testing.assert_allclose(host[0], env._solver.density(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(host[1], env._solver.velocity_x(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(host[2], env._solver.velocity_y(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(host[3], env._solver.velocity_z(), rtol=1e-6, atol=1e-6)


def test_sphere3d_divergence_safety_and_lazy_imports() -> None:
    env = Sphere3DAFCEnv(
        nx=36, ny=20, nz=20, diameter=6.0, u_inlet=0.22, reynolds=50000.0,
        backend="cpu", sponge_width=0, sponge_strength=0.0, smagorinsky_cs=0.0,
        warmup_steps=5, baseline_window=5, n_substeps=30, ramp_chunks=2,
        force_sample_stride=5, max_steps=5, randomize_phase=False,
    )
    obs, _ = env.reset(seed=1)
    assert np.all(np.isfinite(obs))

    diverged_seen = False
    for _ in range(5):
        obs, reward, terminated, truncated, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
        assert np.all(np.isfinite(obs)) and np.isfinite(reward)
        if terminated:
            assert info["diverged"] is True and reward == pytest.approx(-20.0)
            assert truncated is False
            diverged_seen = True
            break
    assert diverged_seen

    code = (
        "import sys, aero_rl; "
        "loaded = [m for m in ('matplotlib', 'PIL', 'torch', 'pyvista') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
