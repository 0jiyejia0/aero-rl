"""Unit and integration tests for CylinderAFCEnv (CPU and optional CUDA)."""

import subprocess
import sys

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    CylinderAFCEnv,
    SolverConfig,
    available_backends,
    create_solver,
    cylinder_mask,
)
from aero_rl._afc_utils import build_znmf_cylinder_jets

_BACKENDS = ["cpu", "cuda"] if "cuda" in available_backends() else ["cpu"]


def _small_afc_env(
    backend: str = "cpu",
    obs_mode: str = "probes",
    history_len: int = 2,
    randomize_phase: bool = True,
    max_phase_steps: int = 8,
    use_snapshot: bool = True,
    render_mode: str | None = None,
) -> CylinderAFCEnv:
    return CylinderAFCEnv(
        nx=80,
        ny=32,
        diameter=8.0,
        u_inlet=0.06,
        reynolds=60.0,
        backend=backend,
        sponge_width=8,
        sponge_strength=0.4,
        obs_mode=obs_mode,  # type: ignore[arg-type]
        history_len=history_len,
        warmup_steps=40,
        baseline_window=20,
        n_substeps=15,
        ramp_chunks=3,
        force_sample_stride=5,
        max_steps=4,
        randomize_phase=randomize_phase,
        max_phase_steps=max_phase_steps,
        use_snapshot=use_snapshot,
        render_mode=render_mode,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("obs_mode", ["probes", "full_field"])
def test_cylinder_afc_env_passes_gymnasium_check_env(backend: str, obs_mode: str) -> None:
    env = _small_afc_env(backend=backend, obs_mode=obs_mode)
    check_env(env, skip_render_check=True)
    env.close()


def test_znmf_jets_exact_mirror_symmetry_and_closed_domain_mass_conservation() -> None:
    nx, ny, diameter = 80, 48, 16.0
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    mask = cylinder_mask(nx, ny, cx, cy, 0.5 * diameter)

    jets = build_znmf_cylinder_jets(
        mask, cx, cy, half_angle_deg=14.0, v_jet_max=0.03, jet_profile="cosine"
    )
    k = jets.top_coords.shape[0]
    assert k >= 3
    assert jets.bot_coords.shape == (k, 2)
    np.testing.assert_array_equal(jets.top_coords[:, 1], jets.bot_coords[:, 1])
    np.testing.assert_array_equal(jets.top_coords[:, 0] + jets.bot_coords[:, 0], ny - 1)
    np.testing.assert_array_equal(jets.ux_unit[:k], -jets.ux_unit[k:])
    np.testing.assert_array_equal(jets.uy_unit[:k], jets.uy_unit[k:])

    # Verify discrete ZNMF mass conservation in a fully periodic domain (no inlet/outlet flux).
    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nu=0.02,
        u_inlet=0.0,
        rho0=1.0,
        collision=CollisionModel.TRT,
        boundary=BoundaryCondition.Periodic,
    )
    solver = create_solver("cpu", cfg)
    solver.set_obstacle_mask(mask)
    fluid = mask == 0
    mass_init = float(np.sum(solver.density()[fluid], dtype=np.float64))

    solver.set_wall_velocity_cells(jets.flat_indices, jets.ux_unit, jets.uy_unit)
    solver.step(120)
    assert not solver.is_diverged()
    mass_after = float(np.sum(solver.density()[fluid], dtype=np.float64))
    rel_err = abs(mass_after - mass_init) / mass_init
    assert rel_err < 1e-5
    # Jets must actually drive nontrivial velocity in the fluid.
    speed_max = float(np.max(np.hypot(solver.velocity_x()[fluid], solver.velocity_y()[fluid])))
    assert speed_max > 0.005


@pytest.mark.parametrize("backend", _BACKENDS)
def test_snapshot_hot_reset_reverts_step_count_and_is_reproducible(backend: str) -> None:
    env = _small_afc_env(
        backend=backend, obs_mode="probes", randomize_phase=True, max_phase_steps=10
    )

    obs1, info1 = env.reset(seed=123)
    assert env._solver.has_snapshot()
    step_after_reset1 = info1["step_count"]
    assert 40 <= step_after_reset1 <= 50

    obs1_step, r1, term1, trunc1, info1_step = env.step(np.array([0.4], dtype=np.float32))
    assert not term1 and not trunc1
    assert info1_step["step_count"] == step_after_reset1 + 15
    assert info1_step["jet_action"] == pytest.approx(0.4, abs=1e-6)
    assert np.isfinite(r1)

    # Resetting with the exact same seed restores snapshot and replays identically.
    obs2, info2 = env.reset(seed=123)
    assert info2["step_count"] == step_after_reset1
    np.testing.assert_array_equal(obs1, obs2)

    obs2_step, r2, term2, trunc2, info2_step = env.step(np.array([0.4], dtype=np.float32))
    np.testing.assert_array_equal(obs1_step, obs2_step)
    assert r2 == r1
    assert info2_step == info1_step

    # Explicit phase_steps=0 resets directly to exact warmup snapshot step_count.
    _, info_zero = env.reset(seed=999, options={"phase_steps": 0})
    assert info_zero["step_count"] == 40


def test_full_field_observation_owns_independent_memory() -> None:
    env = _small_afc_env(backend="cpu", obs_mode="full_field", randomize_phase=False)
    obs0, _ = env.reset(seed=7)
    flow0_copy = obs0["flow"].copy()
    state0_copy = obs0["state"].copy()

    obs1, _, _, _, _ = env.step(np.array([0.8], dtype=np.float32))
    # Subsequent step must NOT mutate previously returned observations.
    np.testing.assert_array_equal(obs0["flow"], flow0_copy)
    np.testing.assert_array_equal(obs0["state"], state0_copy)
    assert not np.shares_memory(obs0["flow"], obs1["flow"])
    assert obs1["state"][0] == pytest.approx(0.8, abs=1e-6)


def test_step_force_aggregation_matches_explicit_chunk_sampling() -> None:
    kwargs = dict(
        nx=80, ny=32, diameter=8.0, u_inlet=0.06, reynolds=60.0, backend="cpu",
        sponge_width=8, sponge_strength=0.4, warmup_steps=30, baseline_window=15,
        n_substeps=30, ramp_chunks=3, force_sample_stride=2, max_steps=4, randomize_phase=False,
    )
    env = CylinderAFCEnv(**kwargs)
    ref_env = CylinderAFCEnv(**kwargs)
    env.reset(seed=11)
    ref_env.reset(seed=11)

    _, _, _, _, info = env.step(np.array([0.6], dtype=np.float32))

    # Each of the 3 chunks runs 10 steps, sampling every 2 steps (5 samples/chunk = 15 total).
    fxs, fys = [], []
    for idx in range(3):
        ref_env._apply_jet_action(((idx + 1) / 3.0) * 0.6)
        for _ in range(5):
            ref_env._solver.step(2)
            f = ref_env._solver.compute_forces()
            fxs.append(f.fx)
            fys.append(f.fy)

    q_inf = 0.5 * 1.0 * (0.06**2) * 8.0
    expected_cd = float(np.mean(fxs)) / q_inf
    expected_cl = float(np.mean(fys)) / q_inf
    expected_cl_rms = float(np.sqrt(np.mean((np.asarray(fys) - np.mean(fys)) ** 2))) / q_inf
    assert info["cd_mean"] == pytest.approx(expected_cd, rel=1e-5, abs=1e-6)
    assert info["cl_mean"] == pytest.approx(expected_cl, rel=1e-5, abs=1e-6)
    assert info["cl_rms"] == pytest.approx(expected_cl_rms, rel=1e-5, abs=1e-6)


def test_render_rgb_array_with_probes_and_jets() -> None:
    env = _small_afc_env(backend="cpu", randomize_phase=False, render_mode="rgb_array")
    env.reset(seed=5)
    env.step(np.array([0.75], dtype=np.float32))
    frame = env.render()
    assert frame is not None
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8


def test_flow_gpu_tensor_dlpack_consistency() -> None:
    torch = pytest.importorskip("torch")
    backend = "cuda" if ("cuda" in available_backends() and torch.cuda.is_available()) else "cpu"
    env = _small_afc_env(backend=backend, randomize_phase=False)
    env.reset(seed=3)
    env.step(np.array([0.5], dtype=np.float32))

    tensor = env.flow_gpu_tensor()
    assert tensor.shape == (3, 32, 80)
    assert tensor.dtype == torch.float32
    if backend == "cuda":
        assert tensor.is_cuda
    host = tensor.cpu().numpy()
    np.testing.assert_allclose(host[0], env._solver.density(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(host[1], env._solver.velocity_x(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(host[2], env._solver.velocity_y(), rtol=1e-6, atol=1e-6)


def test_divergence_safety_returns_finite_penalty_and_terminated() -> None:
    # Extreme Re with tiny viscosity and zero LES triggers solver divergence safely.
    env = CylinderAFCEnv(
        nx=64,
        ny=32,
        diameter=8.0,
        u_inlet=0.25,
        reynolds=50000.0,
        backend="cpu",
        sponge_width=0,
        sponge_strength=0.0,
        warmup_steps=10,
        baseline_window=5,
        n_substeps=40,
        ramp_chunks=2,
        force_sample_stride=5,
        max_steps=5,
        randomize_phase=False,
    )
    obs, _ = env.reset(seed=1)
    assert np.all(np.isfinite(obs))

    diverged_seen = False
    for _ in range(5):
        obs, reward, terminated, truncated, info = env.step(np.array([1.0], dtype=np.float32))
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        if terminated:
            assert info["diverged"] is True
            assert reward == pytest.approx(-20.0)
            assert truncated is False
            diverged_seen = True
            break
    assert diverged_seen


def test_import_aero_rl_does_not_import_heavy_optional_deps() -> None:
    code = (
        "import sys, aero_rl; "
        "loaded = [m for m in ('matplotlib', 'PIL', 'torch') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
