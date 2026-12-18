"""Unit tests for AirfoilStallAFCEnv & VectorizedAirfoilStallAFCEnv (CPU & CUDA)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from aero_rl import (
    AirfoilParams,
    AirfoilStallAFCEnv,
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    VectorizedAirfoilStallAFCEnv,
    available_backends,
    create_solver,
    naca4_mask,
)
from aero_rl._airfoil_afc_utils import build_znmf_airfoil_dsja

try:
    import torch

    HAS_TORCH = True
    HAS_TORCH_CUDA = bool(torch.cuda.is_available())
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False
    HAS_TORCH_CUDA = False

BACKENDS = list(available_backends())


def _tiny_kwargs(backend: str, **overrides: object) -> dict[str, object]:
    kw: dict[str, object] = {
        "backend": backend,
        "nx": 120,
        "ny": 64,
        "chord": 28.0,
        "airfoil_params": AirfoilParams(m=0.0, p=0.4, t=0.15, alpha_deg=20.0),
        "reynolds": 400.0,
        "u_inlet": 0.06,
        "smagorinsky_cs": 0.14,
        "sponge_width": 12,
        "sponge_strength": 0.4,
        "use_curved_boundary": True,
        "max_jet_speed_ratio": 0.8,
        "history_len": 2,
        "include_prev_action": True,
        "warmup_steps": 40,
        "baseline_window": 20,
        "n_substeps": 15,
        "ramp_chunks": 3,
        "force_sample_stride": 5,
        "max_steps": 5,
        "randomize_phase": False,
        "max_phase_steps": 0,
    }
    kw.update(overrides)
    return kw


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("use_curved", [True, False])
@pytest.mark.parametrize("probe_layout", ["wake", "surface"])
def test_single_airfoil_stall_env_check_env(
    backend: str, use_curved: bool, probe_layout: str
) -> None:
    """AirfoilStallAFCEnv passes Gymnasium check_env across backends, Bouzidi, and layouts."""
    kw = _tiny_kwargs(
        backend,
        use_curved_boundary=use_curved,
        probe_layout=probe_layout,
        history_len=1 if probe_layout == "surface" else 2,
    )
    env = AirfoilStallAFCEnv(**kw)  # type: ignore[arg-type]
    check_env(env, skip_render_check=True)

    obs, info = env.reset(seed=11)
    assert obs.dtype == np.float32
    assert info["use_curved_boundary"] is use_curved
    expected_keys = {
        "cl_mean",
        "cd_mean",
        "cl_rms",
        "lift_to_drag",
        "cl_baseline",
        "cd_baseline",
        "ld_baseline",
        "cl_gain_pct",
        "drag_reduction_pct",
        "ld_gain_pct",
        "jet_action",
        "use_curved_boundary",
        "diverged",
        "step_count",
    }
    assert expected_keys.issubset(info.keys())
    if probe_layout == "surface":
        assert env.probes.fields == ("pressure",)
    else:
        assert env.probes.fields == ("pressure", "ux", "uy")

    obs2, rew, term, trunc, info2 = env.step(np.array([0.4], dtype=np.float32))
    assert obs2.shape == obs.shape and np.all(np.isfinite(obs2))
    assert np.isfinite(rew) and not term and not trunc
    assert info2["jet_action"] == pytest.approx(0.4, abs=1e-6)


def test_single_env_full_field_and_render_rgb() -> None:
    kw = _tiny_kwargs("cpu", obs_mode="full_field", render_mode="rgb_array")
    env = AirfoilStallAFCEnv(**kw)  # type: ignore[arg-type]
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["flow"].shape == (4, 64, 120)
    assert obs["state"].shape == (1,)
    env.step(np.array([0.6], dtype=np.float32))
    frame = env.render()
    assert frame is not None and frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("use_curved", [True, False])
def test_dsja_exact_discrete_znmf_mass_conservation(backend: str, use_curved: bool) -> None:
    """Exact discrete Ladd/Bouzidi ZNMF balance keeps relative mass drift < 5e-5 over 100 steps."""
    nx, ny, chord = 320, 160, 48.0
    x_pivot, y_pivot = 0.30 * nx, 0.5 * (ny - 1)
    params = AirfoilParams(m=0.0, p=0.4, t=0.15, alpha_deg=20.0)
    mask = naca4_mask(nx, ny, chord, x_pivot, y_pivot, params)
    spec, curved = build_znmf_airfoil_dsja(
        mask,
        chord,
        x_pivot,
        y_pivot,
        params,
        (0.06, 0.16),
        (0.20, 0.30),
        v_jet_max=0.08,
        use_curved_boundary=use_curved,
        periodic=True,
    )
    assert spec.discrete_flux_error < 1e-7

    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nu=0.04,
        u_inlet=0.0,
        boundary=BoundaryCondition.Periodic,
        collision=CollisionModel.RR,
    )
    solver = create_solver(backend, cfg)
    solver.set_obstacle_mask(mask)
    if curved is not None:
        coords, dirs, qs = curved
        solver.set_curved_boundary_links(coords, dirs, qs)
    solver.reset()

    fluid = mask == 0
    m0 = float(solver.density()[fluid].sum())

    # Single step from uniform rest: exact discrete ZNMF mass injection vanishes identically.
    solver.set_wall_velocity_cells(spec.flat_indices, spec.ux_unit, spec.uy_unit)
    solver.step(1)
    m1 = float(solver.density()[fluid].sum())
    assert abs(m1 - m0) / m0 < 1e-6

    # 100 steps constant actuation (a = +1.0)
    solver.step(99)
    m_const = float(solver.density()[fluid].sum())
    assert abs(m_const - m0) / m0 < 5e-5

    # 100 steps alternating sinusoidal actuation
    for k in range(100):
        a = np.float32(np.sin(2.0 * np.pi * k / 20.0))
        solver.set_wall_velocity_cells(spec.flat_indices, a * spec.ux_unit, a * spec.uy_unit)
        solver.step(1)
    m_osc = float(solver.density()[fluid].sum())
    assert abs(m_osc - m0) / m0 < 5e-5


@pytest.mark.parametrize("backend", BACKENDS)
def test_vectorized_parity_against_four_single_envs_with_bouzidi(backend: str) -> None:
    """B=4 VectorizedAirfoilStallAFCEnv matches 4 single AirfoilStallAFCEnvs with Bouzidi ON."""
    batch = 4
    kw = _tiny_kwargs(backend, use_curved_boundary=True, probe_layout="wake")
    vec = VectorizedAirfoilStallAFCEnv(num_envs=batch, **kw)  # type: ignore[arg-type]
    singles = [AirfoilStallAFCEnv(**kw) for _ in range(batch)]  # type: ignore[arg-type]

    vec_obs, vec_info = vec.reset(seed=0)
    s_obs = [s.reset(seed=0)[0] for s in singles]
    assert vec_obs.shape == (batch, vec.single_observation_space.shape[0])
    assert vec_info["use_curved_boundary"] is True
    assert vec.cl_baseline == pytest.approx(singles[0].cl_baseline, abs=1e-4)
    assert vec.cd_baseline == pytest.approx(singles[0].cd_baseline, abs=1e-4)
    for b in range(batch):
        np.testing.assert_allclose(vec_obs[b], s_obs[b], atol=1e-4, rtol=0.0)

    rng = np.random.default_rng(77)
    for _ in range(4):
        actions = rng.uniform(-0.85, 0.85, size=(batch, 1)).astype(np.float32)
        v_obs, v_rew, v_term, v_trunc, v_info = vec.step(actions)
        assert not np.any(v_term) and not np.any(v_trunc)
        for b in range(batch):
            so, sr, sterm, strunc, sinfo = singles[b].step(actions[b])
            assert bool(v_term[b]) == sterm and bool(v_trunc[b]) == strunc
            np.testing.assert_allclose(v_obs[b], so, atol=1e-4, rtol=0.0)
            assert float(v_rew[b]) == pytest.approx(sr, abs=1e-4)
            assert float(v_info["cl_mean"][b]) == pytest.approx(sinfo["cl_mean"], abs=1e-4)
            assert float(v_info["cd_mean"][b]) == pytest.approx(sinfo["cd_mean"], abs=1e-4)
            assert float(v_info["lift_to_drag"][b]) == pytest.approx(
                sinfo["lift_to_drag"], abs=1e-4
            )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("probe_layout", ["wake", "surface"])
def test_gpu_native_dlpack_and_flow_tensors_match_numpy(
    backend: str, probe_layout: str
) -> None:
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    if backend == "cuda" and not HAS_TORCH_CUDA:
        pytest.skip("PyTorch CUDA not available")

    batch = 4
    kw = _tiny_kwargs(
        backend,
        probe_layout=probe_layout,
        history_len=1 if probe_layout == "surface" else 2,
    )
    env_np = VectorizedAirfoilStallAFCEnv(num_envs=batch, **kw)  # type: ignore[arg-type]
    env_gpu = VectorizedAirfoilStallAFCEnv(num_envs=batch, **kw)  # type: ignore[arg-type]

    obs_np, _ = env_np.reset(seed=5)
    obs_gpu, _ = env_gpu.reset_gpu(seed=5)
    assert obs_gpu.shape == obs_np.shape
    if backend == "cuda":
        assert obs_gpu.is_cuda
    np.testing.assert_allclose(obs_gpu.cpu().numpy(), obs_np, atol=1e-5, rtol=0.0)

    # Verify both 4D batched and 3D single DLPack zero-copy flow tensors.
    flow_b = env_gpu.flow_gpu_tensor()
    assert flow_b.shape == (batch, 3, int(kw["ny"]), int(kw["nx"]))  # type: ignore[arg-type]
    if backend == "cuda":
        assert flow_b.is_cuda
        rho_v = env_gpu._solver.density_device()
        assert torch.from_dlpack(rho_v).data_ptr() == rho_v.data_ptr

    single = AirfoilStallAFCEnv(**kw)  # type: ignore[arg-type]
    single.reset(seed=5)
    flow_s = single.flow_gpu_tensor()
    assert flow_s.shape == (3, int(kw["ny"]), int(kw["nx"]))  # type: ignore[arg-type]
    if backend == "cuda":
        assert flow_s.is_cuda

    rng = np.random.default_rng(19)
    for _ in range(6):  # Crosses max_steps=5 to verify GPU SAME_STEP autoreset + final_obs_gpu.
        acts_np = rng.uniform(-0.7, 0.7, size=(batch, 1)).astype(np.float32)
        acts_t = torch.as_tensor(acts_np, device=obs_gpu.device)
        o_np, r_np, term_np, trunc_np, info_np = env_np.step(acts_np)
        o_gpu, r_gpu, term_gpu, trunc_gpu, info_gpu = env_gpu.step_gpu(acts_t)
        np.testing.assert_allclose(o_gpu.cpu().numpy(), o_np, atol=1e-5, rtol=0.0)
        np.testing.assert_allclose(r_gpu.cpu().numpy(), r_np, atol=1e-5, rtol=0.0)
        np.testing.assert_array_equal(term_gpu.cpu().numpy(), term_np)
        np.testing.assert_array_equal(trunc_gpu.cpu().numpy(), trunc_np)
        if "final_obs" in info_np:
            assert "final_obs_gpu" in info_gpu
            np.testing.assert_allclose(
                info_gpu["final_obs_gpu"].cpu().numpy(), info_np["final_obs"], atol=1e-5, rtol=0.0
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_selective_snapshot_autoreset_and_single_slot_divergence_isolation(backend: str) -> None:
    """Selective SAME_STEP autoreset and single-slot divergence preserve healthy slots."""
    batch = 4
    kw = _tiny_kwargs(backend, max_steps=3)
    env = VectorizedAirfoilStallAFCEnv(num_envs=batch, **kw)  # type: ignore[arg-type]
    init_obs, _ = env.reset(seed=0)

    env._ep_steps[:] = np.array([0, 0, 2, 0], dtype=np.int64)
    actions = np.array([[0.2], [-0.3], [0.5], [0.1]], dtype=np.float32)
    obs, _, term, trunc, info = env.step(actions)
    assert trunc.tolist() == [False, False, True, False]
    assert not np.any(term)
    assert info["final_mask"].tolist() == [False, False, True, False]
    np.testing.assert_allclose(obs[2], init_obs[2], atol=1e-5, rtol=0.0)
    assert float(obs[2, -1]) == 0.0
    assert float(info["final_obs"][2, -1]) == pytest.approx(0.5, abs=1e-6)
    assert env._ep_steps.tolist() == [1, 1, 0, 1]

    # Trigger isolated divergence ONLY on slot 1 while keeping shared Bouzidi topology intact.
    div_kw = _tiny_kwargs(
        backend,
        smagorinsky_cs=0.0,
        reynolds=20000.0,
        sponge_width=0,
        sponge_strength=0.0,
        max_steps=50,
    )
    div_env = VectorizedAirfoilStallAFCEnv(num_envs=batch, **div_kw)  # type: ignore[arg-type]
    ref_env = VectorizedAirfoilStallAFCEnv(num_envs=batch, **div_kw)  # type: ignore[arg-type]
    div_env.reset(seed=0)
    ref_env.reset(seed=0)

    n_jet = div_env._jets.flat_indices.size
    s1_n = div_env.slot1_coords.shape[0]
    bad_ux = np.zeros((batch, n_jet), dtype=np.float32)
    bad_uy = np.zeros((batch, n_jet), dtype=np.float32)
    bad_ux[1, :s1_n] = 0.49
    bad_ux[1, s1_n:] = -0.49
    div_env._solver.set_wall_velocity_cells_batched(div_env._jets.flat_indices, bad_ux, bad_uy)
    slot1_only = np.array([False, True, False, False])
    for _ in range(25):
        if div_env._solver.diverged_flags()[1]:
            break
        div_env._solver.step_masked(slot1_only, 40)
    assert div_env._solver.diverged_flags().tolist() == [False, True, False, False]

    # Next step terminates + resets ONLY slot 1; healthy slots match ref_env bit-for-bit.
    step_act = np.array([[0.1], [0.0], [-0.1], [0.2]], dtype=np.float32)
    o_div, r_div, term_div, trunc_div, info_div = div_env.step(step_act)
    o_ref, r_ref, _, _, _ = ref_env.step(step_act)
    assert term_div.tolist() == [False, True, False, False]
    assert not np.any(trunc_div)
    assert float(r_div[1]) == pytest.approx(-20.0)
    assert info_div["diverged"].tolist() == [False, True, False, False]
    assert np.all(np.isfinite(o_div))
    for b in (0, 2, 3):
        np.testing.assert_allclose(o_div[b], o_ref[b], atol=1e-5, rtol=0.0)
        assert float(r_div[b]) == pytest.approx(float(r_ref[b]), abs=1e-5)
    # Slot 1 was auto-reset via same-topology snapshot and is healthy again.
    assert div_env._solver.diverged_flags().tolist() == [False, False, False, False]
    assert div_env._ep_steps.tolist() == [1, 0, 1, 1]


def test_import_aero_rl_zero_heavy_dependencies_guard() -> None:
    """Importing aero_rl + new airfoil stall APIs must never pull torch/matplotlib/PIL/scipy."""
    code = (
        "import sys, aero_rl\n"
        "assert hasattr(aero_rl, 'AirfoilStallAFCEnv')\n"
        "assert hasattr(aero_rl, 'VectorizedAirfoilStallAFCEnv')\n"
        "assert hasattr(aero_rl, 'airfoil_surface_probes')\n"
        "assert hasattr(aero_rl, 'airfoil_wake_probes')\n"
        "heavy = ('torch', 'stable_baselines3', 'matplotlib', 'PIL', 'pyvista', 'scipy')\n"
        "leaked = [m for m in heavy if m in sys.modules]\n"
        "assert not leaked, f'Heavy modules leaked on import aero_rl: {leaked}'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
