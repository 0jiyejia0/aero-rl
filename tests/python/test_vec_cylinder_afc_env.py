"""Unit tests for VectorizedCylinderAFCEnv: single-env parity, GPU-Native DLPack, autoreset."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from aero_rl import CylinderAFCEnv, VectorizedCylinderAFCEnv, available_backends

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
        "nx": 80,
        "ny": 32,
        "diameter": 8.0,
        "u_inlet": 0.06,
        "reynolds": 80.0,
        "backend": backend,
        "sponge_width": 8,
        "sponge_strength": 0.4,
        "smagorinsky_cs": 0.0,
        "history_len": 2,
        "include_prev_action": True,
        "warmup_steps": 30,
        "baseline_window": 15,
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
def test_vectorized_parity_against_four_single_envs(backend: str) -> None:
    """B=4 VectorizedCylinderAFCEnv must match 4 independent CylinderAFCEnvs step-for-step."""
    batch = 4
    kw = _tiny_kwargs(backend, smagorinsky_cs=0.14)
    vec = VectorizedCylinderAFCEnv(num_envs=batch, **kw)  # type: ignore[arg-type]
    singles = [CylinderAFCEnv(**kw) for _ in range(batch)]  # type: ignore[arg-type]

    vec_obs, vec_info = vec.reset(seed=0)
    s_obs_list = []
    for s in singles:
        so, _ = s.reset(seed=0)
        s_obs_list.append(so)

    assert vec_obs.shape == (batch, vec.single_observation_space.shape[0])
    assert vec.cd_baseline == pytest.approx(singles[0].cd_baseline, abs=1e-5)
    assert vec.cl_rms_baseline == pytest.approx(singles[0].cl_rms_baseline, abs=1e-5)
    for b in range(batch):
        np.testing.assert_allclose(vec_obs[b], s_obs_list[b], atol=1e-5, rtol=0.0)

    rng = np.random.default_rng(123)
    for step_idx in range(4):
        actions = rng.uniform(-0.8, 0.8, size=(batch, 1)).astype(np.float32)
        v_obs, v_rew, v_term, v_trunc, v_info = vec.step(actions)
        assert not np.any(v_term) and not np.any(v_trunc)
        for b in range(batch):
            s_obs, s_rew, s_term, s_trunc, s_info = singles[b].step(actions[b])
            assert bool(v_term[b]) == s_term and bool(v_trunc[b]) == s_trunc
            np.testing.assert_allclose(v_obs[b], s_obs, atol=1e-4, rtol=0.0)
            assert float(v_rew[b]) == pytest.approx(s_rew, abs=1e-4)
            assert float(v_info["cd_mean"][b]) == pytest.approx(s_info["cd_mean"], abs=1e-4)
            assert float(v_info["cl_mean"][b]) == pytest.approx(s_info["cl_mean"], abs=1e-4)
            assert float(v_info["cl_rms"][b]) == pytest.approx(s_info["cl_rms"], abs=1e-4)
        assert step_idx >= 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_gpu_native_dlpack_probes_match_numpy(backend: str) -> None:
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    if backend == "cuda" and not HAS_TORCH_CUDA:
        pytest.skip("PyTorch CUDA not available")

    batch = 4
    kw = _tiny_kwargs(backend)
    env_np = VectorizedCylinderAFCEnv(num_envs=batch, **kw)  # type: ignore[arg-type]
    env_gpu = VectorizedCylinderAFCEnv(num_envs=batch, **kw)  # type: ignore[arg-type]

    obs_np, _ = env_np.reset(seed=7)
    obs_gpu, _ = env_gpu.reset_gpu(seed=7)
    assert obs_gpu.shape == obs_np.shape
    if backend == "cuda":
        assert obs_gpu.is_cuda
    np.testing.assert_allclose(obs_gpu.cpu().numpy(), obs_np, atol=1e-5, rtol=0.0)

    flow_t = env_gpu.flow_gpu_tensor()
    assert flow_t.shape == (batch, 3, int(kw["ny"]), int(kw["nx"]))  # type: ignore[arg-type]
    if backend == "cuda":
        assert flow_t.is_cuda
        rho_view = env_gpu._solver.density_device()
        rho_dl = torch.from_dlpack(rho_view)
        assert rho_dl.data_ptr() == rho_view.data_ptr

    rng = np.random.default_rng(42)
    for _ in range(6):  # Crosses max_steps=5 to verify GPU SAME_STEP autoreset parity too!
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
def test_selective_autoreset_and_single_slot_divergence_isolation(backend: str) -> None:
    """Truncation and single-slot divergence must reset ONLY affected slots and preserve others."""
    batch = 4
    kw = _tiny_kwargs(backend, max_steps=3)
    env = VectorizedCylinderAFCEnv(num_envs=batch, **kw)  # type: ignore[arg-type]
    init_obs, _ = env.reset(seed=0)

    # Stagger episode step counter so ONLY slot 2 hits max_steps on the next step.
    env._ep_steps[:] = np.array([0, 0, 2, 0], dtype=np.int64)
    actions = np.array([[0.2], [-0.3], [0.5], [0.1]], dtype=np.float32)
    obs, rew, term, trunc, info = env.step(actions)
    assert trunc.tolist() == [False, False, True, False]
    assert not np.any(term)
    assert info["final_mask"].tolist() == [False, False, True, False]
    # Slot 2 reset back to snapshot initial observation (prev_action=0, tiled history).
    np.testing.assert_allclose(obs[2], init_obs[2], atol=1e-5, rtol=0.0)
    assert float(obs[2, -1]) == 0.0
    # Final obs recorded BEFORE reset retains slot 2's active action (+0.5).
    assert float(info["final_obs"][2, -1]) == pytest.approx(0.5, abs=1e-6)
    # Healthy slots 0, 1, 3 were NOT reset.
    assert env._ep_steps.tolist() == [1, 1, 0, 1]

    # Now isolate single-slot divergence on slot 1 using an opposing high-speed wall fault.
    div_env = VectorizedCylinderAFCEnv(
        num_envs=batch,
        nx=48,
        ny=24,
        diameter=6.0,
        u_inlet=0.03,
        reynolds=400.0,
        backend=backend,
        sponge_width=0,
        sponge_strength=0.0,
        smagorinsky_cs=0.0,
        history_len=2,
        warmup_steps=15,
        baseline_window=10,
        n_substeps=10,
        ramp_chunks=1,
        force_sample_stride=5,
        max_steps=50,
        randomize_phase=False,
        max_phase_steps=0,
    )
    ref_env = VectorizedCylinderAFCEnv(
        num_envs=batch,
        nx=48,
        ny=24,
        diameter=6.0,
        u_inlet=0.03,
        reynolds=400.0,
        backend=backend,
        sponge_width=0,
        sponge_strength=0.0,
        smagorinsky_cs=0.0,
        history_len=2,
        warmup_steps=15,
        baseline_window=10,
        n_substeps=10,
        ramp_chunks=1,
        force_sample_stride=5,
        max_steps=50,
        randomize_phase=False,
        max_phase_steps=0,
    )
    div_env.reset(seed=0)
    ref_env.reset(seed=0)

    # Inject opposing 0.49 jets into slot 1 ONLY so slot 1 diverges while 0, 2, 3 remain healthy.
    bad_mask = div_env.mask.copy()
    bad_mask[10:13, 30] = 1
    bad_mask[10:13, 32] = 1
    div_env._solver.set_obstacle_mask_env(1, bad_mask)
    # Also place matching solid markers at (11,30)/(11,32) on slots 0,2,3? Better: force slot 1
    # divergence directly by setting opposing high-speed wall velocities on slot 1's jet cells
    # after increasing speed via low-level solver call on shared jet cells (solid in all slots).
    jet_idx = div_env._jets.flat_indices
    k = jet_idx.size
    wux = np.zeros((batch, k), dtype=np.float32)
    wuy = np.zeros((batch, k), dtype=np.float32)
    wux[1, : k // 2] = 0.49
    wux[1, k // 2 :] = -0.49
    wuy[1, : k // 2] = 0.0
    wuy[1, k // 2 :] = 0.0
    # Wait: step only slot 1 with extreme jets until slot 1 flags diverged in the solver,
    # while slots 0, 2, 3 remain untouched!
    div_env._solver.set_wall_velocity_cells_batched(jet_idx, wux, wuy)
    slot1_only = np.array([False, True, False, False])
    for _ in range(12):
        if div_env._solver.diverged_flags()[1]:
            break
        div_env._solver.step_masked(slot1_only, 40)
    assert div_env._solver.diverged_flags().tolist() == [False, True, False, False]

    # Calling env.step() must give slot 1 penalty -20.0, terminated[1]=True, auto-restore slot 1
    # back to healthy snapshot, and keep healthy slots 0, 2, 3 identical to ref_env!
    gentle = np.array([[0.15], [0.0], [-0.2], [0.3]], dtype=np.float32)
    d_obs, d_rew, d_term, d_trunc, d_info = div_env.step(gentle)
    r_obs, r_rew, r_term, r_trunc, _ = ref_env.step(gentle)

    assert d_term.tolist() == [False, True, False, False]
    assert not np.any(d_trunc)
    assert float(d_rew[1]) == pytest.approx(-20.0)
    assert not div_env._solver.any_diverged()  # Slot 1 healed via restore_snapshot_masked!
    for b in (0, 2, 3):
        assert float(d_rew[b]) == pytest.approx(float(r_rew[b]), abs=1e-5)
        np.testing.assert_allclose(d_obs[b], r_obs[b], atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_random_phase_staggering_and_reproducibility(backend: str) -> None:
    kw = _tiny_kwargs(backend, randomize_phase=True, max_phase_steps=40)
    env = VectorizedCylinderAFCEnv(num_envs=4, **kw)  # type: ignore[arg-type]
    obs_a, info_a = env.reset(seed=99)
    counts_a = info_a["step_counts"].copy()
    # Staggered random phases should not all be identical.
    assert len(set(counts_a.tolist())) >= 2

    obs_b, info_b = env.reset(seed=99)
    np.testing.assert_array_equal(info_b["step_counts"], counts_a)
    np.testing.assert_allclose(obs_b, obs_a, atol=0.0, rtol=0.0)


def test_import_aero_rl_has_zero_heavy_dependencies() -> None:
    code = (
        "import sys, aero_rl; "
        "assert hasattr(aero_rl, 'VectorizedCylinderAFCEnv'); "
        "heavy = [m for m in ('torch', 'stable_baselines3', 'matplotlib', 'PIL', 'pyvista') "
        "if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
