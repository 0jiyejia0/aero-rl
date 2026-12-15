"""Unit tests for v0.6b Surface Pressure POMDP, sensor noise, and GRU-PPO BPTT parity."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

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
EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


def _tiny_surface_kwargs(backend: str, **overrides: object) -> dict[str, object]:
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
        "probe_layout": "surface",
        "history_len": 1,
        "include_prev_action": True,
        "obs_noise_std": 0.0,
        "warmup_steps": 30,
        "baseline_window": 15,
        "n_substeps": 15,
        "ramp_chunks": 3,
        "force_sample_stride": 5,
        "max_steps": 4,
        "randomize_phase": False,
        "max_phase_steps": 0,
    }
    kw.update(overrides)
    return kw


@pytest.mark.parametrize("backend", BACKENDS)
def test_surface_layout_single_env_check_env_and_defaults(backend: str) -> None:
    env = CylinderAFCEnv(**_tiny_surface_kwargs(backend))  # type: ignore[arg-type]
    assert env.probes.fields == ("pressure",)
    assert env.probes.n_probes == 12
    assert env.observation_space.shape == (13,)  # 12 surface Cp + 1 prev_action
    check_env(env, skip_render_check=True)
    env.close()

    # Explicit probe_fields overrides the surface default ("pressure",).
    env_multi = CylinderAFCEnv(
        **_tiny_surface_kwargs(backend, probe_fields=("pressure", "ux"))  # type: ignore[arg-type]
    )
    assert env_multi.probes.fields == ("pressure", "ux")
    assert env_multi.observation_space.shape == (25,)
    env_multi.close()

    with pytest.raises(ValueError, match="probe_layout"):
        CylinderAFCEnv(**_tiny_surface_kwargs(backend, probe_layout="invalid"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="obs_noise_std"):
        CylinderAFCEnv(**_tiny_surface_kwargs(backend, obs_noise_std=-0.01))  # type: ignore[arg-type]


@pytest.mark.parametrize("backend", BACKENDS)
def test_surface_layout_vectorized_parity_and_dlpack(backend: str) -> None:
    batch = 4
    kw = _tiny_surface_kwargs(backend)
    vec = VectorizedCylinderAFCEnv(num_envs=batch, **kw)  # type: ignore[arg-type]
    singles = [CylinderAFCEnv(**kw) for _ in range(batch)]  # type: ignore[arg-type]
    assert vec.probes.fields == ("pressure",)
    assert vec.probes.n_probes == 12
    assert vec.single_observation_space.shape == (13,)

    v_obs, _ = vec.reset(seed=0)
    for b, s in enumerate(singles):
        so, _ = s.reset(seed=0)
        np.testing.assert_allclose(v_obs[b], so, atol=1e-5, rtol=0.0)

    rng = np.random.default_rng(7)
    for _ in range(3):
        acts = rng.uniform(-0.8, 0.8, size=(batch, 1)).astype(np.float32)
        v_obs, v_rew, _, _, _ = vec.step(acts)
        for b, s in enumerate(singles):
            so, sr, _, _, _ = s.step(acts[b])
            np.testing.assert_allclose(v_obs[b], so, atol=1e-4, rtol=0.0)
            assert float(v_rew[b]) == pytest.approx(sr, abs=1e-4)

    if HAS_TORCH and (backend != "cuda" or HAS_TORCH_CUDA):
        vec_gpu = VectorizedCylinderAFCEnv(num_envs=batch, **kw)  # type: ignore[arg-type]
        o_np, _ = vec.reset(seed=5)
        o_gpu, _ = vec_gpu.reset_gpu(seed=5)
        np.testing.assert_allclose(o_gpu.cpu().numpy(), o_np, atol=1e-5, rtol=0.0)
        for _ in range(5):  # Crosses max_steps=4 autoreset boundary.
            acts = rng.uniform(-0.7, 0.7, size=(batch, 1)).astype(np.float32)
            o_np, r_np, _, _, info_np = vec.step(acts)
            o_gpu, r_gpu, _, _, info_gpu = vec_gpu.step_gpu(
                torch.as_tensor(acts, device=o_gpu.device)
            )
            np.testing.assert_allclose(o_gpu.cpu().numpy(), o_np, atol=1e-5, rtol=0.0)
            np.testing.assert_allclose(r_gpu.cpu().numpy(), r_np, atol=1e-5, rtol=0.0)
            if "final_obs" in info_np:
                np.testing.assert_allclose(
                    info_gpu["final_obs_gpu"].cpu().numpy(),
                    info_np["final_obs"],
                    atol=1e-5,
                    rtol=0.0,
                )
        vec_gpu.close()

    vec.close()
    for s in singles:
        s.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_obs_noise_std_probe_only_and_seed_determinism(backend: str) -> None:
    # 1. Single-env CPU/CUDA noise perturbs probes only and is seed-reproducible.
    clean = CylinderAFCEnv(**_tiny_surface_kwargs(backend, obs_noise_std=0.0))  # type: ignore[arg-type]
    noisy_a = CylinderAFCEnv(**_tiny_surface_kwargs(backend, obs_noise_std=0.05))  # type: ignore[arg-type]
    noisy_b = CylinderAFCEnv(**_tiny_surface_kwargs(backend, obs_noise_std=0.05))  # type: ignore[arg-type]

    oc, _ = clean.reset(seed=42)
    oa, _ = noisy_a.reset(seed=42)
    ob, _ = noisy_b.reset(seed=42)
    np.testing.assert_array_equal(oa, ob)
    assert np.max(np.abs(oa[:-1] - oc[:-1])) > 1e-3
    assert oa[-1] == oc[-1] == 0.0

    for val in (0.35, -0.60, 0.25):
        act = np.array([val], dtype=np.float32)
        oc, *_ = clean.step(act)
        oa, *_ = noisy_a.step(act)
        ob, *_ = noisy_b.step(act)
        np.testing.assert_array_equal(oa, ob)
        assert np.max(np.abs(oa[:-1] - oc[:-1])) > 1e-3
        assert oa[-1] == oc[-1] == pytest.approx(val, abs=0.0)

    clean.close()
    noisy_a.close()
    noisy_b.close()

    # 2. Vectorized NumPy + GPU DLPack noise perturbs probes only and reproduces per seed.
    batch = 4
    v_clean = VectorizedCylinderAFCEnv(
        num_envs=batch, **_tiny_surface_kwargs(backend, obs_noise_std=0.0)  # type: ignore[arg-type]
    )
    v_noisy1 = VectorizedCylinderAFCEnv(
        num_envs=batch, **_tiny_surface_kwargs(backend, obs_noise_std=0.05)  # type: ignore[arg-type]
    )
    v_noisy2 = VectorizedCylinderAFCEnv(
        num_envs=batch, **_tiny_surface_kwargs(backend, obs_noise_std=0.05)  # type: ignore[arg-type]
    )
    acts = np.array([[0.2], [-0.4], [0.6], [-0.1]], dtype=np.float32)

    oc_v, _ = v_clean.reset(seed=17)
    o1_v, _ = v_noisy1.reset(seed=17)
    o2_v, _ = v_noisy2.reset(seed=17)
    np.testing.assert_array_equal(o1_v, o2_v)
    assert np.all(np.max(np.abs(o1_v[:, :-1] - oc_v[:, :-1]), axis=1) > 1e-3)
    np.testing.assert_array_equal(o1_v[:, -1], oc_v[:, -1])

    for _ in range(4):  # Step 4 triggers truncation + final_obs.
        oc_v, _, _, _, info_c = v_clean.step(acts)
        o1_v, _, _, _, info_1 = v_noisy1.step(acts)
        o2_v, _, _, _, info_2 = v_noisy2.step(acts)
        np.testing.assert_array_equal(o1_v, o2_v)
        assert np.all(np.max(np.abs(o1_v[:, :-1] - oc_v[:, :-1]), axis=1) > 1e-3)
        np.testing.assert_array_equal(o1_v[:, -1], oc_v[:, -1])
        if "final_obs" in info_1:
            np.testing.assert_array_equal(info_1["final_obs"], info_2["final_obs"])
            np.testing.assert_array_equal(info_1["final_obs"][:, -1], info_c["final_obs"][:, -1])

    if HAS_TORCH and (backend != "cuda" or HAS_TORCH_CUDA):
        oc_g, _ = v_clean.reset_gpu(seed=19)
        o1_g, _ = v_noisy1.reset_gpu(seed=19)
        o2_g, _ = v_noisy2.reset_gpu(seed=19)
        torch.testing.assert_close(o1_g, o2_g, atol=0.0, rtol=0.0)
        assert float(torch.max(torch.abs(o1_g[:, :-1] - oc_g[:, :-1]))) > 1e-3
        torch.testing.assert_close(o1_g[:, -1], oc_g[:, -1], atol=0.0, rtol=0.0)

        acts_t = torch.as_tensor(acts, device=o1_g.device)
        for _ in range(4):
            oc_g, _, _, _, info_cg = v_clean.step_gpu(acts_t)
            o1_g, _, _, _, info_1g = v_noisy1.step_gpu(acts_t)
            o2_g, _, _, _, info_2g = v_noisy2.step_gpu(acts_t)
            torch.testing.assert_close(o1_g, o2_g, atol=0.0, rtol=0.0)
            assert float(torch.max(torch.abs(o1_g[:, :-1] - oc_g[:, :-1]))) > 1e-3
            torch.testing.assert_close(o1_g[:, -1], oc_g[:, -1], atol=0.0, rtol=0.0)
            if "final_obs_gpu" in info_1g:
                torch.testing.assert_close(
                    info_1g["final_obs_gpu"], info_2g["final_obs_gpu"], atol=0.0, rtol=0.0
                )
                torch.testing.assert_close(
                    info_1g["final_obs_gpu"][:, -1],
                    info_cg["final_obs_gpu"][:, -1],
                    atol=0.0,
                    rtol=0.0,
                )

        # Different seed produces distinct GPU sensor noise realization.
        o3_g, _ = v_noisy2.reset_gpu(seed=23)
        o1_reset, _ = v_noisy1.reset_gpu(seed=19)
        assert float(torch.max(torch.abs(o1_reset[:, :-1] - o3_g[:, :-1]))) > 1e-3

    v_clean.close()
    v_noisy1.close()
    v_noisy2.close()


@pytest.mark.parametrize(
    "device_str",
    ["cpu"] + (["cuda"] if HAS_TORCH_CUDA else []),
)
def test_gru_evaluate_sequence_matches_step_by_step_with_resets(device_str: str) -> None:
    """BPTT sequence unroll must match step-by-step recurrence across staggered episode resets."""
    if not HAS_TORCH:
        pytest.skip("PyTorch not installed")
    if str(EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLES_DIR))
    from train_afc_recurrent import ActorCriticGRU

    device = torch.device(device_str)
    torch.manual_seed(123)
    t_steps, batch, obs_dim, hidden_size = 14, 4, 13, 32
    agent = ActorCriticGRU(obs_dim=obs_dim, hidden_size=hidden_size).to(device)

    obs_seq = torch.randn((t_steps, batch, obs_dim), device=device, requires_grad=True)
    act_seq = torch.randn((t_steps, batch, 1), device=device)
    init_h = torch.randn((2, batch, hidden_size), device=device)

    # Staggered resets: t=0 partial reset, consecutive resets at t=5 & t=6, last-step reset t=13,
    # and slot 3 with zero resets throughout the entire rollout.
    ep_starts = torch.zeros((t_steps, batch), device=device)
    ep_starts[0, 0] = 1.0
    ep_starts[3, 1] = 1.0
    ep_starts[5, 2] = 1.0
    ep_starts[6, 2] = 1.0
    ep_starts[9, 0] = 1.0
    ep_starts[13, 1] = 1.0

    # Reference step-by-step rollout semantics.
    with torch.no_grad():
        h_ref = init_h.clone()
        lp_list, ent_list, val_list = [], [], []
        for t in range(t_steps):
            h_ref = h_ref * (1.0 - ep_starts[t]).view(1, batch, 1)
            _, lp_t, ent_t, val_t, h_ref = agent.step(obs_seq[t].detach(), h_ref, act_seq[t])
            lp_list.append(lp_t)
            ent_list.append(ent_t)
            val_list.append(val_t)
        lp_ref = torch.stack(lp_list, dim=0)
        ent_ref = torch.stack(ent_list, dim=0)
        val_ref = torch.stack(val_list, dim=0)

    seq_lp, seq_ent, seq_val, seq_h = agent.evaluate_sequence(obs_seq, act_seq, ep_starts, init_h)
    torch.testing.assert_close(seq_lp, lp_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(seq_ent, ent_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(seq_val, val_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(seq_h, h_ref, atol=1e-5, rtol=1e-5)

    # Verify zero cross-episode gradient leakage: loss after reset at t=9 for env 0
    # must produce ZERO gradient on observations before t=9 for env 0.
    loss_after_reset = seq_val[9:, 0].sum() + seq_lp[9:, 0].sum()
    loss_after_reset.backward()
    assert obs_seq.grad is not None
    assert float(torch.max(torch.abs(obs_seq.grad[:9, 0]))) == 0.0
    assert float(torch.max(torch.abs(obs_seq.grad[9:, 0]))) > 0.0


def test_core_import_zero_heavy_deps_after_surface_pomdp() -> None:
    code = (
        "import sys, numpy as np, aero_rl\n"
        "mask = aero_rl.cylinder_mask(64, 32, 16.0, 15.5, 4.0)\n"
        "pts = aero_rl.cylinder_surface_probes(64, 32, 16.0, 15.5, 8.0, mask)\n"
        "assert pts.shape == (12, 2)\n"
        "heavy = ['torch', 'stable_baselines3', 'matplotlib', 'PIL', 'pyvista', 'scipy']\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'Unexpected heavy imports: {loaded}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
