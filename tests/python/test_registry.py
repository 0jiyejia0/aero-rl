"""Tests for Gymnasium `gym.make("AeroRL/...")` and `make_vec` environment registration."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import aero_rl
from aero_rl import (
    REGISTERED_ENV_IDS,
    VectorizedAirfoilStallAFCEnv,
    VectorizedCylinderAFCEnv,
    list_registered_envs,
    register_envs,
)

# Compact pure-CPU kwargs so every registered environment can be instantiated and stepped cleanly.
_SMOKE_KWARGS: dict[str, dict[str, Any]] = {
    "AeroRL/AirfoilOpt-v0": {
        "nx": 64,
        "ny": 32,
        "chord": 12.0,
        "u_inlet": 0.05,
        "reynolds": 60.0,
        "warmup_steps": 6,
        "n_substeps": 4,
        "force_avg_window": 3,
        "max_steps": 2,
        "backend": "cpu",
    },
    "AeroRL/AirfoilOptCST-v0": {
        "nx": 64,
        "ny": 32,
        "chord": 12.0,
        "u_inlet": 0.05,
        "reynolds": 60.0,
        "warmup_steps": 6,
        "n_substeps": 4,
        "force_avg_window": 3,
        "max_steps": 2,
        "backend": "cpu",
    },
    "AeroRL/WakeControl-v0": {
        "nx": 64,
        "ny": 32,
        "diameter": 6.0,
        "u_inlet": 0.05,
        "reynolds": 60.0,
        "warmup_steps": 6,
        "n_substeps": 4,
        "force_avg_window": 3,
        "force_sample_stride": 1,
        "max_steps": 2,
        "backend": "cpu",
    },
    "AeroRL/CylinderAFC-v0": {
        "nx": 64,
        "ny": 32,
        "diameter": 6.0,
        "u_inlet": 0.05,
        "reynolds": 60.0,
        "sponge_width": 8,
        "warmup_steps": 8,
        "baseline_window": 4,
        "n_substeps": 4,
        "ramp_chunks": 2,
        "force_sample_stride": 2,
        "max_steps": 2,
        "randomize_phase": False,
        "backend": "cpu",
    },
    "AeroRL/CylinderAFCSurface-v0": {
        "nx": 64,
        "ny": 32,
        "diameter": 6.0,
        "u_inlet": 0.05,
        "reynolds": 60.0,
        "sponge_width": 8,
        "warmup_steps": 8,
        "baseline_window": 4,
        "n_substeps": 4,
        "ramp_chunks": 2,
        "force_sample_stride": 2,
        "max_steps": 2,
        "randomize_phase": False,
        "backend": "cpu",
    },
    "AeroRL/AirfoilStallAFC-v0": {
        "nx": 80,
        "ny": 40,
        "chord": 16.0,
        "u_inlet": 0.05,
        "reynolds": 200.0,
        "sponge_width": 8,
        "warmup_steps": 8,
        "baseline_window": 4,
        "n_substeps": 6,
        "ramp_chunks": 2,
        "force_sample_stride": 2,
        "max_steps": 2,
        "randomize_phase": False,
        "backend": "cpu",
    },
    "AeroRL/AirfoilStallAFCSurface-v0": {
        "nx": 80,
        "ny": 40,
        "chord": 16.0,
        "u_inlet": 0.05,
        "reynolds": 200.0,
        "sponge_width": 8,
        "warmup_steps": 8,
        "baseline_window": 4,
        "n_substeps": 6,
        "ramp_chunks": 2,
        "force_sample_stride": 2,
        "max_steps": 2,
        "randomize_phase": False,
        "backend": "cpu",
    },
    "AeroRL/Wing3DOpt-v0": {
        "nx": 32,
        "ny": 16,
        "nz": 16,
        "mean_chord": 8.0,
        "span": 10.0,
        "u_inlet": 0.05,
        "reynolds": 60.0,
        "warmup_steps": 4,
        "n_substeps": 3,
        "force_avg_window": 2,
        "force_sample_stride": 1,
        "max_steps": 2,
        "backend": "cpu",
    },
    "AeroRL/Sphere3DAFC-v0": {
        "nx": 32,
        "ny": 16,
        "nz": 16,
        "diameter": 6.0,
        "u_inlet": 0.05,
        "reynolds": 80.0,
        "sponge_width": 4,
        "warmup_steps": 6,
        "baseline_window": 3,
        "n_substeps": 4,
        "ramp_chunks": 2,
        "force_sample_stride": 2,
        "max_steps": 2,
        "randomize_phase": False,
        "backend": "cpu",
    },
    "AeroRL/STLShapeOpt-v0": {
        "nx": 36,
        "ny": 16,
        "nz": 18,
        "target_length": 12.0,
        "u_inlet": 0.05,
        "reynolds": 120.0,
        "sponge_width": 4,
        "warmup_steps": 4,
        "n_substeps": 4,
        "force_avg_window": 2,
        "force_sample_stride": 2,
        "max_steps": 2,
        "use_curved_boundary": False,
        "backend": "cpu",
    },
}


def test_registry_ids_complete_and_idempotent() -> None:
    ids1 = register_envs()
    ids2 = list_registered_envs()
    assert ids1 == REGISTERED_ENV_IDS
    assert ids2 == REGISTERED_ENV_IDS
    assert set(REGISTERED_ENV_IDS) == set(_SMOKE_KWARGS.keys())
    for env_id in REGISTERED_ENV_IDS:
        assert env_id in gym.registry


@pytest.mark.parametrize("env_id", REGISTERED_ENV_IDS)
def test_gym_make_all_registered_envs(env_id: str) -> None:
    env = gym.make(env_id, **_SMOKE_KWARGS[env_id])
    try:
        assert env.spec is not None and env.spec.id == env_id
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert isinstance(info, dict)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        obs2, reward, terminated, truncated, info2 = env.step(action)
        assert env.observation_space.contains(obs2)
        assert np.isfinite(reward)
        assert not terminated
        assert not truncated
        assert isinstance(info2, dict)
    finally:
        env.close()


def test_gym_make_passes_check_env_with_spec() -> None:
    env = gym.make("AeroRL/AirfoilOptCST-v0", **_SMOKE_KWARGS["AeroRL/AirfoilOptCST-v0"])
    try:
        check_env(env.unwrapped, skip_render_check=True)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("env_id", "expected_cls"),
    [
        ("AeroRL/CylinderAFC-v0", VectorizedCylinderAFCEnv),
        ("AeroRL/CylinderAFCSurface-v0", VectorizedCylinderAFCEnv),
        ("AeroRL/AirfoilStallAFC-v0", VectorizedAirfoilStallAFCEnv),
        ("AeroRL/AirfoilStallAFCSurface-v0", VectorizedAirfoilStallAFCEnv),
    ],
)
def test_gym_make_vec_uses_native_batched_entry_points(env_id: str, expected_cls: type) -> None:
    vec = gym.make_vec(
        env_id,
        num_envs=2,
        vectorization_mode="vector_entry_point",
        **_SMOKE_KWARGS[env_id],
    )
    try:
        assert isinstance(vec, expected_cls)
        obs, info = vec.reset(seed=0)
        assert obs.shape[0] == 2
        assert isinstance(info, dict)
        acts = np.zeros(vec.action_space.shape, dtype=np.float32)
        obs2, rewards, term, trunc, _ = vec.step(acts)
        assert obs2.shape == obs.shape
        assert rewards.shape == (2,) and np.all(np.isfinite(rewards))
        assert not np.any(term) and not np.any(trunc)
    finally:
        vec.close()


def test_registry_preserves_zero_heavy_imports_in_fresh_subprocess() -> None:
    code = (
        "import sys, gymnasium as gym, aero_rl; "
        "env = gym.make('AeroRL/AirfoilOpt-v0', nx=48, ny=24, chord=10.0, u_inlet=0.05, "
        "reynolds=60.0, warmup_steps=4, n_substeps=3, force_avg_window=2, max_steps=2); "
        "env.reset(seed=0); env.close(); "
        "banned = {'torch', 'stable_baselines3', 'matplotlib', 'PIL', 'pyvista', 'scipy'}; "
        "loaded = banned & set(sys.modules); "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'; "
        "assert aero_rl.__version__ == '1.0.0'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "AeroRL/AirfoilOpt-v0" in aero_rl.REGISTERED_ENV_IDS
