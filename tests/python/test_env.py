"""Unit tests for AirfoilOptEnv Gymnasium compliance, memory ownership, and safety."""

from typing import Literal

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from aero_rl import AirfoilOptEnv, available_backends


def _make_fast_env(
    objective: Literal["lift_to_drag", "drag"] = "lift_to_drag",
    render_mode: Literal["rgb_array"] | None = None,
    randomize_init: bool = True,
) -> AirfoilOptEnv:
    return AirfoilOptEnv(
        nx=80,
        ny=32,
        chord=16.0,
        u_inlet=0.05,
        reynolds=80.0,
        objective=objective,
        warmup_steps=30,
        n_substeps=20,
        force_avg_window=10,
        max_steps=5,
        randomize_init=randomize_init,
        render_mode=render_mode,
    )


@pytest.mark.parametrize("objective", ["lift_to_drag", "drag"])
def test_check_env_both_objectives(objective: Literal["lift_to_drag", "drag"]) -> None:
    env = _make_fast_env(objective=objective, render_mode="rgb_array")
    check_env(env, skip_render_check=False)
    env.close()


def test_default_resolution_smoke_and_lift_sign() -> None:
    env = AirfoilOptEnv(
        warmup_steps=150,
        n_substeps=120,
        force_avg_window=60,
        randomize_init=False,
    )
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert not info["diverged"]

    # Pitch nose up (+alpha) and add positive camber -> positive drag and positive lift.
    action = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    for _ in range(3):
        obs, reward, terminated, truncated, info = env.step(action)
    assert not terminated and not truncated
    assert np.isfinite(reward)
    assert info["cd"] > 0.0
    assert info["cl"] > 0.0
    env.close()


def test_seed_reproducibility() -> None:
    env1 = _make_fast_env(objective="lift_to_drag")
    env2 = _make_fast_env(objective="lift_to_drag")

    obs1, info1 = env1.reset(seed=42)
    obs2, info2 = env2.reset(seed=42)
    assert np.array_equal(obs1["flow"], obs2["flow"])
    assert np.array_equal(obs1["params"], obs2["params"])
    assert info1["cd"] == info2["cd"]

    action = np.array([0.4, -0.2, 0.3, 0.7], dtype=np.float32)
    step1 = env1.step(action)
    step2 = env2.step(action)
    assert np.array_equal(step1[0]["flow"], step2[0]["flow"])
    assert np.array_equal(step1[0]["params"], step2[0]["params"])
    assert step1[1] == step2[1]
    assert step1[4]["cl"] == step2[4]["cl"]


def test_unavailable_backend_raises_value_error() -> None:
    if "cuda" not in available_backends():
        with pytest.raises(ValueError, match="CUDA"):
            AirfoilOptEnv(backend="cuda")
    with pytest.raises(ValueError, match="Unknown"):
        AirfoilOptEnv(backend="nonexistent")


def test_observation_owns_independent_memory() -> None:
    env = _make_fast_env(randomize_init=False)
    obs0, _ = env.reset(seed=7)

    assert obs0["flow"].flags.owndata and obs0["flow"].base is None
    assert obs0["params"].flags.owndata and obs0["params"].base is None
    flow0_snapshot = obs0["flow"].copy()
    params0_snapshot = obs0["params"].copy()

    action = np.array([1.0, 0.5, 1.0, 1.0], dtype=np.float32)
    obs1, _, _, _, _ = env.step(action)
    obs2, _, _, _, _ = env.step(action)

    # New observations must evolve while earlier observations remain completely untouched.
    assert not np.allclose(obs2["flow"], flow0_snapshot)
    assert not np.allclose(obs2["params"], params0_snapshot)
    assert np.array_equal(obs0["flow"], flow0_snapshot)
    assert np.array_equal(obs0["params"], params0_snapshot)
    assert obs1["flow"].flags.owndata and obs2["flow"].flags.owndata


def test_extreme_boundary_actions_respect_float64_bounds() -> None:
    env = _make_fast_env(randomize_init=False)
    env.reset(seed=0)
    # Repeatedly push parameters onto lower and upper physical bounds (regression for float32 0.08).
    for act_val in (-1.0, 1.0):
        action = np.full(4, act_val, dtype=np.float32)
        for _ in range(5):
            obs, reward, terminated, _, _ = env.step(action)
            assert not terminated and np.isfinite(reward)
            assert env.observation_space.contains(obs)
        env.reset(seed=0)


def test_render_mode_rgb_array_and_none() -> None:
    env_none = _make_fast_env(render_mode=None)
    env_none.reset(seed=1)
    assert env_none.render() is None

    env_rgb = _make_fast_env(render_mode="rgb_array")
    env_rgb.reset(seed=1)
    frame = env_rgb.render()
    assert frame is not None
    assert frame.ndim == 3 and frame.shape[2] == 3
    assert frame.dtype == np.uint8
    assert frame.flags.c_contiguous


def test_divergence_terminates_safely_with_finite_outputs() -> None:
    # Supersonic lattice velocity + near-zero viscosity reliably triggers LBM divergence.
    env = AirfoilOptEnv(
        nx=48,
        ny=24,
        chord=10.0,
        u_inlet=0.85,
        reynolds=50000.0,
        warmup_steps=5,
        n_substeps=150,
        force_avg_window=5,
        max_steps=5,
        randomize_init=False,
    )
    obs_init, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs_init)

    obs, reward, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))
    assert terminated is True
    assert truncated is False
    assert info["diverged"] is True
    assert np.isfinite(reward) and reward < -10.0
    assert np.all(np.isfinite(obs["flow"]))
    assert np.all(np.isfinite(obs["params"]))
    assert env.observation_space.contains(obs)
