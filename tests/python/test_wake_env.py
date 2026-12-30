"""Unit tests for cylinder_splitter_mask and WakeControlEnv (CPU & optional CUDA)."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    SplitterParams,
    WakeControlEnv,
    available_backends,
    create_solver,
    cylinder_mask,
    cylinder_splitter_mask,
)


def _make_fast_wake_env(
    backend: str = "cpu",
    randomize_init: bool = True,
    render_mode: str | None = None,
) -> WakeControlEnv:
    return WakeControlEnv(
        nx=96,
        ny=40,
        diameter=8.0,
        u_inlet=0.06,
        reynolds=90.0,
        backend=backend,
        warmup_steps=30,
        n_substeps=20,
        force_avg_window=10,
        force_sample_stride=2,
        max_steps=4,
        randomize_init=randomize_init,
        render_mode=render_mode,  # type: ignore[arg-type]
    )


def test_cylinder_splitter_mask_contract_and_guards() -> None:
    nx, ny, d = 320, 128, 20.0
    cx, cy = 0.20 * nx, 0.5 * (ny - 1) + 0.5
    bare = cylinder_mask(nx, ny, cx, cy, 0.5 * d)
    combined = cylinder_splitter_mask(
        nx, ny, cx, cy, d, params=SplitterParams(gap_ratio=0.5, length_ratio=2.0, angle_deg=5.0)
    )

    assert combined.shape == (ny, nx)
    assert combined.dtype == np.uint8
    assert combined.flags.c_contiguous
    assert set(np.unique(combined).tolist()) == {0, 1}
    assert combined.sum() > bare.sum()
    assert not combined[:2, :].any() and not combined[-2:, :].any()

    with pytest.raises(ValueError, match="gap_ratio"):
        cylinder_splitter_mask(nx, ny, cx, cy, d, params=SplitterParams(gap_ratio=0.05))
    with pytest.raises(ValueError, match="length_ratio"):
        cylinder_splitter_mask(nx, ny, cx, cy, d, params=SplitterParams(length_ratio=4.0))
    with pytest.raises(ValueError, match="margin"):
        cylinder_splitter_mask(80, 40, cx=55.0, cy=20.0, diameter=12.0, margin=2)


def test_wake_env_check_env_cpu_and_optional_cuda() -> None:
    for backend in available_backends():
        env = _make_fast_wake_env(backend=backend, render_mode="rgb_array")
        check_env(env, skip_render_check=False)
        env.close()


def test_wake_env_seed_reproducibility_and_invalid_backend() -> None:
    env1 = _make_fast_wake_env(backend="cpu")
    env2 = _make_fast_wake_env(backend="cpu")

    obs1, info1 = env1.reset(seed=123)
    obs2, info2 = env2.reset(seed=123)
    assert np.array_equal(obs1["flow"], obs2["flow"])
    assert np.array_equal(obs1["params"], obs2["params"])
    assert info1["cd_mean"] == info2["cd_mean"]

    act = np.array([-0.4, 0.6, 0.3], dtype=np.float32)
    step1 = env1.step(act)
    step2 = env2.step(act)
    assert np.array_equal(step1[0]["flow"], step2[0]["flow"])
    assert step1[1] == step2[1]
    assert step1[4]["cl_rms"] == step2[4]["cl_rms"]

    if "cuda" not in available_backends():
        with pytest.raises(ValueError, match="CUDA"):
            WakeControlEnv(backend="cuda")
    with pytest.raises(ValueError, match="Unknown"):
        WakeControlEnv(backend="unknown")


def test_wake_env_owned_observations_and_extreme_bounds() -> None:
    env = _make_fast_wake_env(randomize_init=False)
    obs0, _ = env.reset(seed=5)
    assert obs0["flow"].flags.owndata and obs0["flow"].base is None
    assert obs0["params"].flags.owndata and obs0["params"].base is None
    flow0_snap = obs0["flow"].copy()
    params0_snap = obs0["params"].copy()

    for act_val in (-1.0, 1.0):
        action = np.full(3, act_val, dtype=np.float32)
        for _ in range(4):
            obs, reward, terminated, _, info = env.step(action)
            assert not terminated and np.isfinite(reward)
            assert np.isfinite(info["cd_mean"]) and info["cl_rms"] >= 0.0
            assert env.observation_space.contains(obs)
        env.reset(seed=5)

    assert np.array_equal(obs0["flow"], flow0_snap)
    assert np.array_equal(obs0["params"], params0_snap)


def test_wake_env_divergence_terminates_safely() -> None:
    env = WakeControlEnv(
        nx=64,
        ny=32,
        diameter=8.0,
        u_inlet=0.85,
        reynolds=50000.0,
        warmup_steps=5,
        n_substeps=150,
        force_avg_window=5,
        force_sample_stride=1,
        max_steps=4,
        randomize_init=False,
    )
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
    assert terminated is True and truncated is False
    assert info["diverged"] is True
    assert np.isfinite(reward) and reward < -10.0
    assert np.all(np.isfinite(obs["flow"])) and env.observation_space.contains(obs)


def test_uncontrolled_karman_vortex_shedding_onset() -> None:
    has_cuda = "cuda" in available_backends()
    u_inlet = 0.08
    if has_cuda:
        backend = "cuda"
        nx, ny, d = 320, 128, 20.0
        warmup, sample = 10000, 2000
        reynolds = 100.0
        sponge_width, sponge_strength = 0, 0.0
    else:
        backend = "cpu"
        nx, ny, d = 160, 64, 12.0
        warmup, sample = 4500, 1200
        reynolds = 120.0
        # Damp acoustic reflections from the compact Zou-He east outlet on the 160x64 CPU grid.
        sponge_width, sponge_strength = 20, 0.5

    cfg = SolverConfig(
        nx=nx, ny=ny, nu=(u_inlet * d) / reynolds, u_inlet=u_inlet, rho0=1.0,
        collision=CollisionModel.TRT, trt_magic=0.25,
        boundary=BoundaryCondition.ChannelFreeSlip,
        sponge_width=sponge_width, sponge_strength=sponge_strength,
    )
    solver = create_solver(backend, cfg)
    mask = cylinder_mask(nx, ny, cx=0.20 * nx, cy=0.5 * (ny - 1) + 0.5, radius=0.5 * d)
    solver.set_obstacle_mask(mask)
    solver.reset()
    solver.step(warmup)

    q_inf = 0.5 * (u_inlet**2) * d
    cds, cls = [], []
    for _ in range(sample // 5):
        solver.step(5)
        f = solver.compute_forces()
        cds.append(f.fx / q_inf)
        cls.append(f.fy / q_inf)

    cd_mean = float(np.mean(cds))
    cl_arr = np.asarray(cls, dtype=np.float64)
    cl_rms = float(np.sqrt(np.mean((cl_arr - cl_arr.mean()) ** 2)))
    assert not solver.is_diverged()
    assert cd_mean > 1.2
    assert cl_rms > 0.12
