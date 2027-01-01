"""Tests for public optional subpackages (aero_rl.opt, aero_rl.rl) & PEP 561 py.typed."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import aero_rl


def test_py_typed_marker_exists_in_package() -> None:
    pkg_dir = Path(aero_rl.__file__).resolve().parent
    marker = pkg_dir / "py.typed"
    assert marker.is_file(), f"Missing PEP 561 py.typed marker at {marker}"


def test_strict_dependency_layering_for_core_opt_and_numpy_rl() -> None:
    """Block heavy deps in a fresh subprocess and exercise aero_rl, aero_rl.opt, and LQG."""
    code = """
import importlib.abc
import sys

BANNED = {
    "torch",
    "scipy",
    "cma",
    "botorch",
    "matplotlib",
    "PIL",
    "pyvista",
    "stable_baselines3",
}


class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in BANNED:
            raise ModuleNotFoundError(f"Blocked optional dependency: {fullname}", name=fullname)
        return None


sys.meta_path.insert(0, Blocker())

import numpy as np
import aero_rl

# 1. Core package never auto-imports optional subpackages or heavy dependencies.
assert "aero_rl.opt" not in sys.modules
assert "aero_rl.rl" not in sys.modules
assert not (BANNED & set(sys.modules))

# 2. aero_rl.opt runs end-to-end on pure stdlib + NumPy.
from aero_rl.opt import CMAES, DiagonalCEM, GPBayesianOptimizer, erf_approx, normal_cdf

assert abs(float(erf_approx(0.0))) < 1e-7
assert abs(float(normal_cdf(0.0)) - 0.5) < 1e-7

for opt in (
    DiagonalCEM(3, pop_size=6, seed=0),
    CMAES(3, pop_size=6, seed=0),
    GPBayesianOptimizer(3, n_init=4, n_candidates=128, seed=0),
):
    xs = opt.ask(batch_size=4 if isinstance(opt, GPBayesianOptimizer) else None)
    vals = [-float(np.sum((row - 0.25) ** 2)) for row in xs]
    opt.tell(xs, vals)
    assert np.isfinite(opt.best_value)

# 3. aero_rl.rl pure-NumPy ERA/OKID-LQG imports and solves with zero torch/scipy.
from aero_rl.rl import (
    ERALQGController,
    build_lqg_from_model,
    dare_residual,
    fit_okid_era,
    generate_prbs_excitation,
    solve_dare_numpy,
)

A = np.array([[0.9, 0.2], [-0.1, 0.85]], dtype=np.float64)
B = np.array([[0.0], [1.0]], dtype=np.float64)
C = np.array([[1.0, 0.2]], dtype=np.float64)
Q = np.eye(2, dtype=np.float64)
R = np.array([[0.5]], dtype=np.float64)
P, K = solve_dare_numpy(A, B, Q, R)
assert dare_residual(A, B, Q, R, P) < 1e-12
assert np.max(np.abs(np.linalg.eigvals(A - B @ K))) < 1.0

u = generate_prbs_excitation(120, amplitude=1.0, hold_steps=1, seed=0)
x = np.zeros(2, dtype=np.float64)
Y = np.zeros((120, 1), dtype=np.float64)
for t in range(120):
    Y[t] = C @ x
    x = A @ x + B[:, 0] * u[t]
model = fit_okid_era(u, Y, order=2, okid_q=6, ridge=1e-6)
ctrl = build_lqg_from_model(model, y_mean=np.zeros(1), strip_prev_action=False)
assert isinstance(ctrl, ERALQGController)
act = ctrl.act(np.array([0.5], dtype=np.float64))
assert -1.0 <= act <= 1.0

assert not (BANNED & set(sys.modules))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_rl_torch_exports_raise_actionable_import_error_without_torch() -> None:
    """When torch is unavailable, lazy RL attributes raise an ImportError with pip hint."""
    code = """
import importlib.abc
import sys


class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


sys.meta_path.insert(0, BlockTorch())

import aero_rl.rl as arl

# Pure-NumPy symbols remain accessible.
assert callable(arl.solve_dare_numpy)

for attr in ("train_ppo_v2", "BatchedSACAgent", "TanhNormal"):
    try:
        getattr(arl, attr)
    except ImportError as exc:
        msg = str(exc)
        assert "pip install" in msg and "aero-rl[rl]" in msg, msg
    else:
        raise AssertionError(f"Expected ImportError for aero_rl.rl.{attr}")

try:
    getattr(arl, "definitely_nonexistent_symbol")
except AttributeError:
    pass
else:
    raise AssertionError("Expected AttributeError for unknown symbol")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_rl_lazy_torch_exports_work_when_torch_installed() -> None:
    torch = pytest.importorskip("torch")
    import aero_rl.rl as arl
    from aero_rl.rl import (
        AsymmetricActorCriticGRU,
        AsymmetricActorCriticMLP,
        BatchedSACAgent,
        PPOv2Config,
        ReflectionOp,
        RunningReturnNormalizer,
        SACConfig,
        ScaledBeta,
        SquashedGaussianActor,
        TanhNormal,
        TwinQCritic,
        VRAMReplayBuffer,
        build_cylinder_reflection_op,
        build_sphere3d_y_reflection_op,
        resolve_real_next,
        train_ppo_v2,
        train_sac_batched,
    )

    exported = {
        AsymmetricActorCriticGRU,
        AsymmetricActorCriticMLP,
        BatchedSACAgent,
        PPOv2Config,
        ReflectionOp,
        RunningReturnNormalizer,
        SACConfig,
        ScaledBeta,
        SquashedGaussianActor,
        TanhNormal,
        TwinQCritic,
        VRAMReplayBuffer,
        build_cylinder_reflection_op,
        build_sphere3d_y_reflection_op,
        resolve_real_next,
        train_ppo_v2,
        train_sac_batched,
    }
    assert len(exported) == 17
    for name in arl.__all__:
        assert name in dir(arl)

    # Light functional smoke on key public PyTorch symbols.
    dist = TanhNormal(torch.zeros((2, 1)), torch.ones((2, 1)))
    act, pre = dist.rsample_with_pre_tanh()
    assert act.shape == (2, 1) and torch.all(torch.isfinite(dist.log_prob_from_pre_tanh(pre)))

    gru = AsymmetricActorCriticGRU(actor_obs_dim=6, critic_obs_dim=10, act_dim=2, hidden_size=16)
    h0 = gru.initial_hidden(2, torch.device("cpu"))
    a_g, _, lp_g, _, v_g, h1 = gru.step(torch.zeros((2, 6)), h0, torch.zeros((2, 10)))
    assert a_g.shape == (2, 2) and lp_g.shape == (2,) and v_g.shape == (2,) and h1.shape == h0.shape

    ppo_cfg = PPOv2Config(policy="gru", rollout_steps=8, total_timesteps=16)
    assert ppo_cfg.clip_vloss is True

    sac_agent = BatchedSACAgent(obs_dim=6, critic_obs_dim=10, cfg=SACConfig(hidden_size=16))
    det = sac_agent.act_deterministic(np.zeros(6, dtype=np.float32))
    assert isinstance(det, float) and -1.0 <= det <= 1.0
