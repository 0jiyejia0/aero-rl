"""Standard Stable-Baselines3 PPO training script for AirfoilOptEnv.

Requires optional RL dependencies: `pip install -e ".[rl]"` (torch + stable-baselines3).
"""

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from _eval_utils import evaluate_airfoil_steady, format_metrics_table, record_policy_gif

from aero_rl import AirfoilOptEnv, AirfoilParams

try:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv
    from torch import nn
except ImportError as exc:
    raise ImportError(
        "examples/train_ppo.py requires optional RL dependencies. "
        'Install with: pip install -e ".[rl]"'
    ) from exc


class FlowParamsExtractor(BaseFeaturesExtractor):
    """Lightweight CNN + MLP extractor for Dict({'flow': (4, ny, nx), 'params': (4,)}).

    Uses stride convolutions + AdaptiveAvgPool2d((2, 4)) to encode flow fields into 64 dims
    without flattening 40,960 floats into a giant MLP, staying grid-resolution agnostic.
    """

    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 96) -> None:
        super().__init__(observation_space, features_dim=features_dim)
        flow_channels = int(observation_space["flow"].shape[0])
        param_dim = int(observation_space["params"].shape[0])

        self.flow_net = nn.Sequential(
            nn.Conv2d(flow_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(32 * 2 * 4, 64),
            nn.ReLU(),
        )
        self.param_net = nn.Sequential(
            nn.Linear(param_dim, features_dim - 64),
            nn.ReLU(),
        )

        # Normalize physical airfoil parameters [m, p, t, alpha_deg] into [-1, 1] for stability.
        low = torch.as_tensor(observation_space["params"].low, dtype=torch.float32)
        high = torch.as_tensor(observation_space["params"].high, dtype=torch.float32)
        self.register_buffer("param_mid", 0.5 * (low + high))
        self.register_buffer("param_half_span", torch.clamp(0.5 * (high - low), min=1e-6))

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        flow_emb = self.flow_net(observations["flow"])
        norm_params = (observations["params"] - self.param_mid) / self.param_half_span
        param_emb = self.param_net(norm_params)
        return torch.cat([flow_emb, param_emb], dim=1)


@dataclass(frozen=True)
class _EnvFactory:
    """Picklable environment factory compatible with SubprocVecEnv(start_method='spawn')."""

    rank: int
    seed: int
    env_kwargs: dict[str, Any]
    single_omp_thread: bool

    def __call__(self) -> gym.Env[Any, Any]:
        if self.single_omp_thread:
            # Prevent OpenMP oversubscription when multiple worker processes run in parallel.
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
        env = AirfoilOptEnv(**self.env_kwargs)
        env.reset(seed=self.seed + self.rank)
        return Monitor(env)


def build_vec_env(n_envs: int, seed: int, env_kwargs: dict[str, Any]) -> VecEnv:
    """Create DummyVecEnv (n_envs=1) or spawn-based SubprocVecEnv with OMP_NUM_THREADS=1."""
    if n_envs < 1:
        raise ValueError(f"n_envs must be >= 1, got {n_envs}.")
    if n_envs == 1:
        return DummyVecEnv([_EnvFactory(0, seed, env_kwargs, single_omp_thread=False)])

    # Set thread env vars before spawning children so each worker inherits OMP_NUM_THREADS=1.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    factories = [_EnvFactory(i, seed, env_kwargs, single_omp_thread=True) for i in range(n_envs)]
    return SubprocVecEnv(factories, start_method="spawn")


def _evaluate_and_export(model: PPO, args: argparse.Namespace, out_dir: Path) -> Path:
    eval_env = AirfoilOptEnv(
        nx=args.nx, ny=args.ny, chord=args.chord, objective=args.objective,
        warmup_steps=args.warmup_steps, n_substeps=args.n_substeps,
        force_avg_window=args.force_avg_window, max_steps=args.max_steps,
        randomize_init=False, render_mode="rgb_array",
    )
    gif_path = out_dir / "ppo_airfoil_eval.gif"

    def _predict(obs: dict[str, np.ndarray]) -> np.ndarray:
        act, _ = model.predict(obs, deterministic=True)
        return np.asarray(act, dtype=np.float32)

    final_params, _ = record_policy_gif(eval_env, _predict, args.seed, gif_path)
    eval_env.close()

    baseline = evaluate_airfoil_steady(
        AirfoilParams(), nx=args.nx, ny=args.ny, chord=args.chord,
        total_steps=args.eval_steps, avg_window=args.eval_avg_window, render_frame=False,
    )
    optimized = evaluate_airfoil_steady(
        final_params, nx=args.nx, ny=args.ny, chord=args.chord,
        total_steps=args.eval_steps, avg_window=args.eval_avg_window, render_frame=False,
    )
    print(format_metrics_table(baseline, optimized))
    return gif_path


def train_ppo(args: argparse.Namespace) -> Path:
    """Train PPO with FlowParamsExtractor, run cold-start steady check, and export eval GIF."""
    t0 = time.perf_counter()
    env_kwargs: dict[str, Any] = {
        "nx": args.nx, "ny": args.ny, "chord": args.chord,
        "objective": args.objective, "warmup_steps": args.warmup_steps,
        "n_substeps": args.n_substeps, "force_avg_window": args.force_avg_window,
        "max_steps": args.max_steps, "randomize_init": True,
    }
    vec_env = build_vec_env(args.n_envs, args.seed, env_kwargs)
    policy_kwargs = {
        "features_extractor_class": FlowParamsExtractor,
        "features_extractor_kwargs": {"features_dim": 96},
        "net_arch": {"pi": [64, 64], "vf": [64, 64]},
    }
    model = PPO(
        "MultiInputPolicy", vec_env, policy_kwargs=policy_kwargs,
        learning_rate=3e-4, n_steps=args.n_steps, batch_size=args.batch_size,
        n_epochs=5, gamma=0.99, seed=args.seed, device=args.device, verbose=1,
    )
    model.learn(total_timesteps=args.total_timesteps)
    vec_env.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "ppo_airfoil"
    model.save(str(model_path))

    gif_path = _evaluate_and_export(model, args, out_dir)
    print(f"PPO finished in {time.perf_counter() - t0:.1f}s -> {model_path}.zip & {gif_path}")
    return gif_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SB3 PPO with custom CNN on AirfoilOptEnv.")
    parser.add_argument("--objective", choices=["lift_to_drag", "drag"], default="lift_to_drag")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--total-timesteps", type=int, default=2048)
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--warmup-steps", type=int, default=120)
    parser.add_argument("--n-substeps", type=int, default=120)
    parser.add_argument("--force-avg-window", type=int, default=60)
    parser.add_argument("--nx", type=int, default=160)
    parser.add_argument("--ny", type=int, default=64)
    parser.add_argument("--chord", type=float, default=32.0)
    parser.add_argument("--eval-steps", type=int, default=1800)
    parser.add_argument("--eval-avg-window", type=int, default=600)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ppo"))
    return parser.parse_args()


def main() -> None:
    train_ppo(parse_args())


if __name__ == "__main__":
    main()
