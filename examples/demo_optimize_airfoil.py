"""Zero-heavy-dependency 2D airfoil optimization demo: CEM vs. Random baseline.

Requires only core + dev dependencies (numpy, gymnasium, matplotlib, pillow) — no PyTorch.
"""

import argparse
import time
from pathlib import Path
from typing import Literal

import numpy as np
from _eval_utils import (
    SteadyAeroMetrics,
    evaluate_airfoil_steady,
    format_metrics_table,
    plot_optimization_summary,
    record_policy_gif,
)
from numpy.typing import NDArray

from aero_rl import AirfoilOptEnv, AirfoilParams

# Matches AirfoilOptEnv's per-step action delta so proportional target tracking is exact.
_STEP_DELTA = np.array([0.015, 0.08, 0.03, 3.0], dtype=np.float32)


def _decode_target(
    theta: NDArray[np.float64],
    low: NDArray[np.float32],
    high: NDArray[np.float32],
) -> NDArray[np.float32]:
    unit = 0.5 * (np.clip(theta, -1.0, 1.0).astype(np.float32) + 1.0)
    return low + unit * (high - low)


def _tracking_action(
    obs: dict[str, NDArray[np.float32]], target: NDArray[np.float32]
) -> NDArray[np.float32]:
    return np.clip((target - obs["params"]) / _STEP_DELTA, -1.0, 1.0).astype(np.float32)


def evaluate_target_episode(
    env: AirfoilOptEnv, target: NDArray[np.float32], seed: int
) -> tuple[float, AirfoilParams]:
    """Morph from NACA 0012 toward `target` through AirfoilOptEnv and score settled performance."""
    obs, _ = env.reset(seed=seed)
    rewards: list[float] = []
    info: dict[str, object] = {}
    terminated = False
    truncated = False

    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(_tracking_action(obs, target))
        rewards.append(float(reward))

    score = -20.0 if terminated else float(np.mean(rewards[-2:]))
    p = info["params"]
    assert isinstance(p, dict)
    final_params = AirfoilParams(m=p["m"], p=p["p"], t=p["t"], alpha_deg=p["alpha_deg"])
    return score, final_params


def run_cem_optimization(
    env: AirfoilOptEnv, n_iters: int, pop_size: int, elite_k: int, seed: int
) -> tuple[NDArray[np.float32], list[float], AirfoilParams]:
    """Optimize 4D NACA target policy via Cross-Entropy Method (CEM)."""
    rng = np.random.default_rng(seed)
    param_space = env.observation_space["params"]
    low, high = param_space.low, param_space.high

    mean = np.zeros(4, dtype=np.float64)
    std = np.full(4, 0.85, dtype=np.float64)
    best_score = -np.inf
    best_target = _decode_target(mean, low, high)
    best_params = AirfoilParams()
    best_curve: list[float] = []

    for it in range(n_iters):
        candidates = np.clip(rng.normal(mean, std, size=(pop_size, 4)), -1.0, 1.0)
        scores = np.empty(pop_size, dtype=np.float64)
        for idx, theta in enumerate(candidates):
            target = _decode_target(theta, low, high)
            score, final_p = evaluate_target_episode(env, target, seed=seed + it * pop_size + idx)
            scores[idx] = score
            if score > best_score:
                best_score, best_target, best_params = score, target, final_p
            best_curve.append(best_score)

        elite_idx = np.argsort(scores)[-elite_k:]
        elites = candidates[elite_idx]
        mean = 0.7 * elites.mean(axis=0) + 0.3 * mean
        # Smooth std decay prevents premature variance collapse in small-population CEM.
        std = np.maximum(0.6 * elites.std(axis=0) + 0.4 * std, 0.08)
        print(f"[CEM iter {it + 1}/{n_iters}] elite_mean={scores[elite_idx].mean():+.3f} "
              f"best={best_score:+.3f}")

    return best_target, best_curve, best_params


def run_random_baseline(
    env: AirfoilOptEnv, n_evals: int, seed: int
) -> tuple[list[float], AirfoilParams]:
    """Evaluate a uniform random target baseline with the exact same episode budget as CEM."""
    rng = np.random.default_rng(seed + 10_000)
    param_space = env.observation_space["params"]
    low, high = param_space.low, param_space.high

    best_score = -np.inf
    best_params = AirfoilParams()
    best_curve: list[float] = []
    for idx in range(n_evals):
        target = _decode_target(rng.uniform(-1.0, 1.0, size=4), low, high)
        score, final_p = evaluate_target_episode(env, target, seed=seed + idx)
        if score > best_score:
            best_score, best_params = score, final_p
        best_curve.append(best_score)
    print(f"[Random ({n_evals} evals)] best={best_score:+.3f}")
    return best_curve, best_params


def _export_demo_visuals(
    cem_curve: list[float],
    rand_curve: list[float],
    baseline: SteadyAeroMetrics,
    optimized: SteadyAeroMetrics,
    best_target: NDArray[np.float32],
    objective: Literal["lift_to_drag", "drag"],
    out_dir: str | Path,
    seed: int,
    env_kwargs: dict[str, object],
) -> tuple[Path, Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_png = plot_optimization_summary(
        cem_curve, rand_curve, baseline, optimized, objective,
        out_path / "airfoil_optimization_summary.png",
    )
    render_kwargs = {**env_kwargs, "render_mode": "rgb_array"}
    render_kwargs["max_steps"] = max(int(env_kwargs["max_steps"]), 8)  # type: ignore[arg-type]
    render_env = AirfoilOptEnv(**render_kwargs)  # type: ignore[arg-type]
    gif_path = out_path / "airfoil_optimization.gif"
    record_policy_gif(render_env, lambda o: _tracking_action(o, best_target), seed, gif_path)
    render_env.close()
    return summary_png, gif_path


def run_demo(
    objective: Literal["lift_to_drag", "drag"] = "lift_to_drag",
    seed: int = 42,
    out_dir: str | Path = "outputs/demo",
    n_iters: int = 7,
    pop_size: int = 12,
    elite_k: int = 4,
    nx: int = 160,
    ny: int = 64,
    chord: float = 32.0,
    warmup_steps: int = 120,
    n_substeps: int = 120,
    force_avg_window: int = 60,
    max_steps: int = 6,
    eval_steps: int = 1800,
    eval_avg_window: int = 600,
) -> tuple[SteadyAeroMetrics, SteadyAeroMetrics, Path, Path]:
    """Run full CEM vs. Random optimization, cold-start steady verification, and export visuals."""
    t0 = time.perf_counter()
    env_kwargs: dict[str, object] = {
        "nx": nx, "ny": ny, "chord": chord, "objective": objective,
        "warmup_steps": warmup_steps, "n_substeps": n_substeps,
        "force_avg_window": force_avg_window, "max_steps": max_steps,
        "randomize_init": False,
    }
    env = AirfoilOptEnv(**env_kwargs)  # type: ignore[arg-type]
    best_target, cem_curve, best_params = run_cem_optimization(
        env, n_iters, pop_size, elite_k, seed
    )
    rand_curve, _ = run_random_baseline(env, n_iters * pop_size, seed)
    env.close()

    baseline = evaluate_airfoil_steady(
        AirfoilParams(), nx=nx, ny=ny, chord=chord,
        total_steps=eval_steps, avg_window=eval_avg_window,
    )
    optimized = evaluate_airfoil_steady(
        best_params, nx=nx, ny=ny, chord=chord,
        total_steps=eval_steps, avg_window=eval_avg_window,
    )
    print(format_metrics_table(baseline, optimized))

    summary_png, gif_path = _export_demo_visuals(
        cem_curve, rand_curve, baseline, optimized, best_target,
        objective, out_dir, seed, env_kwargs,
    )
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {summary_png} & {gif_path}")
    return baseline, optimized, summary_png, gif_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CEM vs. Random 2D airfoil optimization demo.")
    parser.add_argument("--objective", choices=["lift_to_drag", "drag"], default="lift_to_drag")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--iters", type=int, default=7)
    parser.add_argument("--pop-size", type=int, default=12)
    parser.add_argument("--elite-k", type=int, default=4)
    parser.add_argument("--eval-steps", type=int, default=1800)
    parser.add_argument("--eval-avg-window", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_demo(
        objective=args.objective,
        seed=args.seed,
        out_dir=args.out_dir,
        n_iters=args.iters,
        pop_size=args.pop_size,
        elite_k=args.elite_k,
        eval_steps=args.eval_steps,
        eval_avg_window=args.eval_avg_window,
    )


if __name__ == "__main__":
    main()
