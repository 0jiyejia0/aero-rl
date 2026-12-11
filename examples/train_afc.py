"""Unified Stable-Baselines3 (PPO / SAC / TD3) training & evaluation script for CylinderAFCEnv.

Requires optional RL dependencies: `pip install -e ".[rl]"` (torch + stable-baselines3).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import CylinderAFCEnv, available_backends, compute_vorticity

try:
    import torch
    from stable_baselines3 import PPO, SAC, TD3
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.noise import NormalActionNoise
except ImportError as exc:
    raise ImportError(
        "examples/train_afc.py requires optional RL dependencies. "
        'Install with: pip install -e ".[rl]"'
    ) from exc

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from demo_cylinder_afc import export_comparison_gif  # noqa: E402

ALGO_CHOICES = ("ppo", "sac", "td3")


def resolve_backend(requested: str) -> str:
    avail = available_backends()
    if requested == "auto":
        return "cuda" if "cuda" in avail else "cpu"
    if requested not in avail:
        raise ValueError(f"Requested backend {requested!r} not in available {avail}.")
    return requested


def resolve_device(algo: str, requested: str) -> str:
    """Select optimal PyTorch device for MlpPolicy (CPU for PPO avoids GPU launch overhead)."""
    if requested != "auto":
        return requested
    if algo == "ppo":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_afc_env(
    *,
    backend: str,
    reynolds: float,
    smagorinsky_cs: float,
    history_len: int,
    randomize_phase: bool,
    max_phase_steps: int,
    grid: tuple[int, int, float] = (320, 128, 20.0),
    sponge: tuple[int, float] = (32, 0.5),
    warmup_steps: int = 8000,
    n_substeps: int = 100,
    ramp_chunks: int = 5,
    max_steps: int = 80,
) -> CylinderAFCEnv:
    nx, ny, diameter = grid
    sponge_width, sponge_strength = sponge
    return CylinderAFCEnv(
        nx=nx,
        ny=ny,
        diameter=diameter,
        u_inlet=0.08,
        reynolds=reynolds,
        backend=backend,
        sponge_width=sponge_width,
        sponge_strength=sponge_strength,
        smagorinsky_cs=smagorinsky_cs,
        obs_mode="probes",
        history_len=history_len,
        include_prev_action=True,
        warmup_steps=warmup_steps,
        baseline_window=min(2000, warmup_steps),
        n_substeps=n_substeps,
        ramp_chunks=ramp_chunks,
        force_sample_stride=5,
        max_steps=max_steps,
        randomize_phase=randomize_phase,
        max_phase_steps=max_phase_steps,
    )


def rollout_controller(
    env: CylinderAFCEnv,
    predict_fn: Callable[[NDArray[np.float32]], float] | None,
    *,
    n_steps: int,
    phase_steps: int = 0,
    capture_every: int = 0,
) -> dict[str, Any]:
    """Run one deterministic episode from the VRAM snapshot with optional vorticity capture."""
    obs, _ = env.reset(seed=0, options={"phase_steps": phase_steps})
    total_r = 0.0
    cds: list[float] = []
    cls: list[float] = []
    acts: list[float] = []
    snaps: list[tuple[int, NDArray[np.float32], float, float, float]] = []
    diverged = False

    for step_idx in range(n_steps):
        action = 0.0 if predict_fn is None else float(np.clip(predict_fn(obs), -1.0, 1.0))
        obs, reward, terminated, truncated, info = env.step(np.array([action], dtype=np.float32))
        total_r += float(reward)
        cd_v = float(info["cd_mean"])
        cl_v = float(info["cl_mean"])
        cds.append(cd_v)
        cls.append(cl_v)
        acts.append(action)
        if capture_every > 0 and (step_idx == 0 or (step_idx + 1) % capture_every == 0):
            vort = compute_vorticity(env._solver.velocity_x(), env._solver.velocity_y(), env.mask)
            snaps.append((step_idx + 1, vort[:, 4:-2].copy(), cd_v, cl_v, action))
        if terminated:
            diverged = True
            break
        if truncated:
            break

    half = max(1, len(cds) // 2)
    return {
        "total_reward": float(total_r),
        "cd_late": float(np.mean(cds[half:])) if cds else 0.0,
        "cl_rms_late": float(np.std(cls[half:])) if cls else 0.0,
        "act_rms_late": float(np.sqrt(np.mean(np.square(acts[half:])))) if acts else 0.0,
        "diverged": diverged,
        "cds": np.array(cds, dtype=np.float64),
        "cls": np.array(cls, dtype=np.float64),
        "acts": np.array(acts, dtype=np.float64),
        "snaps": snaps,
    }


def evaluate_multiphase(
    env: CylinderAFCEnv,
    predict_fn: Callable[[NDArray[np.float32]], float] | None,
    eval_phases: tuple[int, ...],
    n_steps: int,
    uncontrolled_cache: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a controller across evenly spaced shedding phases against uncontrolled flow."""
    per_phase: list[dict[str, float | int | bool]] = []
    for ph in eval_phases:
        if uncontrolled_cache is not None and ph in uncontrolled_cache:
            unc = uncontrolled_cache[ph]
        else:
            unc = rollout_controller(env, None, n_steps=n_steps, phase_steps=ph)
            if uncontrolled_cache is not None:
                uncontrolled_cache[ph] = unc

        ctl = (
            unc
            if predict_fn is None
            else rollout_controller(env, predict_fn, n_steps=n_steps, phase_steps=ph)
        )
        cd_u, cd_c = unc["cd_late"], ctl["cd_late"]
        cl_u, cl_c = unc["cl_rms_late"], ctl["cl_rms_late"]
        cd_red = 100.0 * (cd_u - cd_c) / max(cd_u, 1e-12)
        cl_red = 100.0 * (cl_u - cl_c) / max(cl_u, 1e-12)
        per_phase.append({
            "phase_steps": int(ph),
            "episode_return": float(ctl["total_reward"]),
            "cd_uncontrolled": float(cd_u),
            "cd_controlled": float(cd_c),
            "drag_reduction_pct": float(cd_red),
            "cl_rms_uncontrolled": float(cl_u),
            "cl_rms_controlled": float(cl_c),
            "cl_rms_reduction_pct": float(cl_red),
            "act_rms": float(ctl["act_rms_late"]),
            "diverged": bool(ctl["diverged"]),
        })

    return {
        "mean_return": float(np.mean([p["episode_return"] for p in per_phase])),
        "mean_drag_reduction_pct": float(np.mean([p["drag_reduction_pct"] for p in per_phase])),
        "mean_cl_rms_reduction_pct": float(np.mean([p["cl_rms_reduction_pct"] for p in per_phase])),
        "mean_cd_uncontrolled": float(np.mean([p["cd_uncontrolled"] for p in per_phase])),
        "mean_cd_controlled": float(np.mean([p["cd_controlled"] for p in per_phase])),
        "mean_cl_rms_uncontrolled": float(np.mean([p["cl_rms_uncontrolled"] for p in per_phase])),
        "mean_cl_rms_controlled": float(np.mean([p["cl_rms_controlled"] for p in per_phase])),
        "mean_act_rms": float(np.mean([p["act_rms"] for p in per_phase])),
        "any_diverged": any(bool(p["diverged"]) for p in per_phase),
        "per_phase": per_phase,
    }


class _AFCEvalCallback(BaseCallback):
    """Logs aligned deterministic evaluation checkpoints for fair cross-algorithm curves."""

    def __init__(
        self,
        eval_env: CylinderAFCEnv,
        eval_phases: tuple[int, ...],
        eval_steps: int,
        eval_interval: int,
        total_timesteps: int,
        uncontrolled_cache: dict[int, dict[str, Any]],
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self._eval_env = eval_env
        self._eval_phases = eval_phases
        self._eval_steps = eval_steps
        self._eval_interval = max(1, int(eval_interval))
        self._total_timesteps = int(total_timesteps)
        self._unc_cache = uncontrolled_cache
        self._logged_steps: set[int] = set()
        self.curve: list[dict[str, float | int]] = []

    def _record(self, step: int) -> None:
        if step in self._logged_steps:
            return
        self._logged_steps.add(step)

        def _predict(obs: NDArray[np.float32]) -> float:
            act, _ = self.model.predict(obs, deterministic=True)
            return float(np.asarray(act, dtype=np.float64).ravel()[0])

        res = evaluate_multiphase(
            self._eval_env, _predict, self._eval_phases, self._eval_steps, self._unc_cache
        )
        entry = {
            "timesteps": int(step),
            "episode_return": float(res["mean_return"]),
            "drag_reduction_pct": float(res["mean_drag_reduction_pct"]),
            "cl_rms_reduction_pct": float(res["mean_cl_rms_reduction_pct"]),
            "act_rms": float(res["mean_act_rms"]),
        }
        self.curve.append(entry)
        if self.verbose:
            print(
                f"  [step {step:6d}] return={entry['episode_return']:+6.2f} "
                f"Cd={entry['drag_reduction_pct']:+6.2f}% "
                f"Cl_rms={entry['cl_rms_reduction_pct']:+6.2f}% |a|={entry['act_rms']:.3f}"
            )

    def _on_training_start(self) -> None:
        self._record(0)

    def _on_step(self) -> bool:
        if self.num_timesteps < self._total_timesteps and (
            self.num_timesteps % self._eval_interval == 0
        ):
            self._record(int(self.num_timesteps))
        return True

    def _on_training_end(self) -> None:
        self._record(int(self.num_timesteps))


def build_sb3_model(
    algo: str,
    env: CylinderAFCEnv,
    *,
    seed: int,
    device: str,
    total_timesteps: int,
) -> PPO | SAC | TD3:
    """Instantiate SB3 PPO / SAC / TD3 with hyperparameters tuned for 1D probe-based AFC."""
    net_arch = [128, 128]
    if algo == "ppo":
        n_steps = min(400, max(4, total_timesteps))
        # Pick largest divisor of n_steps <= 80 so SB3 emits zero truncated-batch warnings.
        batch_size = next(b for b in range(min(80, n_steps), 0, -1) if n_steps % b == 0)
        return PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            policy_kwargs={"net_arch": net_arch},
            seed=seed,
            device=device,
            verbose=0,
        )

    learning_starts = min(400, max(2, total_timesteps // 4))
    batch_size = min(128, max(8, total_timesteps // 2))
    if algo == "sac":
        return SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=50_000,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            ent_coef="auto",
            policy_kwargs={"net_arch": net_arch},
            seed=seed,
            device=device,
            verbose=0,
        )

    if algo == "td3":
        action_noise = NormalActionNoise(
            mean=np.zeros(1, dtype=np.float32),
            sigma=0.20 * np.ones(1, dtype=np.float32),
        )
        return TD3(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=50_000,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            policy_delay=2,
            action_noise=action_noise,
            policy_kwargs={"net_arch": net_arch},
            seed=seed,
            device=device,
            verbose=0,
        )
    raise ValueError(f"Unknown algo {algo!r}; expected one of {ALGO_CHOICES}.")


def run_train_afc(
    *,
    algo: str = "sac",
    reynolds: float = 100.0,
    smagorinsky_cs: float = 0.0,
    backend: str = "auto",
    device: str = "auto",
    total_timesteps: int = 12000,
    seed: int = 0,
    history_len: int = 2,
    eval_interval: int = 1200,
    eval_phases: tuple[int, ...] = (0, 325, 650, 975),
    out_dir: str | Path = "outputs/afc_run",
    save_gif: str | Path | None = None,
    grid: tuple[int, int, float] = (320, 128, 20.0),
    sponge: tuple[int, float] = (32, 0.5),
    warmup_steps: int = 8000,
    n_substeps: int = 100,
    ramp_chunks: int = 5,
    max_steps: int = 80,
    capture_every: int = 2,
    gif_phase: int | None = None,
    gif_colors: int = 96,
    gif_fps: int = 10,
    verbose: int = 1,
) -> dict[str, Any]:
    """Train one SB3 agent on CylinderAFCEnv, evaluate across 4 phases, and write JSON/GIF."""
    algo_l = algo.lower()
    if algo_l not in ALGO_CHOICES:
        raise ValueError(f"Unknown algo {algo!r}; expected one of {ALGO_CHOICES}.")
    resolved_backend = resolve_backend(backend)
    resolved_device = resolve_device(algo_l, device)
    max_phase = max(eval_phases) + (eval_phases[1] - eval_phases[0] if len(eval_phases) > 1 else 0)

    train_env = make_afc_env(
        backend=resolved_backend, reynolds=reynolds, smagorinsky_cs=smagorinsky_cs,
        history_len=history_len, randomize_phase=True, max_phase_steps=max(0, max_phase),
        grid=grid, sponge=sponge, warmup_steps=warmup_steps,
        n_substeps=n_substeps, ramp_chunks=ramp_chunks, max_steps=max_steps,
    )
    eval_env = make_afc_env(
        backend=resolved_backend, reynolds=reynolds, smagorinsky_cs=smagorinsky_cs,
        history_len=history_len, randomize_phase=False, max_phase_steps=0,
        grid=grid, sponge=sponge, warmup_steps=warmup_steps,
        n_substeps=n_substeps, ramp_chunks=ramp_chunks, max_steps=max_steps,
    )
    train_env.reset(seed=seed)
    eval_env.reset(seed=0, options={"phase_steps": 0})

    # Pre-cache uncontrolled 4-phase rollouts once; callback checks 2 opposite phases for speed.
    unc_cache: dict[int, dict[str, Any]] = {}
    unc_summary = evaluate_multiphase(eval_env, None, eval_phases, max_steps, unc_cache)
    cb_phases = (
        (eval_phases[0], eval_phases[len(eval_phases) // 2])
        if len(eval_phases) >= 2
        else eval_phases
    )
    callback = _AFCEvalCallback(
        eval_env, cb_phases, max_steps, eval_interval, total_timesteps, unc_cache, verbose=verbose
    )

    if verbose:
        print(
            f"=== {algo_l.upper()} seed={seed} | Re={reynolds:g} Cs={smagorinsky_cs:g} | "
            f"LBM={resolved_backend} NN={resolved_device} | steps={total_timesteps} ==="
        )
    t0 = time.perf_counter()
    model = build_sb3_model(
        algo_l, train_env, seed=seed, device=resolved_device, total_timesteps=total_timesteps
    )
    model.learn(total_timesteps=total_timesteps, callback=callback)
    wall_time = time.perf_counter() - t0

    def _predict_final(obs: NDArray[np.float32]) -> float:
        act, _ = model.predict(obs, deterministic=True)
        return float(np.asarray(act, dtype=np.float64).ravel()[0])

    final_eval = evaluate_multiphase(eval_env, _predict_final, eval_phases, max_steps, unc_cache)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / f"{algo_l}_seed{seed}"
    model.save(str(ckpt_path))

    gif_out: str | None = None
    if save_gif is not None:
        g_phase = eval_phases[0] if gif_phase is None else int(gif_phase)
        unc_gif = rollout_controller(
            eval_env, None, n_steps=max_steps, phase_steps=g_phase,
            capture_every=capture_every,
        )
        ctl_gif = rollout_controller(
            eval_env, _predict_final, n_steps=max_steps, phase_steps=g_phase,
            capture_every=capture_every,
        )
        les_tag = f" LES Cs={smagorinsky_cs:g}" if smagorinsky_cs > 0.0 else ""
        gif_file = export_comparison_gif(
            eval_env, unc_gif, ctl_gif, Path(save_gif), fps=gif_fps,
            unc_label=f"Uncontrolled Re={reynolds:g}{les_tag}",
            ctl_label=f"{algo_l.upper()} ZNMF AFC (Re={reynolds:g}{les_tag})",
            colors=gif_colors,
        )
        gif_out = str(gif_file)
        if verbose:
            print(f"Saved GIF: {gif_file} ({gif_file.stat().st_size / 1024.0:.1f} KB)")

    train_env.close()
    eval_env.close()

    result: dict[str, Any] = {
        "algo": algo_l,
        "seed": int(seed),
        "reynolds": float(reynolds),
        "smagorinsky_cs": float(smagorinsky_cs),
        "backend": resolved_backend,
        "device": resolved_device,
        "total_timesteps": int(total_timesteps),
        "wall_time_s": float(wall_time),
        "uncontrolled": {
            "mean_return": unc_summary["mean_return"],
            "mean_cd": unc_summary["mean_cd_uncontrolled"],
            "mean_cl_rms": unc_summary["mean_cl_rms_uncontrolled"],
        },
        "learning_curve": callback.curve,
        "eval_4phase": final_eval,
        "checkpoint": f"{ckpt_path}.zip",
        "gif_path": gif_out,
    }
    json_path = out_path / f"{algo_l}_seed{seed}.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"Done {algo_l.upper()} seed={seed} in {wall_time:.1f}s | 4-phase mean: "
            f"return={final_eval['mean_return']:+.2f}, "
            f"Cd={final_eval['mean_drag_reduction_pct']:+.2f}%, "
            f"Cl_rms={final_eval['mean_cl_rms_reduction_pct']:+.2f}%, "
            f"|a|_rms={final_eval['mean_act_rms']:.3f} -> {json_path}"
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SB3 PPO/SAC/TD3 on CylinderAFCEnv.")
    parser.add_argument("--algo", choices=ALGO_CHOICES, default="sac")
    parser.add_argument("--reynolds", type=float, default=100.0)
    parser.add_argument("--smagorinsky-cs", type=float, default=0.0)
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--total-timesteps", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--history-len", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=8000)
    parser.add_argument("--eval-interval", type=int, default=1200)
    parser.add_argument("--eval-phases", type=int, nargs="+", default=[0, 325, 650, 975])
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/afc_run"))
    parser.add_argument("--save-gif", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_train_afc(
        algo=args.algo,
        reynolds=args.reynolds,
        smagorinsky_cs=args.smagorinsky_cs,
        backend=args.backend,
        device=args.device,
        total_timesteps=args.total_timesteps,
        seed=args.seed,
        history_len=args.history_len,
        warmup_steps=args.warmup_steps,
        eval_interval=args.eval_interval,
        eval_phases=tuple(args.eval_phases),
        out_dir=args.out_dir,
        save_gif=args.save_gif,
    )


if __name__ == "__main__":
    main()
