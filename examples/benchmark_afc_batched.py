"""End-to-end GPU-Native Batched PPO vs. Single-Env SB3 PPO benchmark & figure generator.

Runs:
  1. Re=100: 3-seed GPU-Native Batched PPO (B=16, 4D batched DLPack) vs. same-machine v0.4
     single-env SB3 PPO (plus documented v0.3d single-env SB3 PPO / SAC references).
  2. Re=800, Cs=0.14 LES: GPU-Native Batched PPO turbulent AFC verification.
Exports a publication-ready dual-panel comparison figure to `docs/assets/batched_ppo_benchmark.png`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from train_afc_batched import evaluate_multiphase_single, resolve_backend, run_train_afc_batched  # noqa: E402

# Documented v0.3d single-env RTX 4070 Ti SUPER baselines (Re=100, 3 seeds x 12,000 steps).
_V03D_BASELINES = {
    "v0.3d PPO (1-env)": {
        "train_wall_time_s": 77.5,
        "env_steps_per_sec": 12000.0 / 77.5,
        "mean_return": 10.28,
        "drag_reduction_pct": 10.15,
        "cl_rms_reduction_pct": 51.12,
    },
    "v0.3d SAC (1-env)": {
        "train_wall_time_s": 161.6,
        "env_steps_per_sec": 12000.0 / 161.6,
        "mean_return": 10.49,
        "drag_reduction_pct": 9.06,
        "cl_rms_reduction_pct": 57.63,
    },
}


def run_single_env_sb3_timed(
    *,
    seeds: tuple[int, ...],
    total_timesteps: int,
    eval_interval: int,
    eval_phases: tuple[int, ...],
    backend: str,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Run same-machine v0.4 single-env SB3 PPO with eval-excluded wall-clock timestamps."""
    from stable_baselines3.common.callbacks import BaseCallback
    from train_afc import build_sb3_model, make_afc_env

    resolved = resolve_backend(backend)
    max_phase = max(eval_phases) + (eval_phases[1] - eval_phases[0] if len(eval_phases) > 1 else 0)
    results: list[dict[str, Any]] = []

    for seed in seeds:
        train_env = make_afc_env(
            backend=resolved, reynolds=100.0, smagorinsky_cs=0.0, history_len=2,
            randomize_phase=True, max_phase_steps=max_phase, warmup_steps=8000,
        )
        eval_env = make_afc_env(
            backend=resolved, reynolds=100.0, smagorinsky_cs=0.0, history_len=2,
            randomize_phase=False, max_phase_steps=0, warmup_steps=8000,
        )
        train_env.reset(seed=seed)
        eval_env.reset(seed=0, options={"phase_steps": 0})
        unc_cache: dict[int, dict[str, Any]] = {}
        evaluate_multiphase_single(eval_env, None, eval_phases, 80, unc_cache)

        class _TimedEvalCB(BaseCallback):
            def __init__(self, env: Any, cache: dict[int, dict[str, Any]]) -> None:
                super().__init__(verbose=0)
                self._env = env
                self._cache = cache
                self.curve: list[dict[str, float | int]] = []
                self.train_time_s = 0.0
                self._t_mark = 0.0
                self._logged: set[int] = set()

            def _record(self, step: int) -> None:
                if step in self._logged:
                    return
                self._logged.add(step)

                def _pred(obs: Any) -> float:
                    act, _ = self.model.predict(obs, deterministic=True)
                    return float(np.asarray(act, dtype=np.float64).ravel()[0])

                res = evaluate_multiphase_single(self._env, _pred, eval_phases, 80, self._cache)
                self.curve.append({
                    "timesteps": int(step),
                    "train_wall_time_s": float(self.train_time_s),
                    "episode_return": float(res["mean_return"]),
                    "drag_reduction_pct": float(res["mean_drag_reduction_pct"]),
                    "cl_rms_reduction_pct": float(res["mean_cl_rms_reduction_pct"]),
                    "act_rms": float(res["mean_act_rms"]),
                })

            def _on_training_start(self) -> None:
                self._record(0)
                self._t_mark = time.perf_counter()

            def _on_step(self) -> bool:
                if self.num_timesteps < total_timesteps and self.num_timesteps % eval_interval == 0:
                    self.train_time_s += time.perf_counter() - self._t_mark
                    self._record(int(self.num_timesteps))
                    self._t_mark = time.perf_counter()
                return True

            def _on_training_end(self) -> None:
                self.train_time_s += time.perf_counter() - self._t_mark
                self._record(int(self.num_timesteps))

        cb = _TimedEvalCB(eval_env, unc_cache)
        print(f"=== Single-Env SB3 PPO (v0.4 fused CUDA) seed={seed} | steps={total_timesteps} ===")
        model = build_sb3_model(
            "ppo", train_env, seed=seed, device="cpu", total_timesteps=total_timesteps
        )
        model.learn(total_timesteps=total_timesteps, callback=cb)
        final = evaluate_multiphase_single(
            eval_env,
            lambda o, m=model: float(np.asarray(m.predict(o, deterministic=True)[0]).ravel()[0]),
            eval_phases, 80, unc_cache,
        )
        sps = total_timesteps / max(cb.train_time_s, 1e-9)
        print(
            f"Done Single-Env PPO seed={seed} in {cb.train_time_s:.2f}s ({sps:,.0f} env steps/s) "
            f"| ret={final['mean_return']:+.2f}, Cd={final['mean_drag_reduction_pct']:+.2f}%, "
            f"Cl_rms={final['mean_cl_rms_reduction_pct']:+.2f}%"
        )
        results.append({
            "seed": seed,
            "total_timesteps": total_timesteps,
            "train_wall_time_s": cb.train_time_s,
            "env_steps_per_sec": sps,
            "learning_curve": cb.curve,
            "eval_4phase": final,
        })
        train_env.close()
        eval_env.close()

    (out_dir / "single_ppo_v04.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _aggregate_curve(
    runs: list[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = np.mean([[pt["train_wall_time_s"] for pt in r["learning_curve"]] for r in runs], axis=0)
    rets = np.array([[pt["episode_return"] for pt in r["learning_curve"]] for r in runs])
    return times, rets.mean(axis=0), rets.std(axis=0)


def export_benchmark_figure(
    batched_runs: list[dict[str, Any]],
    single_runs: list[dict[str, Any]],
    les_run: dict[str, Any] | None,
    fig_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=140)

    # Left panel: Wall-Clock Time (s) vs 4-Phase Eval Return.
    bt, bm, bs = _aggregate_curve(batched_runs)
    st, sm, ss = _aggregate_curve(single_runs)
    ax_l.plot(bt, bm, "o-", color="#2563eb", lw=2.3, ms=5.0,
              label=f"GPU-Native Batched PPO (B={batched_runs[0]['num_envs']})")
    ax_l.fill_between(bt, bm - bs, bm + bs, color="#2563eb", alpha=0.18)
    ax_l.plot(st, sm, "s--", color="#d97706", lw=2.0, ms=4.5, label="Single-Env SB3 PPO (v0.4)")
    ax_l.fill_between(st, sm - ss, sm + ss, color="#d97706", alpha=0.15)
    ax_l.axhline(
        _V03D_BASELINES["v0.3d SAC (1-env)"]["mean_return"],
        color="#64748b", ls=":", lw=1.4,
        label="v0.3d Single-Env SAC Final (+10.49 @ 161.6s)",
    )
    ax_l.set_xlabel("Training Wall-Clock Time (s, eval excluded)")
    ax_l.set_ylabel("4-Phase Deterministic Eval Return")
    ax_l.set_title("Re = 100 Convergence vs. Wall-Clock Time (3 seeds)")
    ax_l.legend(loc="lower right", frameon=True, fontsize=8.8)
    ax_l.grid(alpha=0.28)

    # Right panel: End-to-End RL Training Throughput (Env Steps / sec) + 4-Phase Control summary.
    b_sps = float(np.mean([r["env_steps_per_sec"] for r in batched_runs]))
    s_sps = float(np.mean([r["env_steps_per_sec"] for r in single_runs]))
    v03_ppo_sps = _V03D_BASELINES["v0.3d PPO (1-env)"]["env_steps_per_sec"]
    v03_sac_sps = _V03D_BASELINES["v0.3d SAC (1-env)"]["env_steps_per_sec"]

    labels = ["v0.3d SAC\n(1-env)", "v0.3d PPO\n(1-env)", "v0.4 PPO\n(1-env)",
              f"v0.4c GPU PPO\n(B={batched_runs[0]['num_envs']})"]
    vals = [v03_sac_sps, v03_ppo_sps, s_sps, b_sps]
    colors = ["#94a3b8", "#f59e0b", "#ea580c", "#2563eb"]

    if les_run is not None:
        labels.append(f"v0.4c LES PPO\n(Re=800, B={les_run['num_envs']})")
        vals.append(float(les_run["env_steps_per_sec"]))
        colors.append("#059669")

    x = np.arange(len(labels))
    bars = ax_r.bar(x, vals, width=0.58, color=colors, edgecolor="#1e293b", linewidth=0.7)
    ax_r.set_xticks(x, labels, fontsize=8.8)
    ax_r.set_ylabel("End-to-End RL Throughput (Env Steps / s)")
    ax_r.set_title("Training Throughput (RTX 4070 Ti SUPER CUDA)")
    ax_r.set_ylim(0.0, max(vals) * 1.24)
    ax_r.grid(axis="y", alpha=0.28)

    for bar, val in zip(bars, vals, strict=True):
        ratio = val / v03_ppo_sps
        ax_r.text(
            bar.get_x() + bar.get_width() * 0.5,
            val + max(vals) * 0.025,
            f"{val:,.0f}\n({ratio:.1f}x)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold",
        )

    b_cd = float(np.mean([r["eval_4phase"]["mean_drag_reduction_pct"] for r in batched_runs]))
    b_cl = float(np.mean([r["eval_4phase"]["mean_cl_rms_reduction_pct"] for r in batched_runs]))
    note = f"Re=100 Batched PPO 4-phase: Cd -{b_cd:.1f}%, Cl_rms -{b_cl:.1f}%"
    if les_run is not None:
        l_cd = float(les_run["eval_4phase"]["mean_drag_reduction_pct"])
        l_cl = float(les_run["eval_4phase"]["mean_cl_rms_reduction_pct"])
        note += f"  |  Re=800 LES: Cd -{l_cd:.1f}%, Cl_rms -{l_cl:.1f}%"
    fig.suptitle(note, fontsize=9.8, y=0.99, color="#1e293b")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)
    print(f"Saved figure: {fig_path} ({fig_path.stat().st_size / 1024.0:.1f} KB)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark GPU-Native Batched PPO vs Single-Env.")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--rollout-steps", type=int, default=40)
    parser.add_argument("--batched-timesteps", type=int, default=25600)
    parser.add_argument("--single-timesteps", type=int, default=12000)
    parser.add_argument("--les-timesteps", type=int, default=32000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/bench_batched_ppo"))
    parser.add_argument(
        "--fig-path", type=Path, default=Path("docs/assets/batched_ppo_benchmark.png")
    )
    parser.add_argument("--skip-les", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    re100_phases = (0, 325, 650, 975)

    batched_runs = [
        run_train_afc_batched(
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            reynolds=100.0,
            smagorinsky_cs=0.0,
            backend=args.backend,
            total_timesteps=args.batched_timesteps,
            seed=s,
            eval_every_updates=4,
            eval_phases=re100_phases,
            out_dir=args.out_dir / "re100_batched",
        )
        for s in args.seeds
    ]

    single_runs = run_single_env_sb3_timed(
        seeds=tuple(args.seeds),
        total_timesteps=args.single_timesteps,
        eval_interval=2000,
        eval_phases=re100_phases,
        backend=args.backend,
        out_dir=args.out_dir,
    )

    les_run: dict[str, Any] | None = None
    if not args.skip_les:
        les_run = run_train_afc_batched(
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            reynolds=800.0,
            smagorinsky_cs=0.14,
            backend=args.backend,
            total_timesteps=args.les_timesteps,
            seed=0,
            warmup_steps=10000,
            eval_every_updates=5,
            eval_phases=(0, 260, 520, 780),
            out_dir=args.out_dir / "re800_les_batched",
        )

    export_benchmark_figure(batched_runs, single_runs, les_run, args.fig_path)

    summary = {
        "re100_batched_ppo": {
            "num_envs": args.num_envs,
            "timesteps": batched_runs[0]["total_timesteps"],
            "mean_wall_time_s": float(np.mean([r["train_wall_time_s"] for r in batched_runs])),
            "std_wall_time_s": float(np.std([r["train_wall_time_s"] for r in batched_runs])),
            "mean_env_steps_per_sec": float(
                np.mean([r["env_steps_per_sec"] for r in batched_runs])
            ),
            "mean_return": float(np.mean([r["eval_4phase"]["mean_return"] for r in batched_runs])),
            "std_return": float(np.std([r["eval_4phase"]["mean_return"] for r in batched_runs])),
            "mean_drag_red_pct": float(
                np.mean([r["eval_4phase"]["mean_drag_reduction_pct"] for r in batched_runs])
            ),
            "std_drag_red_pct": float(
                np.std([r["eval_4phase"]["mean_drag_reduction_pct"] for r in batched_runs])
            ),
            "mean_cl_rms_red_pct": float(
                np.mean([r["eval_4phase"]["mean_cl_rms_reduction_pct"] for r in batched_runs])
            ),
            "std_cl_rms_red_pct": float(
                np.std([r["eval_4phase"]["mean_cl_rms_reduction_pct"] for r in batched_runs])
            ),
            "mean_act_rms": float(
                np.mean([r["eval_4phase"]["mean_act_rms"] for r in batched_runs])
            ),
        },
        "re100_single_ppo_v04": {
            "timesteps": args.single_timesteps,
            "mean_wall_time_s": float(np.mean([r["train_wall_time_s"] for r in single_runs])),
            "std_wall_time_s": float(np.std([r["train_wall_time_s"] for r in single_runs])),
            "mean_env_steps_per_sec": float(np.mean([r["env_steps_per_sec"] for r in single_runs])),
            "mean_return": float(np.mean([r["eval_4phase"]["mean_return"] for r in single_runs])),
            "std_return": float(np.std([r["eval_4phase"]["mean_return"] for r in single_runs])),
            "mean_drag_red_pct": float(
                np.mean([r["eval_4phase"]["mean_drag_reduction_pct"] for r in single_runs])
            ),
            "mean_cl_rms_red_pct": float(
                np.mean([r["eval_4phase"]["mean_cl_rms_reduction_pct"] for r in single_runs])
            ),
        },
        "re800_les_batched_ppo": les_run["eval_4phase"] if les_run else None,
        "re800_les_meta": (
            {
                "timesteps": les_run["total_timesteps"],
                "train_wall_time_s": les_run["train_wall_time_s"],
                "env_steps_per_sec": les_run["env_steps_per_sec"],
            }
            if les_run
            else None
        ),
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
