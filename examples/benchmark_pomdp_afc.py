"""Systematic GPU-Native POMDP Benchmark: Surface Wall-Cp GRU-PPO vs. MLP-PPO vs. Wake Oracle.

Evaluates 100% fair single-frame (`history_len=1`) wall-mounted surface pressure POMDP control
across laminar (Re=100) and turbulent LES (Re=800, Cs=0.14) wakes, under both clean and noisy
pressure sensors, comparing memoryless MLP-PPO, recurrent GRU-PPO, and a 66-probe full-wake
Oracle upper bound.

Exports:
  - `docs/assets/pomdp_gru_afc_benchmark.png` (2x2 multi-seed convergence & ablation figure)
  - `docs/assets/surface_pomdp_afc.gif` (Uncontrolled vs. Surface GRU-PPO with zero wake probes)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from _pomdp_viz import export_pomdp_benchmark_figure, export_surface_pomdp_gif  # noqa: E402
from train_afc_batched import resolve_backend  # noqa: E402
from train_afc_recurrent import run_train_afc_recurrent  # noqa: E402


def _run_group(
    *,
    seeds: tuple[int, ...],
    policy: str,
    probe_layout: str,
    history_len: int,
    obs_noise_std: float,
    reynolds: float,
    smagorinsky_cs: float,
    total_timesteps: int,
    eval_phases: tuple[int, ...],
    eval_every_updates: int,
    common_train_kw: dict[str, Any],
    verbose: int,
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        res = run_train_afc_recurrent(
            policy=policy,  # type: ignore[arg-type]
            probe_layout=probe_layout,  # type: ignore[arg-type]
            history_len=history_len,
            obs_noise_std=obs_noise_std,
            reynolds=reynolds,
            smagorinsky_cs=smagorinsky_cs,
            total_timesteps=total_timesteps,
            eval_phases=eval_phases,
            eval_every_updates=eval_every_updates,
            seed=seed,
            verbose=verbose,
            **common_train_kw,
        )
        runs.append(res)
    return runs


def _fmt_mean_std(runs: list[dict[str, Any]], key: str, fmt: str = "+.2f") -> str:
    arr = np.array([r["final_eval"][key] for r in runs], dtype=np.float64)
    if len(arr) == 1:
        return format(float(arr[0]), fmt)
    return f"{format(float(arr.mean()), fmt)} +/- {arr.std():.2f}"


def _print_summary_table(summary: dict[str, Any]) -> None:
    print("\n=== POMDP Surface-Sensor AFC Benchmark Summary (4-Phase Deterministic Eval) ===")
    header = (
        f"{'Regime & Policy':34s} | {'Return':15s} | {'Drag Red (%)':15s} | "
        f"{'Lift RMS (%)':15s} | {'|a|_rms':11s} | {'Steps/s':8s}"
    )
    print(header)
    print("-" * len(header))
    rows = [
        ("Re=100 Clean | Surface MLP (h=1)", summary["re100_clean"]["surface_mlp"]),
        ("Re=100 Clean | Surface GRU (h=1)", summary["re100_clean"]["surface_gru"]),
        ("Re=100 Clean | Wake Oracle (h=2)", summary["re100_clean"]["wake_oracle"]),
        ("Re=100 Noisy | Surface MLP (h=1)", summary["re100_noisy"]["surface_mlp"]),
        ("Re=100 Noisy | Surface GRU (h=1)", summary["re100_noisy"]["surface_gru"]),
        ("Re=800 Clean | Surface MLP (h=1)", summary["re800_clean"]["surface_mlp"]),
        ("Re=800 Clean | Surface GRU (h=1)", summary["re800_clean"]["surface_gru"]),
        ("Re=800 Clean | Wake Oracle (h=2)", summary["re800_clean"]["wake_oracle"]),
        ("Re=800 Noisy | Surface MLP (h=1)", summary["re800_noisy"]["surface_mlp"]),
        ("Re=800 Noisy | Surface GRU (h=1)", summary["re800_noisy"]["surface_gru"]),
    ]
    for label, runs in rows:
        sps = float(np.mean([r["env_steps_per_sec"] for r in runs]))
        print(
            f"{label:34s} | {_fmt_mean_std(runs, 'mean_return'):15s} | "
            f"{_fmt_mean_std(runs, 'mean_drag_reduction_pct'):15s} | "
            f"{_fmt_mean_std(runs, 'mean_cl_rms_reduction_pct'):15s} | "
            f"{_fmt_mean_std(runs, 'mean_act_rms', '.3f'):11s} | {sps:8.1f}"
        )


def run_benchmark_pomdp(
    *,
    backend: str = "auto",
    seeds: tuple[int, ...] = (0, 1, 2),
    num_envs: int = 16,
    rollout_steps: int = 40,
    total_timesteps_re100: int = 38400,
    total_timesteps_re800: int = 44800,
    re100_noise_std: float = 0.20,
    re800_noise_std: float = 0.50,
    eval_every_updates: int = 10,
    eval_phases_re100: tuple[int, ...] = (0, 325, 650, 975),
    eval_phases_re800: tuple[int, ...] = (0, 260, 520, 780),
    grid: tuple[int, int, float] = (320, 128, 20.0),
    sponge: tuple[int, float] = (32, 0.5),
    warmup_steps: int = 8000,
    n_substeps: int = 100,
    ramp_chunks: int = 5,
    max_steps: int = 80,
    gif_steps: int = 64,
    out_dir: str | Path = "outputs/pomdp_benchmark",
    fig_path: str | Path = "docs/assets/pomdp_gru_afc_benchmark.png",
    gif_path: str | Path = "docs/assets/surface_pomdp_afc.gif",
    verbose: int = 1,
) -> dict[str, Any]:
    """Run all laminar/turbulent clean/noisy POMDP benchmarks and export PNG + GIF assets."""
    resolved = resolve_backend(backend)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    common_train_kw: dict[str, Any] = dict(
        backend=resolved, num_envs=num_envs, rollout_steps=rollout_steps,
        update_epochs=6, num_minibatches=4, target_kl=0.03, lr=3e-4,
        grid=grid, sponge=sponge, warmup_steps=warmup_steps,
        n_substeps=n_substeps, ramp_chunks=ramp_chunks, max_steps=max_steps,
        out_dir=out_root / "runs",
    )

    re100_clean = {
        "surface_mlp": _run_group(
            seeds=seeds, policy="mlp", probe_layout="surface", history_len=1,
            obs_noise_std=0.0, reynolds=100.0, smagorinsky_cs=0.0,
            total_timesteps=total_timesteps_re100, eval_phases=eval_phases_re100,
            eval_every_updates=eval_every_updates, common_train_kw=common_train_kw,
            verbose=verbose,
        ),
        "surface_gru": _run_group(
            seeds=seeds, policy="gru", probe_layout="surface", history_len=1,
            obs_noise_std=0.0, reynolds=100.0, smagorinsky_cs=0.0,
            total_timesteps=total_timesteps_re100, eval_phases=eval_phases_re100,
            eval_every_updates=eval_every_updates, common_train_kw=common_train_kw,
            verbose=verbose,
        ),
        "wake_oracle": _run_group(
            seeds=seeds, policy="mlp", probe_layout="wake", history_len=2,
            obs_noise_std=0.0, reynolds=100.0, smagorinsky_cs=0.0,
            total_timesteps=total_timesteps_re100, eval_phases=eval_phases_re100,
            eval_every_updates=eval_every_updates, common_train_kw=common_train_kw,
            verbose=verbose,
        ),
    }

    re100_noisy = {
        "surface_mlp": _run_group(
            seeds=seeds, policy="mlp", probe_layout="surface", history_len=1,
            obs_noise_std=re100_noise_std, reynolds=100.0, smagorinsky_cs=0.0,
            total_timesteps=total_timesteps_re100, eval_phases=eval_phases_re100,
            eval_every_updates=eval_every_updates, common_train_kw=common_train_kw,
            verbose=verbose,
        ),
        "surface_gru": _run_group(
            seeds=seeds, policy="gru", probe_layout="surface", history_len=1,
            obs_noise_std=re100_noise_std, reynolds=100.0, smagorinsky_cs=0.0,
            total_timesteps=total_timesteps_re100, eval_phases=eval_phases_re100,
            eval_every_updates=eval_every_updates, common_train_kw=common_train_kw,
            verbose=verbose,
        ),
    }

    re800_clean = {
        "surface_mlp": _run_group(
            seeds=seeds, policy="mlp", probe_layout="surface", history_len=1,
            obs_noise_std=0.0, reynolds=800.0, smagorinsky_cs=0.14,
            total_timesteps=total_timesteps_re800, eval_phases=eval_phases_re800,
            eval_every_updates=eval_every_updates, common_train_kw=common_train_kw,
            verbose=verbose,
        ),
        "surface_gru": _run_group(
            seeds=seeds, policy="gru", probe_layout="surface", history_len=1,
            obs_noise_std=0.0, reynolds=800.0, smagorinsky_cs=0.14,
            total_timesteps=total_timesteps_re800, eval_phases=eval_phases_re800,
            eval_every_updates=eval_every_updates, common_train_kw=common_train_kw,
            verbose=verbose,
        ),
        "wake_oracle": _run_group(
            seeds=seeds, policy="mlp", probe_layout="wake", history_len=2,
            obs_noise_std=0.0, reynolds=800.0, smagorinsky_cs=0.14,
            total_timesteps=total_timesteps_re800, eval_phases=eval_phases_re800,
            eval_every_updates=eval_every_updates, common_train_kw=common_train_kw,
            verbose=verbose,
        ),
    }

    re800_noisy = {
        "surface_mlp": _run_group(
            seeds=seeds, policy="mlp", probe_layout="surface", history_len=1,
            obs_noise_std=re800_noise_std, reynolds=800.0, smagorinsky_cs=0.14,
            total_timesteps=total_timesteps_re800, eval_phases=eval_phases_re800,
            eval_every_updates=eval_every_updates, common_train_kw=common_train_kw,
            verbose=verbose,
        ),
        "surface_gru": _run_group(
            seeds=seeds, policy="gru", probe_layout="surface", history_len=1,
            obs_noise_std=re800_noise_std, reynolds=800.0, smagorinsky_cs=0.14,
            total_timesteps=total_timesteps_re800, eval_phases=eval_phases_re800,
            eval_every_updates=eval_every_updates, common_train_kw=common_train_kw,
            verbose=verbose,
        ),
    }

    summary: dict[str, Any] = {
        "config": {
            "backend": resolved,
            "seeds": list(seeds),
            "num_envs": int(num_envs),
            "rollout_steps": int(rollout_steps),
            "total_timesteps_re100": int(total_timesteps_re100),
            "total_timesteps_re800": int(total_timesteps_re800),
            "re100_noise_std": float(re100_noise_std),
            "re800_noise_std": float(re800_noise_std),
        },
        "re100_clean": re100_clean,
        "re100_noisy": re100_noisy,
        "re800_clean": re800_clean,
        "re800_noisy": re800_noisy,
    }
    summary_path = out_root / "pomdp_benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if verbose:
        _print_summary_table(summary)

    exported_fig = export_pomdp_benchmark_figure(summary, Path(fig_path))
    best_gru = max(re100_clean["surface_gru"], key=lambda r: float(r["final_eval"]["mean_return"]))
    gif_phase = eval_phases_re100[1] if len(eval_phases_re100) > 1 else eval_phases_re100[0]
    exported_gif = export_surface_pomdp_gif(
        Path(best_gru["checkpoint_path"]),
        Path(gif_path),
        backend=resolved,
        n_steps=gif_steps,
        phase_steps=gif_phase,
        grid=grid,
        sponge=sponge,
        warmup_steps=warmup_steps,
        n_substeps=n_substeps,
        ramp_chunks=ramp_chunks,
    )
    if verbose:
        gif_mb = exported_gif.stat().st_size / (1024 * 1024)
        print(f"\nExported figure: {exported_fig}")
        print(f"Exported GIF:    {exported_gif} ({gif_mb:.2f} MB)")

    summary["figure_path"] = str(exported_fig)
    summary["gif_path"] = str(exported_gif)
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run full GPU-Native Surface POMDP GRU-PPO benchmark.")
    p.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=40)
    p.add_argument("--re100-steps", type=int, default=38400)
    p.add_argument("--re800-steps", type=int, default=44800)
    p.add_argument("--re100-noise", type=float, default=0.20)
    p.add_argument("--re800-noise", type=float, default=0.50)
    p.add_argument("--out-dir", type=str, default="outputs/pomdp_benchmark")
    p.add_argument("--fig-path", type=str, default="docs/assets/pomdp_gru_afc_benchmark.png")
    p.add_argument("--gif-path", type=str, default="docs/assets/surface_pomdp_afc.gif")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    run_benchmark_pomdp(
        backend=args.backend,
        seeds=seeds,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        total_timesteps_re100=args.re100_steps,
        total_timesteps_re800=args.re800_steps,
        re100_noise_std=args.re100_noise,
        re800_noise_std=args.re800_noise,
        out_dir=args.out_dir,
        fig_path=args.fig_path,
        gif_path=args.gif_path,
    )


if __name__ == "__main__":
    main()
