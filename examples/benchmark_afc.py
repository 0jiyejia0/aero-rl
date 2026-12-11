"""Multi-algorithm, multi-seed deep RL benchmark suite on CylinderAFCEnv (PPO / SAC / TD3).

Requires optional RL dependencies: `pip install -e ".[rl]"` (torch + stable-baselines3).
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

from demo_cylinder_afc import AntisymmetricProbePolicy, optimize_cem  # noqa: E402
from train_afc import (  # noqa: E402
    ALGO_CHOICES,
    evaluate_multiphase,
    make_afc_env,
    resolve_backend,
    run_train_afc,
)

_ALGO_STYLE: dict[str, tuple[str, str]] = {
    "ppo": ("PPO", "#0072B2"),
    "sac": ("SAC", "#D55E00"),
    "td3": ("TD3", "#009E73"),
}


def compute_cem_reference(
    *,
    backend: str,
    reynolds: float,
    smagorinsky_cs: float,
    eval_phases: tuple[int, ...],
    grid: tuple[int, int, float],
    sponge: tuple[int, float],
    warmup_steps: int,
    n_substeps: int,
    ramp_chunks: int,
    max_steps: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the zero-PyTorch 13-D antisymmetric CEM baseline under the exact 4-phase protocol."""
    env = make_afc_env(
        backend=backend, reynolds=reynolds, smagorinsky_cs=smagorinsky_cs,
        history_len=2, randomize_phase=False, max_phase_steps=0,
        grid=grid, sponge=sponge, warmup_steps=warmup_steps,
        n_substeps=n_substeps, ramp_chunks=ramp_chunks, max_steps=max_steps,
    )
    env.reset(seed=0, options={"phase_steps": 0})
    policy = AntisymmetricProbePolicy(env)
    print("=== Computing 13-D Antisymmetric CEM Reference Baseline ===")
    best_w = optimize_cem(
        env, policy, seed=seed, n_iters=12, pop_size=18, elite_k=5,
        train_steps=min(50, max_steps),
    )
    unc_cache: dict[int, dict[str, Any]] = {}
    res = evaluate_multiphase(
        env, lambda obs: policy.act(best_w, obs), eval_phases, max_steps, unc_cache
    )
    env.close()
    print(
        f"CEM 4-phase ref: return={res['mean_return']:+.2f}, "
        f"Cd={res['mean_drag_reduction_pct']:+.2f}%, "
        f"Cl_rms={res['mean_cl_rms_reduction_pct']:+.2f}%, |a|_rms={res['mean_act_rms']:.3f}"
    )
    return res


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cross-seed mean and std for learning curves and final 4-phase metrics."""
    steps = [int(pt["timesteps"]) for pt in runs[0]["learning_curve"]]
    ret_mat = np.array(
        [[float(pt["episode_return"]) for pt in r["learning_curve"]] for r in runs],
        dtype=np.float64,
    )
    cd_curve = np.array(
        [[float(pt["drag_reduction_pct"]) for pt in r["learning_curve"]] for r in runs],
        dtype=np.float64,
    )

    def _mean_std(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}

    return {
        "n_seeds": len(runs),
        "timesteps": steps,
        "curve_return_mean": np.mean(ret_mat, axis=0).tolist(),
        "curve_return_std": np.std(ret_mat, axis=0).tolist(),
        "curve_drag_mean": np.mean(cd_curve, axis=0).tolist(),
        "curve_drag_std": np.std(cd_curve, axis=0).tolist(),
        "return": _mean_std([float(r["eval_4phase"]["mean_return"]) for r in runs]),
        "drag_reduction_pct": _mean_std(
            [float(r["eval_4phase"]["mean_drag_reduction_pct"]) for r in runs]
        ),
        "cl_rms_reduction_pct": _mean_std(
            [float(r["eval_4phase"]["mean_cl_rms_reduction_pct"]) for r in runs]
        ),
        "act_rms": _mean_std([float(r["eval_4phase"]["mean_act_rms"]) for r in runs]),
        "wall_time_s": _mean_std([float(r["wall_time_s"]) for r in runs]),
    }


def plot_benchmark_summary(
    summary: dict[str, Any],
    fig_path: Path,
) -> Path:
    """Export publication-style learning curves (left) and 4-phase suppression bars (right)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    algos = list(summary["algorithms"].keys())
    unc = summary["uncontrolled"]
    cem = summary.get("cem_baseline")

    fig = Figure(figsize=(10.6, 4.3), dpi=135, facecolor="#ffffff")
    canvas = FigureCanvasAgg(fig)
    ax_lc, ax_bar = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.24})

    # Left panel: multi-seed learning curves (Env Steps vs Eval Episode Return).
    for algo in algos:
        agg = summary["algorithms"][algo]
        label, color = _ALGO_STYLE.get(algo, (algo.upper(), "#333333"))
        xs = np.asarray(agg["timesteps"], dtype=np.float64)
        mu = np.asarray(agg["curve_return_mean"], dtype=np.float64)
        sd = np.asarray(agg["curve_return_std"], dtype=np.float64)
        ax_lc.plot(xs, mu, "-o", markersize=3.2, lw=2.0, color=color, label=label)
        ax_lc.fill_between(xs, mu - sd, mu + sd, color=color, alpha=0.18)

    ax_lc.axhline(
        float(unc["mean_return"]), ls="--", lw=1.2, color="#6c757d", label="Uncontrolled"
    )
    if cem is not None:
        ax_lc.axhline(
            float(cem["mean_return"]), ls="-.", lw=1.4, color="#6A4C93", label="CEM (13-D)"
        )
    ax_lc.set_title(
        f"Learning Curves (Re={summary['reynolds']:g}, mean ± 1 std, {summary['n_seeds']} seeds)",
        fontsize=10.0, fontweight="bold", pad=8,
    )
    ax_lc.set_xlabel("Environment Steps", fontsize=9.2)
    ax_lc.set_ylabel("Eval Episode Return", fontsize=9.2)
    ax_lc.grid(alpha=0.25, linewidth=0.7)
    ax_lc.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92, ncol=2)
    ax_lc.tick_params(labelsize=8.2)

    # Right panel: 4-phase steady-state Drag Reduction (%) & Lift RMS Suppression (%).
    labels = [_ALGO_STYLE.get(a, (a.upper(), "#333333"))[0] for a in algos]
    cd_means = [float(summary["algorithms"][a]["drag_reduction_pct"]["mean"]) for a in algos]
    cd_stds = [float(summary["algorithms"][a]["drag_reduction_pct"]["std"]) for a in algos]
    cl_means = [float(summary["algorithms"][a]["cl_rms_reduction_pct"]["mean"]) for a in algos]
    cl_stds = [float(summary["algorithms"][a]["cl_rms_reduction_pct"]["std"]) for a in algos]
    if cem is not None:
        labels.append("CEM\n(13-D)")
        cd_means.append(float(cem["mean_drag_reduction_pct"]))
        cd_stds.append(0.0)
        cl_means.append(float(cem["mean_cl_rms_reduction_pct"]))
        cl_stds.append(0.0)

    x_pos = np.arange(len(labels), dtype=np.float64)
    width = 0.36
    b1 = ax_bar.bar(
        x_pos - width / 2, cd_means, width, yerr=cd_stds, capsize=3.5,
        color="#0077b6", alpha=0.90, error_kw={"lw": 1.1, "ecolor": "#1d3557"},
        label="Drag Reduction (%)",
    )
    b2 = ax_bar.bar(
        x_pos + width / 2, cl_means, width, yerr=cl_stds, capsize=3.5,
        color="#e76f51", alpha=0.90, error_kw={"lw": 1.1, "ecolor": "#6b2714"},
        label="Lift RMS Suppression (%)",
    )
    ax_bar.axhline(0.0, color="#333333", lw=0.8)

    all_tops = [m + s for m, s in zip(cd_means + cl_means, cd_stds + cl_stds, strict=True)]
    all_bots = [m - s for m, s in zip(cd_means + cl_means, cd_stds + cl_stds, strict=True)]
    y_max = max(max(all_tops, default=10.0) * 1.24, 15.0)
    y_min = min(0.0, min(all_bots, default=0.0) * 1.18)
    ax_bar.set_ylim(y_min, y_max)

    span = y_max - y_min
    for bars, stds in ((b1, cd_stds), (b2, cl_stds)):
        for bar, sd_v in zip(bars, stds, strict=True):
            h = float(bar.get_height())
            y_txt = h + sd_v + 0.025 * span if h >= 0 else h - sd_v - 0.05 * span
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0, y_txt, f"{h:.1f}%",
                ha="center", va="bottom" if h >= 0 else "top", fontsize=7.6, fontweight="bold",
            )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(labels, fontsize=8.8)
    ax_bar.set_ylabel("Reduction vs. Uncontrolled (%)", fontsize=9.2)
    ax_bar.set_title(
        "4-Phase Steady-State Control Performance", fontsize=10.0, fontweight="bold", pad=8
    )
    ax_bar.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax_bar.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
    ax_bar.tick_params(labelsize=8.2)

    fig.subplots_adjust(left=0.07, right=0.985, top=0.89, bottom=0.14)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(str(fig_path))
    return fig_path


def _format_summary_table(summary: dict[str, Any]) -> str:
    hdr = (
        "| Algorithm | 4-Phase Return | Drag Reduction (%) | "
        "Lift RMS Suppression (%) | |a|_rms | Wall Time (s) |"
    )
    lines = [hdr, "|---|---:|---:|---:|---:|---:|"]
    for algo, agg in summary["algorithms"].items():
        name = _ALGO_STYLE.get(algo, (algo.upper(), ""))[0]
        ret, dr, lr = agg["return"], agg["drag_reduction_pct"], agg["cl_rms_reduction_pct"]
        act, wt = agg["act_rms"], agg["wall_time_s"]
        lines.append(
            f"| **{name}** | {ret['mean']:+.2f} ± {ret['std']:.2f} "
            f"| {dr['mean']:+.2f} ± {dr['std']:.2f} "
            f"| {lr['mean']:+.2f} ± {lr['std']:.2f} "
            f"| {act['mean']:.3f} ± {act['std']:.3f} "
            f"| {wt['mean']:.1f} ± {wt['std']:.1f} |"
        )
    cem = summary.get("cem_baseline")
    if cem is not None:
        lines.append(
            f"| **CEM (13-D, v0.3c)** | {cem['mean_return']:+.2f} "
            f"| {cem['mean_drag_reduction_pct']:+.2f} "
            f"| {cem['mean_cl_rms_reduction_pct']:+.2f} "
            f"| {cem['mean_act_rms']:.3f} | ~48.0 |"
        )
    return "\n".join(lines)


def run_benchmark(
    *,
    algos: tuple[str, ...] = ("ppo", "sac", "td3"),
    seeds: tuple[int, ...] = (0, 1, 2),
    reynolds: float = 100.0,
    smagorinsky_cs: float = 0.0,
    total_timesteps: int = 12000,
    eval_interval: int = 1200,
    eval_phases: tuple[int, ...] = (0, 325, 650, 975),
    backend: str = "auto",
    device: str = "auto",
    out_dir: str | Path = "outputs/afc_benchmark",
    fig_path: str | Path = "docs/assets/afc_benchmark_summary.png",
    grid: tuple[int, int, float] = (320, 128, 20.0),
    sponge: tuple[int, float] = (32, 0.5),
    warmup_steps: int = 8000,
    n_substeps: int = 100,
    ramp_chunks: int = 5,
    max_steps: int = 80,
    include_cem: bool = True,
    verbose: int = 1,
) -> tuple[dict[str, Any], Path]:
    """Run multi-algorithm, multi-seed AFC benchmark and export JSON + comparison figure."""
    resolved_backend = resolve_backend(backend)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    all_runs: dict[str, list[dict[str, Any]]] = {}
    for algo in algos:
        algo_runs: list[dict[str, Any]] = []
        for seed in seeds:
            res = run_train_afc(
                algo=algo, reynolds=reynolds, smagorinsky_cs=smagorinsky_cs,
                backend=resolved_backend, device=device,
                total_timesteps=total_timesteps, seed=seed, history_len=2,
                eval_interval=eval_interval, eval_phases=eval_phases,
                out_dir=out_root / algo, save_gif=None,
                grid=grid, sponge=sponge, warmup_steps=warmup_steps,
                n_substeps=n_substeps, ramp_chunks=ramp_chunks, max_steps=max_steps,
                verbose=verbose,
            )
            algo_runs.append(res)
        all_runs[algo] = algo_runs

    first_run = all_runs[algos[0]][0]
    cem_ref = (
        compute_cem_reference(
            backend=resolved_backend, reynolds=reynolds, smagorinsky_cs=smagorinsky_cs,
            eval_phases=eval_phases, grid=grid, sponge=sponge, warmup_steps=warmup_steps,
            n_substeps=n_substeps, ramp_chunks=ramp_chunks, max_steps=max_steps,
        )
        if include_cem
        else None
    )

    summary: dict[str, Any] = {
        "reynolds": float(reynolds),
        "smagorinsky_cs": float(smagorinsky_cs),
        "backend": resolved_backend,
        "total_timesteps": int(total_timesteps),
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "eval_phases": [int(p) for p in eval_phases],
        "uncontrolled": first_run["uncontrolled"],
        "cem_baseline": cem_ref,
        "algorithms": {algo: aggregate_runs(runs) for algo, runs in all_runs.items()},
    }
    summary_path = out_root / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    saved_fig = plot_benchmark_summary(summary, Path(fig_path))
    if verbose:
        print("\n" + _format_summary_table(summary))
        print(
            f"\nSaved benchmark summary -> {summary_path} & {saved_fig} "
            f"({saved_fig.stat().st_size / 1024.0:.1f} KB)"
        )
    return summary, saved_fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-algorithm multi-seed AFC benchmark.")
    parser.add_argument("--algos", nargs="+", choices=ALGO_CHOICES, default=list(ALGO_CHOICES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--reynolds", type=float, default=100.0)
    parser.add_argument("--smagorinsky-cs", type=float, default=0.0)
    parser.add_argument("--total-timesteps", type=int, default=12000)
    parser.add_argument("--eval-interval", type=int, default=1200)
    parser.add_argument("--eval-phases", type=int, nargs="+", default=[0, 325, 650, 975])
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/afc_benchmark"))
    parser.add_argument(
        "--fig-path", type=Path, default=Path("docs/assets/afc_benchmark_summary.png")
    )
    parser.add_argument("--skip-cem", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_benchmark(
        algos=tuple(args.algos),
        seeds=tuple(args.seeds),
        reynolds=args.reynolds,
        smagorinsky_cs=args.smagorinsky_cs,
        total_timesteps=args.total_timesteps,
        eval_interval=args.eval_interval,
        eval_phases=tuple(args.eval_phases),
        backend=args.backend,
        device=args.device,
        out_dir=args.out_dir,
        fig_path=args.fig_path,
        include_cem=not args.skip_cem,
    )


if __name__ == "__main__":
    main()
