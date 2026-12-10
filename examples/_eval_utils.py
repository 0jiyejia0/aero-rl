"""Shared cold-start aerodynamic verification and plotting helpers for Phase 4 examples."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import (
    AirfoilOptEnv,
    AirfoilParams,
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    create_solver,
    naca4_mask,
    render_flow_frame,
    save_gif,
)

ActionFn = Callable[[dict[str, NDArray[np.float32]]], NDArray[np.float32]]


@dataclass(frozen=True, slots=True)
class SteadyAeroMetrics:
    """Cold-start steady-state aerodynamic verification metrics for a single airfoil."""

    params: AirfoilParams
    cd: float
    cl: float
    lift_to_drag: float
    diverged: bool
    frame: NDArray[np.uint8] | None = None


def evaluate_airfoil_steady(
    params: AirfoilParams,
    nx: int = 160,
    ny: int = 64,
    chord: float = 32.0,
    u_inlet: float = 0.06,
    reynolds: float = 100.0,
    total_steps: int = 1800,
    avg_window: int = 600,
    render_frame: bool = True,
    dpi: int = 100,
) -> SteadyAeroMetrics:
    """Run an independent cold-start LBM simulation and average trailing-window Cd / Cl."""
    cfg = SolverConfig(
        nx=nx, ny=ny, nu=(u_inlet * chord) / reynolds, u_inlet=u_inlet, rho0=1.0,
        collision=CollisionModel.TRT, trt_magic=0.25,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    solver = create_solver("cpu", cfg)
    mask = naca4_mask(nx, ny, chord, 0.30 * nx, 0.5 * (ny - 1), params=params)
    solver.set_obstacle_mask(mask)
    solver.reset()
    if total_steps > avg_window:
        solver.step(total_steps - avg_window)

    fx_sum, fy_sum = 0.0, 0.0
    for _ in range(avg_window):
        if solver.is_diverged():
            break
        solver.step(1)
        force = solver.compute_forces()
        fx_sum += force.fx
        fy_sum += force.fy

    if solver.is_diverged():
        return SteadyAeroMetrics(params, 0.0, 0.0, 0.0, diverged=True, frame=None)

    q_inf = 0.5 * (u_inlet**2) * chord
    cd, cl = (fx_sum / avg_window) / q_inf, (fy_sum / avg_window) / q_inf
    frame = (
        render_flow_frame(solver.velocity_x(), solver.velocity_y(), mask, dpi=dpi)
        if render_frame
        else None
    )
    return SteadyAeroMetrics(params, cd, cl, cl / max(cd, 0.05), diverged=False, frame=frame)


def format_metrics_table(baseline: SteadyAeroMetrics, optimized: SteadyAeroMetrics) -> str:
    """Format a readable comparison table for cold-start baseline vs. optimized airfoils."""
    def _row(label: str, m: SteadyAeroMetrics) -> str:
        p = m.params
        return (
            f"{label:<12} | m={p.m:.4f}, p={p.p:.3f}, t={p.t:.4f}, alpha={p.alpha_deg:+6.2f} deg | "
            f"Cd={m.cd:.4f} | Cl={m.cl:+.4f} | Cl/Cd={m.lift_to_drag:+.4f}"
        )

    header = "Cold-Start Steady Aerodynamic Verification (Baseline vs. Optimized)"
    sep = "-" * 96
    return "\n".join(
        [sep, header, sep, _row("Baseline", baseline), _row("Optimized", optimized), sep]
    )


def record_policy_gif(
    env: AirfoilOptEnv,
    action_fn: ActionFn,
    seed: int,
    gif_path: str | Path,
    extra_steady_frames: int = 4,
    fps: int = 5,
) -> tuple[AirfoilParams, list[dict[str, Any]]]:
    """Roll out a deterministic policy on an rgb_array env and export a vorticity GIF."""
    obs, info = env.reset(seed=seed)
    frames: list[NDArray[np.uint8]] = []
    history: list[dict[str, Any]] = [info]

    first = env.render()
    if first is not None:
        frames.append(first)

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, _, terminated, truncated, info = env.step(action_fn(obs))
        history.append(info)
        frame = env.render()
        if frame is not None:
            frames.append(frame)

    # Append a few zero-action frames at the final shape so viewers see the settled wake.
    if not terminated and extra_steady_frames > 0:
        zero_act = np.zeros(4, dtype=np.float32)
        for _ in range(extra_steady_frames):
            _, _, terminated, _, info = env.step(zero_act)
            history.append(info)
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            if terminated:
                break

    save_gif(frames, gif_path, fps=fps)
    p = history[-1]["params"]
    final_params = AirfoilParams(m=p["m"], p=p["p"], t=p["t"], alpha_deg=p["alpha_deg"])
    return final_params, history


def plot_optimization_summary(
    cem_best_curve: list[float],
    rand_best_curve: list[float],
    baseline: SteadyAeroMetrics,
    optimized: SteadyAeroMetrics,
    objective: str,
    out_path: str | Path,
) -> Path:
    """Render a publication-ready summary figure: learning curve + steady vorticity comparison."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11.8, 4.9), dpi=150)
    canvas = FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.12)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.38], wspace=0.16, hspace=0.32)

    ax_curve = fig.add_subplot(gs[:, 0])
    evals = np.arange(1, len(cem_best_curve) + 1)
    ax_curve.plot(evals, cem_best_curve, label="CEM (Cross-Entropy)", color="#1f77b4", lw=2.2)
    ax_curve.plot(evals, rand_best_curve, label="Random Baseline", color="#7f7f7f", lw=1.8, ls="--")
    ylabel = "Best Reward (Cl / Cd)" if objective == "lift_to_drag" else "Best Reward (-Cd)"
    ax_curve.set_title(f"2D Airfoil Optimization ({objective})", fontsize=11, fontweight="bold")
    ax_curve.set_xlabel("Episode Evaluations")
    ax_curve.set_ylabel(ylabel)
    ax_curve.grid(True, alpha=0.3)
    ax_curve.legend(loc="lower right", frameon=True)

    panels = [("Baseline NACA 0012", baseline), ("Optimized Airfoil", optimized)]
    for row, (label, metrics) in enumerate(panels):
        ax_img = fig.add_subplot(gs[row, 1])
        if metrics.frame is not None:
            ax_img.imshow(metrics.frame)
        p = metrics.params
        ax_img.set_title(
            f"{label} (m={p.m:.3f}, p={p.p:.2f}, t={p.t:.3f}, α={p.alpha_deg:+.1f}°)  |  "
            f"Cd={metrics.cd:.3f}, Cl={metrics.cl:+.3f}, L/D={metrics.lift_to_drag:+.2f}",
            fontsize=8.8,
        )
        ax_img.set_axis_off()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(str(out))
    return out
