"""High-resolution 2D Karman vortex street suppression demo (CEM vs. Random + comparison GIF).

Automatically selects the CUDA backend when compiled, falling back cleanly to CPU otherwise.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    ISolver,
    SolverConfig,
    SplitterParams,
    WakeControlEnv,
    available_backends,
    compute_vorticity,
    create_solver,
    cylinder_mask,
    cylinder_splitter_mask,
    save_gif,
)

_STEP_DELTA = np.array([0.45, 0.50, 4.0], dtype=np.float32)


def _decode_target(
    theta: NDArray[np.float64], low: NDArray[np.float32], high: NDArray[np.float32]
) -> NDArray[np.float32]:
    return low + 0.5 * (np.clip(theta, -1.0, 1.0).astype(np.float32) + 1.0) * (high - low)


def _tracking_action(
    obs: dict[str, NDArray[np.float32]], target: NDArray[np.float32]
) -> NDArray[np.float32]:
    return np.clip((target - obs["params"]) / _STEP_DELTA, -1.0, 1.0).astype(np.float32)


def _eval_episode(
    env: WakeControlEnv, target: NDArray[np.float32], seed: int
) -> tuple[float, SplitterParams]:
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
    return score, SplitterParams(
        gap_ratio=p["gap_ratio"], length_ratio=p["length_ratio"], angle_deg=p["angle_deg"]
    )


def run_cem_wake(
    env: WakeControlEnv, n_iters: int, pop_size: int, elite_k: int, seed: int
) -> tuple[SplitterParams, float]:
    """Search optimal 3D splitter plate configuration using Cross-Entropy Method (CEM)."""
    rng = np.random.default_rng(seed)
    low = env.observation_space["params"].low
    high = env.observation_space["params"].high
    mean = np.zeros(3, dtype=np.float64)
    std = np.full(3, 0.85, dtype=np.float64)
    best_score = -np.inf
    best_params = SplitterParams()

    for it in range(n_iters):
        # Uniform exploration on iter 0 covers all 8 octants before Gaussian CEM refinement.
        candidates = (
            rng.uniform(-1.0, 1.0, size=(pop_size, 3))
            if it == 0
            else np.clip(rng.normal(mean, std, size=(pop_size, 3)), -1.0, 1.0)
        )
        scores = np.empty(pop_size, dtype=np.float64)
        for idx, theta in enumerate(candidates):
            score, final_p = _eval_episode(
                env, _decode_target(theta, low, high), seed=seed + it * pop_size + idx
            )
            scores[idx] = score
            if score > best_score:
                best_score, best_params = score, final_p
        elite_idx = np.argsort(scores)[-elite_k:]
        elites = candidates[elite_idx]
        mean = 0.7 * elites.mean(axis=0) + 0.3 * mean
        std = np.maximum(0.6 * elites.std(axis=0) + 0.4 * std, 0.08)
        print(
            f"[CEM iter {it + 1}/{n_iters}] elite_mean={scores[elite_idx].mean():+.3f} "
            f"best={best_score:+.3f}"
        )
    return best_params, best_score


def run_random_wake(env: WakeControlEnv, n_evals: int, seed: int) -> float:
    """Evaluate a uniform random baseline with the same budget as CEM."""
    rng = np.random.default_rng(seed + 10_000)
    low, high = env.observation_space["params"].low, env.observation_space["params"].high
    best_score = -np.inf
    for idx in range(n_evals):
        target = _decode_target(rng.uniform(-1.0, 1.0, size=3), low, high)
        score, _ = _eval_episode(env, target, seed=seed + idx)
        best_score = max(best_score, score)
    print(f"[Random ({n_evals} evals)] best={best_score:+.3f}")
    return best_score


def evaluate_wake_cold_start(
    backend: str,
    params: SplitterParams | None,
    nx: int,
    ny: int,
    diameter: float,
    u_inlet: float,
    reynolds: float,
    warmup_steps: int,
    sample_steps: int,
    stride: int,
) -> tuple[ISolver, NDArray[np.uint8], dict[str, float]]:
    """Run independent cold-start long simulation and return solver ready for GIF rollout."""
    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nu=(u_inlet * diameter) / reynolds,
        u_inlet=u_inlet,
        rho0=1.0,
        collision=CollisionModel.TRT,
        trt_magic=0.25,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    solver = create_solver(backend, cfg)
    cx = 0.20 * nx
    cy = 0.5 * (ny - 1) + 0.5
    mask = (
        cylinder_mask(nx, ny, cx, cy, 0.5 * diameter)
        if params is None
        else cylinder_splitter_mask(nx, ny, cx, cy, diameter, params=params)
    )
    solver.set_obstacle_mask(mask)
    solver.reset()
    solver.step(warmup_steps)

    q_inf = 0.5 * (u_inlet**2) * diameter
    n_samples = max(1, sample_steps // stride)
    cds = np.empty(n_samples, dtype=np.float64)
    cls = np.empty(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        solver.step(stride)
        f = solver.compute_forces()
        cds[idx] = f.fx / q_inf
        cls[idx] = f.fy / q_inf

    cd_mean = float(cds.mean())
    cl_mean = float(cls.mean())
    cl_rms = float(np.sqrt(np.mean((cls - cl_mean) ** 2)))
    return solver, mask, {"cd_mean": cd_mean, "cl_mean": cl_mean, "cl_rms": cl_rms}


def _render_pair_frame(
    s_base: ISolver,
    m_base: NDArray[np.uint8],
    s_ctrl: ISolver,
    m_ctrl: NDArray[np.uint8],
    top_title: str,
    bot_title: str,
    vmax: float,
    dpi: int = 68,
) -> NDArray[np.uint8]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    # Trim 2 columns at the Zou-He outlet edge to hide the 1-pixel one-sided derivative stripe.
    v_base = compute_vorticity(s_base.velocity_x(), s_base.velocity_y(), m_base)[:, :-2]
    v_ctrl = compute_vorticity(s_ctrl.velocity_x(), s_ctrl.velocity_y(), m_ctrl)[:, :-2]

    fig = Figure(figsize=(7.4, 5.0), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.02, hspace=0.20)
    for idx, (vort, mask, title) in enumerate(
        [(v_base, m_base[:, :-2], top_title), (v_ctrl, m_ctrl[:, :-2], bot_title)], start=1
    ):
        ax = fig.add_subplot(2, 1, idx)
        ax.imshow(vort, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[mask != 0] = (0.14, 0.14, 0.18, 1.0)
        ax.imshow(overlay, origin="lower", aspect="auto")
        ax.contour(mask, levels=[0.5], colors="#f2f2f2", linewidths=0.8, origin="lower")
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_axis_off()

    canvas.draw()
    return np.ascontiguousarray(np.asarray(canvas.buffer_rgba())[:, :, :3], dtype=np.uint8)


def _export_comparison_gif(
    s_base: ISolver,
    m_base: NDArray[np.uint8],
    s_ctrl: ISolver,
    m_ctrl: NDArray[np.uint8],
    base_m: dict[str, float],
    ctrl_m: dict[str, float],
    best_p: SplitterParams,
    gif_path: Path,
    n_frames: int,
    steps_per_frame: int,
) -> Path:
    v0 = compute_vorticity(s_base.velocity_x(), s_base.velocity_y(), m_base)
    vmax = max(float(np.percentile(np.abs(v0), 99.2)), 1e-4)
    cd_drop = 100.0 * (base_m["cd_mean"] - ctrl_m["cd_mean"]) / max(base_m["cd_mean"], 1e-6)
    cl_drop = 100.0 * (base_m["cl_rms"] - ctrl_m["cl_rms"]) / max(base_m["cl_rms"], 1e-6)
    top_t = (
        f"Uncontrolled Cylinder (Re=100)  |  "
        f"Cd={base_m['cd_mean']:.3f},  Cl_rms={base_m['cl_rms']:.3f}"
    )
    bot_t = (
        f"Controlled (gap={best_p.gap_ratio:.2f}D, L={best_p.length_ratio:.2f}D, "
        f"α={best_p.angle_deg:+.1f}°)  |  Cd={ctrl_m['cd_mean']:.3f} ({-cd_drop:+.1f}%),  "
        f"Cl_rms={ctrl_m['cl_rms']:.3f} ({-cl_drop:+.1f}%)"
    )

    frames = []
    for _ in range(n_frames):
        frames.append(_render_pair_frame(s_base, m_base, s_ctrl, m_ctrl, top_t, bot_t, vmax))
        s_base.step(steps_per_frame)
        s_ctrl.step(steps_per_frame)
    return save_gif(frames, gif_path, fps=12)


def _print_comparison(
    base_m: dict[str, float], ctrl_m: dict[str, float], best_p: SplitterParams
) -> None:
    cd_red = 100.0 * (base_m["cd_mean"] - ctrl_m["cd_mean"]) / max(base_m["cd_mean"], 1e-6)
    cl_red = 100.0 * (base_m["cl_rms"] - ctrl_m["cl_rms"]) / max(base_m["cl_rms"], 1e-6)
    print(f"Uncontrolled | Cd_mean={base_m['cd_mean']:.4f} | Cl_rms={base_m['cl_rms']:.4f}")
    print(
        f"Controlled   | gap={best_p.gap_ratio:.3f}D, L={best_p.length_ratio:.3f}D, "
        f"alpha={best_p.angle_deg:+.2f} deg | Cd={ctrl_m['cd_mean']:.4f} ({-cd_red:+.1f}%) "
        f"| Cl_rms={ctrl_m['cl_rms']:.4f} ({-cl_red:+.1f}%)"
    )


def run_demo(
    backend: str = "auto",
    seed: int = 42,
    out_dir: str | Path = "docs/assets",
    n_iters: int = 4,
    pop_size: int = 12,
    elite_k: int = 3,
    grid: tuple[int, int, float] = (320, 128, 20.0),
    u_inlet: float = 0.08,
    reynolds: float = 100.0,
    env_steps: tuple[int, int, int] = (2000, 1800, 1000),
    eval_steps: tuple[int, int] = (12000, 3000),
    gif_spec: tuple[int, int] = (32, 85),
) -> tuple[dict[str, float], dict[str, float], SplitterParams, Path]:
    """Run CEM wake suppression optimization, cold-start check, and top-bottom GIF export."""
    t0 = time.perf_counter()
    nx, ny, diameter = grid
    warmup, n_sub, avg_win = env_steps
    eval_warm, eval_samp = eval_steps
    n_frames, spf = gif_spec
    if backend == "auto":
        resolved = "cuda" if "cuda" in available_backends() else "cpu"
    else:
        resolved = backend
    print(f"WakeControlEnv demo on backend={resolved!r} ({nx}x{ny}, D={diameter}, Re={reynolds})")

    env = WakeControlEnv(
        nx=nx,
        ny=ny,
        diameter=diameter,
        u_inlet=u_inlet,
        reynolds=reynolds,
        backend=resolved,
        warmup_steps=warmup,
        n_substeps=n_sub,
        force_avg_window=avg_win,
        force_sample_stride=5,
        max_steps=6,
        randomize_init=False,
    )
    best_params, _ = run_cem_wake(env, n_iters, pop_size, elite_k, seed)
    run_random_wake(env, n_iters * pop_size, seed)
    env.close()

    s_base, m_base, base_m = evaluate_wake_cold_start(
        resolved, None, nx, ny, diameter, u_inlet, reynolds, eval_warm, eval_samp, 5
    )
    s_ctrl, m_ctrl, ctrl_m = evaluate_wake_cold_start(
        resolved, best_params, nx, ny, diameter, u_inlet, reynolds, eval_warm, eval_samp, 5
    )
    _print_comparison(base_m, ctrl_m, best_params)
    gif_path = _export_comparison_gif(
        s_base, m_base, s_ctrl, m_ctrl, base_m, ctrl_m, best_params,
        Path(out_dir) / "wake_control.gif", n_frames, spf,
    )
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {gif_path}")
    return base_m, ctrl_m, best_params, gif_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D cylinder Karman wake suppression CEM demo.")
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--pop-size", type=int, default=12)
    parser.add_argument("--elite-k", type=int, default=3)
    parser.add_argument("--eval-warmup", type=int, default=12000)
    parser.add_argument("--eval-sample", type=int, default=3000)
    parser.add_argument("--gif-frames", type=int, default=32)
    return parser.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_demo(
        backend=a.backend,
        seed=a.seed,
        out_dir=a.out_dir,
        n_iters=a.iters,
        pop_size=a.pop_size,
        elite_k=a.elite_k,
        eval_steps=(a.eval_warmup, a.eval_sample),
        gif_spec=(a.gif_frames, 85),
    )
