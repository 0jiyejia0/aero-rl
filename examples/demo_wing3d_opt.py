"""3D finite-span wing optimization demo (CEM vs. Random + 2x3 tri-view comparison GIF).

Automatically selects the CUDA 3D D3Q19 backend when compiled, falling back cleanly to CPU.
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
    Wing3DOptEnv,
    Wing3DParams,
    available_backends,
    compute_slice_speed_xz,
    compute_slice_vorticity_xy,
    compute_slice_vorticity_yz,
    create_solver,
    render_3d_comparison_frame,
    save_gif,
    wing3d_mask,
)

_STEP_DELTA = np.array([0.02, 4.0, 3.0, 0.15], dtype=np.float32)


def _decode_target(
    theta: NDArray[np.float64], low: NDArray[np.float32], high: NDArray[np.float32]
) -> NDArray[np.float32]:
    return low + 0.5 * (np.clip(theta, -1.0, 1.0).astype(np.float32) + 1.0) * (high - low)


def _tracking_action(
    obs: dict[str, NDArray[np.float32]], target: NDArray[np.float32]
) -> NDArray[np.float32]:
    return np.clip((target - obs["params"]) / _STEP_DELTA, -1.0, 1.0).astype(np.float32)


def _eval_episode(
    env: Wing3DOptEnv, target: NDArray[np.float32], seed: int
) -> tuple[float, Wing3DParams]:
    obs, _ = env.reset(seed=seed)
    rewards: list[float] = []
    info: dict[str, object] = {}
    terminated, truncated = False, False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(_tracking_action(obs, target))
        rewards.append(float(reward))

    score = -20.0 if terminated else float(np.mean(rewards[-2:]))
    p = info["params"]
    assert isinstance(p, dict)
    return score, Wing3DParams(
        m=p["m"], alpha_deg=p["alpha_deg"], twist_deg=p["twist_deg"], taper_ratio=p["taper_ratio"]
    )


def run_cem_wing3d(
    env: Wing3DOptEnv, n_iters: int, pop_size: int, elite_k: int, seed: int
) -> tuple[Wing3DParams, float]:
    """Search optimal 4D 3D finite-span wing geometry via Cross-Entropy Method (CEM)."""
    rng = np.random.default_rng(seed)
    low, high = env.observation_space["params"].low, env.observation_space["params"].high
    mean, std = np.zeros(4, dtype=np.float64), np.full(4, 0.85, dtype=np.float64)
    best_score, best_params = -np.inf, Wing3DParams()

    for it in range(n_iters):
        candidates = (
            rng.uniform(-1.0, 1.0, size=(pop_size, 4))
            if it == 0
            else np.clip(rng.normal(mean, std, size=(pop_size, 4)), -1.0, 1.0)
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


def run_random_wing3d(env: Wing3DOptEnv, n_evals: int, seed: int) -> tuple[Wing3DParams, float]:
    """Evaluate a uniform random 3D wing baseline with the same evaluation budget as CEM."""
    rng = np.random.default_rng(seed + 10_000)
    low, high = env.observation_space["params"].low, env.observation_space["params"].high
    best_score, best_params = -np.inf, Wing3DParams()
    for idx in range(n_evals):
        target = _decode_target(rng.uniform(-1.0, 1.0, size=4), low, high)
        score, final_p = _eval_episode(env, target, seed=seed + idx)
        if score > best_score:
            best_score, best_params = score, final_p
    print(f"[Random ({n_evals} evals)] best={best_score:+.3f}")
    return best_params, best_score


def evaluate_wing3d_cold_start(
    backend: str, params: Wing3DParams,
    grid: tuple[int, int, int, float, float],
    u_inlet: float, reynolds: float,
    warmup_steps: int, sample_steps: int, stride: int = 5,
) -> tuple[ISolver, NDArray[np.uint8], dict[str, float]]:
    """Run independent cold-start 3D simulation and return steady metrics + solver."""
    nx, ny, nz, mean_chord, span = grid
    cfg = SolverConfig(
        nx=nx, ny=ny, nz=nz, nu=(u_inlet * mean_chord) / reynolds, u_inlet=u_inlet, rho0=1.0,
        collision=CollisionModel.TRT, trt_magic=0.25,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    solver = create_solver(backend, cfg)
    mask, area = wing3d_mask(nx, ny, nz, mean_chord, span, 0.28 * nx, 0.5 * (ny - 1), params=params)
    solver.set_obstacle_mask(mask)
    solver.reset()
    solver.step(warmup_steps)

    q_inf = 0.5 * (u_inlet**2) * area
    n_samples = max(1, sample_steps // stride)
    fx_sum, fy_sum, fz_sum = 0.0, 0.0, 0.0
    for _ in range(n_samples):
        solver.step(stride)
        f = solver.compute_forces()
        fx_sum += f.fx
        fy_sum += f.fy
        fz_sum += f.fz
    inv_n = 1.0 / float(n_samples)
    cd = (fx_sum * inv_n) / q_inf
    cl = (fy_sum * inv_n) / q_inf
    cs = (fz_sum * inv_n) / q_inf
    return solver, mask, {
        "cd": cd, "cl": cl, "cs": cs, "lift_to_drag": cl / max(cd, 0.05), "area": area,
    }


def _export_wing3d_gif(
    s_base: ISolver, m_base: NDArray[np.uint8],
    s_opt: ISolver, m_opt: NDArray[np.uint8],
    base_m: dict[str, float], opt_m: dict[str, float],
    best_p: Wing3DParams, x_wake: int,
    gif_path: Path, n_frames: int, steps_per_frame: int,
) -> Path:
    # Anchor shared color scales to steady optimized state so GIF frames do not flicker.
    ux_o, uy_o, uz_o = s_opt.velocity_x(), s_opt.velocity_y(), s_opt.velocity_z()
    nz, ny, _ = ux_o.shape
    zi, yi = nz // 2, ny // 2
    wz = compute_slice_vorticity_xy(ux_o, uy_o, m_opt, zi)
    spd = compute_slice_speed_xz(ux_o, uy_o, uz_o, m_opt, yi)
    wx = compute_slice_vorticity_yz(uy_o, uz_o, m_opt, x_wake)
    cross_spd = np.hypot(uy_o[:, :, x_wake], uz_o[:, :, x_wake], dtype=np.float32)
    scales = (
        max(float(np.percentile(np.abs(wz[:, :-2]), 99.0)), 1e-4),
        max(float(np.percentile(spd[:, :-2], 99.5)), 1e-4),
        max(float(np.percentile(np.abs(wx), 99.2)), 1e-4),
        max(float(np.percentile(cross_spd, 99.0)), 1e-3) * 14.0,
    )

    base_ld = 0.0 if abs(base_m["lift_to_drag"]) < 1e-4 else base_m["lift_to_drag"]
    top_lbl = (
        f"Baseline Straight Wing (NACA 0016, Re=80)  |  "
        f"Cd={base_m['cd']:.3f},  Cl={0.0 if abs(base_m['cl']) < 1e-4 else base_m['cl']:+.3f},  "
        f"Cl/Cd={base_ld:+.2f}"
    )
    bot_lbl = (
        f"CEM 3D Wing (m={best_p.m:.3f}, α={best_p.alpha_deg:+.1f}°, "
        f"tw={best_p.twist_deg:+.1f}°, λ={best_p.taper_ratio:.2f})  |  "
        f"Cd={opt_m['cd']:.3f},  Cl={opt_m['cl']:+.3f},  Cl/Cd={opt_m['lift_to_drag']:+.2f}"
    )

    # Reset both solvers to animate full cold-start wake & wingtip vortex roll-up to steady state.
    s_base.reset()
    s_opt.reset()
    frames = []
    for _ in range(n_frames):
        s_base.step(steps_per_frame)
        s_opt.step(steps_per_frame)
        b_bundle = (s_base.velocity_x(), s_base.velocity_y(), s_base.velocity_z(), m_base)
        o_bundle = (s_opt.velocity_x(), s_opt.velocity_y(), s_opt.velocity_z(), m_opt)
        frames.append(
            render_3d_comparison_frame(
                b_bundle, o_bundle, z_index=zi, y_index=yi, x_wake=x_wake,
                scales=scales, top_label=top_lbl, bottom_label=bot_lbl, dpi=72,
            )
        )
    return save_gif(frames, gif_path, fps=10)


def _print_summary(label: str, p: Wing3DParams, m: dict[str, float]) -> None:
    print(
        f"{label:12s} | m={p.m:.3f}, α={p.alpha_deg:+5.1f}°, tw={p.twist_deg:+5.1f}°, "
        f"λ={p.taper_ratio:.2f} | Cd={m['cd']:.4f}, Cl={m['cl']:+.4f}, "
        f"Cl/Cd={m['lift_to_drag']:+.4f}, Cs={m['cs']:+.2e}"
    )


def _verify_and_export(
    resolved: str, best_cem: Wing3DParams, best_rnd: Wing3DParams,
    grid: tuple[int, int, int, float, float], u_inlet: float, reynolds: float,
    eval_steps: tuple[int, int], gif_spec: tuple[int, int], out_dir: str | Path,
) -> tuple[dict[str, float], dict[str, float], Path]:
    nx, _, _, mean_chord, _ = grid
    eval_warm, eval_samp = eval_steps
    n_frames, spf = gif_spec
    base_p = Wing3DParams()
    s_base, m_base, base_m = evaluate_wing3d_cold_start(
        resolved, base_p, grid, u_inlet, reynolds, eval_warm, eval_samp
    )
    _, _, rnd_m = evaluate_wing3d_cold_start(
        resolved, best_rnd, grid, u_inlet, reynolds, eval_warm, eval_samp
    )
    s_opt, m_opt, opt_m = evaluate_wing3d_cold_start(
        resolved, best_cem, grid, u_inlet, reynolds, eval_warm, eval_samp
    )
    _print_summary("Baseline", base_p, base_m)
    _print_summary("Random best", best_rnd, rnd_m)
    _print_summary("CEM best", best_cem, opt_m)

    x_wake = min(nx - 3, max(2, int(round(0.28 * nx + 1.5 * mean_chord))))
    gif_path = _export_wing3d_gif(
        s_base, m_base, s_opt, m_opt, base_m, opt_m, best_cem, x_wake,
        Path(out_dir) / "wing3d_optimization.gif", n_frames, spf,
    )
    return base_m, opt_m, gif_path


def run_demo(
    backend: str = "auto", seed: int = 42, out_dir: str | Path = "docs/assets",
    n_iters: int = 4, pop_size: int = 12, elite_k: int = 3,
    grid: tuple[int, int, int, float, float] = (96, 48, 48, 18.0, 26.0),
    u_inlet: float = 0.06, reynolds: float = 80.0,
    env_steps: tuple[int, int, int] = (350, 250, 100),
    eval_steps: tuple[int, int] = (1600, 400), gif_spec: tuple[int, int] = (24, 65),
) -> tuple[dict[str, float], dict[str, float], Wing3DParams, Path]:
    """Run CEM vs. Random 3D wing optimization, cold-start verification, and tri-view GIF export."""
    t0 = time.perf_counter()
    nx, ny, nz, mean_chord, span = grid
    warmup, n_sub, avg_win = env_steps
    resolved = (
        ("cuda" if "cuda" in available_backends() else "cpu") if backend == "auto" else backend
    )
    print(
        f"Wing3DOptEnv demo on backend={resolved!r} "
        f"({nx}x{ny}x{nz}, c={mean_chord}, b={span}, Re={reynolds})"
    )

    env = Wing3DOptEnv(
        nx=nx, ny=ny, nz=nz, mean_chord=mean_chord, span=span,
        u_inlet=u_inlet, reynolds=reynolds, backend=resolved,
        warmup_steps=warmup, n_substeps=n_sub, force_avg_window=avg_win,
        force_sample_stride=5, max_steps=6, randomize_init=False,
    )
    best_cem, _ = run_cem_wing3d(env, n_iters, pop_size, elite_k, seed)
    best_rnd, _ = run_random_wing3d(env, n_iters * pop_size, seed)
    env.close()

    base_m, opt_m, gif_path = _verify_and_export(
        resolved, best_cem, best_rnd, grid, u_inlet, reynolds, eval_steps, gif_spec, out_dir
    )
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {gif_path}")
    return base_m, opt_m, best_cem, gif_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3D finite-span wing CEM optimization demo.")
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--pop-size", type=int, default=12)
    parser.add_argument("--elite-k", type=int, default=3)
    parser.add_argument("--eval-warmup", type=int, default=1600)
    parser.add_argument("--eval-sample", type=int, default=400)
    parser.add_argument("--gif-frames", type=int, default=24)
    return parser.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_demo(
        backend=a.backend, seed=a.seed, out_dir=a.out_dir, n_iters=a.iters,
        pop_size=a.pop_size, elite_k=a.elite_k,
        eval_steps=(a.eval_warmup, a.eval_sample), gif_spec=(a.gif_frames, 65),
    )
