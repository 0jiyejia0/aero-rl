"""Zero-PyTorch Re=100 cylinder AFC benchmark, CEM feedback control, and comparison GIF.

Demonstrates:
1. Uncontrolled Re=100 Karman vortex shedding verification (zero-padded FFT Strouhal number,
   mean drag Cd, and lift fluctuation Cl_rms) with east sponge outlet.
2. Closed-loop zero-bias antisymmetric probe-feedback policy a_t = tanh(w^T phi(o_t))
   optimized via Cross-Entropy Method (CEM) using sub-millisecond VRAM snapshot resets.
3. Multi-phase generalization check across 4 shedding phases and comparison GIF export.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import CylinderAFCEnv, available_backends, compute_vorticity


def _resolve_backend(requested: str) -> str:
    avail = available_backends()
    if requested == "auto":
        return "cuda" if "cuda" in avail else "cpu"
    if requested not in avail:
        raise ValueError(f"Requested backend {requested!r} not in available {avail}.")
    return requested


class AntisymmetricProbePolicy:
    """Zero-bias odd-symmetry feedback map a_t = tanh(w^T phi(o_t)) over mirror probe pairs."""

    def __init__(self, env: CylinderAFCEnv) -> None:
        coords = env.probes.coords
        if coords.shape[0] < 2 or coords.shape[0] % 2 != 0:
            raise ValueError("AntisymmetricProbePolicy requires mirror-paired cylinder probes.")
        self._n_probes = env.probes.n_probes
        self._n_feat = env.probes.n_features
        xs_rel = (coords[0::2, 1].astype(np.float64) - env._cx) / env._diameter

        # Partition downstream probes into up to 5 streamwise zones spanning > 1 vortex wavelength.
        edges = (-1e6, 0.0, 1.0, 2.0, 3.8, 1e6)
        self._zones = [
            idx for lo, hi in zip(edges[:-1], edges[1:], strict=True)
            if (idx := np.where((xs_rel > lo) & (xs_rel <= hi))[0]).size > 0
        ]
        near_parts = [
            idx for lo, hi in ((0.0, 1.0), (1.0, 2.0))
            if (idx := np.where((xs_rel > lo) & (xs_rel <= hi))[0]).size > 0
        ]
        self._near_idx = (
            np.concatenate(near_parts) if near_parts else np.arange(coords.shape[0] // 2)
        )
        self.dim = 2 * len(self._zones) + 3

    def extract_features(self, obs: NDArray[np.float32]) -> NDArray[np.float64]:
        """Extract odd (antisymmetric) pressure/uy features, near-wake delta, and prev_action."""
        n_f, m = self._n_feat, self._n_probes
        prev_f = obs[:n_f]
        curr_f = obs[n_f : 2 * n_f]
        prev_a = float(obs[-1])

        dp_cur = curr_f[:m][0::2] - curr_f[:m][1::2]
        suy_cur = curr_f[2 * m : 3 * m][0::2] + curr_f[2 * m : 3 * m][1::2]
        dp_prv = prev_f[:m][0::2] - prev_f[:m][1::2]
        suy_prv = prev_f[2 * m : 3 * m][0::2] + prev_f[2 * m : 3 * m][1::2]

        feats = np.empty(self.dim, dtype=np.float64)
        for idx, z in enumerate(self._zones):
            feats[2 * idx] = float(np.mean(dp_cur[z]))
            feats[2 * idx + 1] = float(np.mean(suy_cur[z]))
        base = 2 * len(self._zones)
        feats[base] = float(np.mean(dp_cur[self._near_idx] - dp_prv[self._near_idx]))
        feats[base + 1] = float(np.mean(suy_cur[self._near_idx] - suy_prv[self._near_idx]))
        feats[base + 2] = prev_a
        return feats

    def act(self, weights: NDArray[np.float64], obs: NDArray[np.float32]) -> float:
        return float(np.tanh(np.dot(weights, self.extract_features(obs))))


def measure_uncontrolled_benchmark(
    env: CylinderAFCEnv, total_steps: int, sample_stride: int = 5
) -> dict[str, float]:
    """Measure uncontrolled Strouhal number (zero-padded FFT), Cd_mean, and Cl_rms."""
    env.reset(seed=0, options={"phase_steps": 0})
    n_samples = max(4, total_steps // sample_stride)
    q_inf = 0.5 * env._rho0 * (env._u_inlet**2) * env._diameter
    cds = np.empty(n_samples, dtype=np.float64)
    cls = np.empty(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        env._solver.step(sample_stride)
        force = env._solver.compute_forces()
        cds[idx] = force.fx / q_inf
        cls[idx] = force.fy / q_inf

    cl_zero = cls - np.mean(cls)
    n_pad = 16 * n_samples
    spec = np.abs(np.fft.rfft(cl_zero * np.hanning(n_samples), n=n_pad))
    freqs = np.fft.rfftfreq(n_pad, d=float(sample_stride))
    f_peak = float(freqs[int(np.argmax(spec[1:])) + 1])
    strouhal = f_peak * env._diameter / env._u_inlet
    return {
        "cd_mean": float(np.mean(cds)),
        "cl_mean": float(np.mean(cls)),
        "cl_rms": float(np.std(cl_zero)),
        "strouhal": float(strouhal),
        "period_steps": float(1.0 / f_peak) if f_peak > 0.0 else 0.0,
    }


def rollout_policy(
    env: CylinderAFCEnv,
    policy: AntisymmetricProbePolicy,
    weights: NDArray[np.float64] | None,
    n_steps: int,
    phase_steps: int = 0,
    capture_every: int = 0,
) -> dict[str, Any]:
    """Run one deterministic episode from the cached snapshot with optional field snapshots."""
    obs, _ = env.reset(seed=0, options={"phase_steps": phase_steps})
    total_r = 0.0
    cds: list[float] = []
    cls: list[float] = []
    acts: list[float] = []
    snaps: list[tuple[int, NDArray[np.float32], float, float, float]] = []

    def _grab(step_idx: int, cd_v: float, cl_v: float, act_v: float) -> None:
        vort = compute_vorticity(env._solver.velocity_x(), env._solver.velocity_y(), env.mask)
        snaps.append((step_idx, vort[:, 4:-2].copy(), cd_v, cl_v, act_v))

    for step_idx in range(n_steps):
        action = 0.0 if weights is None else policy.act(weights, obs)
        obs, reward, terminated, truncated, info = env.step(np.array([action], dtype=np.float32))
        total_r += reward
        cd_v = float(info["cd_mean"])
        cl_v = float(info["cl_mean"])
        cds.append(cd_v)
        cls.append(cl_v)
        acts.append(action)
        if capture_every > 0 and (step_idx == 0 or (step_idx + 1) % capture_every == 0):
            _grab(step_idx + 1, cd_v, cl_v, action)
        if terminated or truncated:
            break

    half = max(1, len(cds) // 2)
    return {
        "total_reward": float(total_r),
        "cd_late": float(np.mean(cds[half:])),
        "cl_rms_late": float(np.std(cls[half:])),
        "act_rms_late": float(np.sqrt(np.mean(np.square(acts[half:])))),
        "cds": np.array(cds, dtype=np.float64),
        "cls": np.array(cls, dtype=np.float64),
        "acts": np.array(acts, dtype=np.float64),
        "snaps": snaps,
    }


def optimize_cem(
    env: CylinderAFCEnv,
    policy: AntisymmetricProbePolicy,
    *,
    seed: int,
    n_iters: int,
    pop_size: int,
    elite_k: int,
    train_steps: int,
) -> NDArray[np.float64]:
    """Optimize closed-loop feedback weights using Cross-Entropy Method on VRAM snapshots."""
    rng = np.random.default_rng(seed)
    mean = np.zeros(policy.dim, dtype=np.float64)
    std = np.full(policy.dim, 1.5, dtype=np.float64)
    best_score = -np.inf
    best_w = np.zeros(policy.dim, dtype=np.float64)

    for it in range(n_iters):
        pop = rng.normal(mean, std, size=(pop_size, policy.dim))
        scores = np.empty(pop_size, dtype=np.float64)
        for k in range(pop_size):
            res = rollout_policy(env, policy, pop[k], n_steps=train_steps, phase_steps=0)
            scores[k] = res["total_reward"]
            if scores[k] > best_score:
                best_score = float(scores[k])
                best_w = pop[k].copy()
        elite_idx = np.argsort(scores)[-elite_k:]
        elites = pop[elite_idx]
        mean = 0.6 * np.mean(elites, axis=0) + 0.4 * mean
        std = np.maximum(0.6 * np.std(elites, axis=0) + 0.4 * std, 0.12)
        print(
            f"  [CEM {it + 1:02d}/{n_iters:02d}] pop_best={scores.max():+.2f} "
            f"elite_mean={scores[elite_idx].mean():+.2f} global_best={best_score:+.2f}"
        )
    return best_w


def _draw_jet_indicator(
    ax: Any,
    top_coords: NDArray[np.intp],
    bot_coords: NDArray[np.intp],
    jet_action: float,
    diameter: float,
    x_offset: int = 0,
) -> None:
    mag = min(abs(jet_action), 1.0)
    blow, suck, idle = "#ff4d6d", "#00bbf9", "#cfd8dc"
    tc = idle if mag < 0.02 else (blow if jet_action > 0.0 else suck)
    bc = idle if mag < 0.02 else (suck if jet_action > 0.0 else blow)
    ax.scatter(top_coords[:, 1] - x_offset, top_coords[:, 0], s=8, c=tc, zorder=5)
    ax.scatter(bot_coords[:, 1] - x_offset, bot_coords[:, 0], s=8, c=bc, zorder=5)
    if mag < 0.02:
        return
    length = 0.65 * diameter * (0.35 + 0.65 * mag)
    tx = float(np.mean(top_coords[:, 1])) - x_offset
    ty = float(np.max(top_coords[:, 0])) + 1.0
    bx = float(np.mean(bot_coords[:, 1])) - x_offset
    by = float(np.min(bot_coords[:, 0])) - 1.0
    t0, t1 = (ty, ty + length) if jet_action > 0.0 else (ty + length, ty)
    b0, b1 = (by - length, by) if jet_action > 0.0 else (by, by - length)
    for xp, y0, y1, col in ((tx, t0, t1, tc), (bx, b0, b1, bc)):
        ax.annotate(
            "", xy=(xp, y1), xytext=(xp, y0),
            arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.8, "mutation_scale": 9},
            zorder=6,
        )


def _moving_average(values: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    out = np.empty_like(values)
    for i in range(values.size):
        lo = max(0, i - window + 1)
        out[i] = float(np.mean(values[lo : i + 1]))
    return out


def export_comparison_gif(
    env: CylinderAFCEnv,
    unc_roll: dict[str, Any],
    ctl_roll: dict[str, Any],
    gif_path: Path,
    fps: int = 10,
    unc_label: str = "Uncontrolled Re=100",
    ctl_label: str = "Closed-Loop ZNMF Jets",
    colors: int = 96,
) -> Path:
    """Export stacked uncontrolled vs closed-loop controlled vorticity + Cd/Cl comparison GIF."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    x_off = 4
    mask_trim = env.mask[:, x_off:-2]
    solid = mask_trim != 0
    overlay = np.zeros((*mask_trim.shape, 4), dtype=np.float32)
    overlay[solid] = (0.14, 0.14, 0.18, 1.0)
    probes = env.probes.coords
    unc_snaps, ctl_snaps = unc_roll["snaps"], ctl_roll["snaps"]
    n_frames = min(len(unc_snaps), len(ctl_snaps))

    vort_ref = np.concatenate([np.abs(s[1]).ravel() for s in unc_snaps[: min(6, n_frames)]])
    vmax = max(float(np.percentile(vort_ref, 99.0)), 1e-4)

    cds_u, cls_u = unc_roll["cds"], unc_roll["cls"]
    cds_c, cls_c, acts_c = ctl_roll["cds"], ctl_roll["cls"], ctl_roll["acts"]
    smooth_win = min(13, max(1, len(cds_u) // 3))
    cds_u_sm = _moving_average(cds_u, smooth_win)
    cds_c_sm = _moving_average(cds_c, smooth_win)
    steps_x = np.arange(1, len(cds_u) + 1)
    cd_min = min(float(cds_u_sm.min()), float(cds_c_sm.min()))
    cd_max = max(float(cds_u_sm.max()), float(cds_c_sm.max()))
    cd_span = max(cd_max - cd_min, 0.25)
    cd_lo = cd_min - 0.28 * cd_span
    cd_hi = cd_max + 0.14 * cd_span
    cl_amp = max(float(np.max(np.abs(cls_u))), float(np.max(np.abs(cls_c))), 0.25)

    pil_frames: list[Image.Image] = []
    for f_idx in range(n_frames):
        step_i, vort_u, _, cl_u, _ = unc_snaps[f_idx]
        _, vort_c, _, cl_c, act_c = ctl_snaps[f_idx]
        cd_u_bar = float(cds_u_sm[step_i - 1])
        cd_c_bar = float(cds_c_sm[step_i - 1])

        fig = Figure(figsize=(6.8, 5.5), dpi=84, facecolor="#ffffff")
        canvas = FigureCanvasAgg(fig)
        gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1.25, 0.92], hspace=0.34, wspace=0.26)
        ax_u = fig.add_subplot(gs[0, :])
        ax_c = fig.add_subplot(gs[1, :])
        ax_cd = fig.add_subplot(gs[2, 0])
        ax_cl = fig.add_subplot(gs[2, 1])

        for ax, vort, title in (
            (ax_u, vort_u, f"{unc_label}  |  Cd(avg)={cd_u_bar:.3f}, Cl={cl_u:+.3f}"),
            (
                ax_c,
                vort_c,
                f"{ctl_label}  |  Cd(avg)={cd_c_bar:.3f}, Cl={cl_c:+.3f}, a={act_c:+.2f}",
            ),
        ):
            ax.imshow(vort, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
            ax.imshow(overlay, origin="lower", aspect="equal")
            ax.contour(mask_trim, levels=[0.5], colors="#f2f2f2", linewidths=0.7, origin="lower")
            ax.scatter(
                probes[:, 1] - x_off, probes[:, 0], s=5, facecolors="#ffd166",
                edgecolors="#222222", linewidths=0.35, alpha=0.82, zorder=4,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=9.0, fontweight="bold", pad=3)

        _draw_jet_indicator(
            ax_c, env.top_jet_coords, env.bot_jet_coords, act_c, env._diameter, x_offset=x_off
        )

        # Synchronized 1-cycle moving-average Cd(t) and instantaneous Cl(t) + jet action traces.
        ax_cd.plot(steps_x, cds_u_sm, "--", color="#6c757d", lw=1.3, label="Uncontrolled")
        ax_cd.plot(steps_x[:step_i], cds_c_sm[:step_i], "-", color="#0077b6", lw=1.8, label="AFC")
        ax_cd.fill_between(
            steps_x[:step_i], cds_c_sm[:step_i], cds_u_sm[:step_i],
            where=cds_c_sm[:step_i] < cds_u_sm[:step_i],
            color="#0077b6", alpha=0.14,
        )
        ax_cd.scatter([step_i], [cd_c_bar], color="#0077b6", s=22, zorder=5)
        ax_cd.set_xlim(1, len(cds_u))
        ax_cd.set_ylim(cd_lo, cd_hi)
        ax_cd.set_xlabel("Control step", fontsize=8.0)
        ax_cd.set_ylabel("Cd (1-cycle avg)", fontsize=8.0)
        ax_cd.grid(alpha=0.25, linewidth=0.6)
        ax_cd.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.9)
        ax_cd.tick_params(labelsize=7.2)

        ax_cl.plot(steps_x, cls_u, "--", color="#6c757d", lw=1.1, label="Cl unctrl")
        ax_cl.plot(steps_x[:step_i], cls_c[:step_i], "-", color="#d62828", lw=1.5, label="Cl AFC")
        ax_cl.plot(
            steps_x[:step_i], 0.45 * cl_amp * acts_c[:step_i], ":", color="#2a9d8f",
            lw=1.1, label="Jet a",
        )
        ax_cl.scatter([step_i], [cl_c], color="#d62828", s=22, zorder=5)
        ax_cl.set_xlim(1, len(cls_u))
        ax_cl.set_ylim(-1.12 * cl_amp, 1.38 * cl_amp)
        ax_cl.set_xlabel("Control step", fontsize=8.0)
        ax_cl.set_ylabel("Cl", fontsize=8.0)
        ax_cl.grid(alpha=0.25, linewidth=0.6)
        ax_cl.legend(loc="upper right", fontsize=6.8, ncol=3, frameon=True, framealpha=0.9)
        ax_cl.tick_params(labelsize=7.2)

        fig.subplots_adjust(left=0.09, right=0.98, top=0.94, bottom=0.09)
        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba())
        rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
        pil_frames.append(Image.fromarray(rgb, mode="RGB").quantize(colors=colors))

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(round(1000.0 / fps)))
    pil_frames[0].save(
        gif_path, save_all=True, append_images=pil_frames[1:],
        duration=duration_ms, loop=0, optimize=True,
    )
    return gif_path


def run_demo(
    *,
    backend: str = "auto",
    seed: int = 42,
    out_dir: str | Path = "docs/assets",
    n_iters: int = 12,
    pop_size: int = 18,
    elite_k: int = 5,
    grid: tuple[int, int, float] = (320, 128, 20.0),
    sponge: tuple[int, float] = (32, 0.5),
    warmup_steps: int = 8000,
    bench_steps: int = 8000,
    train_steps: int = 50,
    eval_steps: int = 80,
    n_substeps: int = 100,
    ramp_chunks: int = 5,
    capture_every: int = 2,
    eval_phases: tuple[int, ...] = (0, 300, 600, 900),
    export_gif: bool = True,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], Path | None]:
    """Run Re=100 benchmark, CEM closed-loop AFC optimization, and optional comparison GIF."""
    resolved = _resolve_backend(backend)
    nx, ny, diameter = grid
    sponge_width, sponge_strength = sponge
    t0 = time.perf_counter()

    env = CylinderAFCEnv(
        nx=nx, ny=ny, diameter=diameter, u_inlet=0.08, reynolds=100.0,
        backend=resolved, sponge_width=sponge_width, sponge_strength=sponge_strength,
        obs_mode="probes", history_len=2, include_prev_action=True,
        warmup_steps=warmup_steps, baseline_window=min(2000, warmup_steps),
        n_substeps=n_substeps, ramp_chunks=ramp_chunks, force_sample_stride=5,
        max_steps=max(train_steps, eval_steps), randomize_phase=False,
    )
    policy = AntisymmetricProbePolicy(env)
    print(f"Backend: {resolved} | Grid: {nx}x{ny}, D={diameter:.1f} | Policy dim: {policy.dim}")

    bench = measure_uncontrolled_benchmark(env, total_steps=bench_steps, sample_stride=5)
    print(
        f"Uncontrolled Re=100 benchmark ({bench_steps} steps): "
        f"St={bench['strouhal']:.4f} (T={bench['period_steps']:.1f} steps), "
        f"Cd={bench['cd_mean']:.4f}, Cl_rms={bench['cl_rms']:.4f}"
    )

    best_w = optimize_cem(
        env, policy, seed=seed, n_iters=n_iters, pop_size=pop_size,
        elite_k=elite_k, train_steps=train_steps,
    )

    unc_roll = rollout_policy(
        env, policy, None, n_steps=eval_steps, phase_steps=0,
        capture_every=capture_every if export_gif else 0,
    )
    ctl_roll = rollout_policy(
        env, policy, best_w, n_steps=eval_steps, phase_steps=0,
        capture_every=capture_every if export_gif else 0,
    )
    cd_red = 100.0 * (unc_roll["cd_late"] - ctl_roll["cd_late"]) / max(unc_roll["cd_late"], 1e-12)
    cl_red = (
        100.0 * (unc_roll["cl_rms_late"] - ctl_roll["cl_rms_late"])
        / max(unc_roll["cl_rms_late"], 1e-12)
    )
    print(
        f"Closed-loop evaluation (last {eval_steps // 2} steps): "
        f"Cd {unc_roll['cd_late']:.4f} -> {ctl_roll['cd_late']:.4f} ({cd_red:+.2f}%), "
        f"Cl_rms {unc_roll['cl_rms_late']:.4f} -> {ctl_roll['cl_rms_late']:.4f} ({cl_red:+.2f}%), "
        f"|a|_rms={ctl_roll['act_rms_late']:.3f}"
    )

    for ph in eval_phases:
        if ph == 0:
            continue
        u_ph = rollout_policy(env, policy, None, n_steps=eval_steps, phase_steps=ph)
        c_ph = rollout_policy(env, policy, best_w, n_steps=eval_steps, phase_steps=ph)
        u_cd, c_cd = u_ph["cd_late"], c_ph["cd_late"]
        u_cl, c_cl = u_ph["cl_rms_late"], c_ph["cl_rms_late"]
        d_pct = 100.0 * (u_cd - c_cd) / max(u_cd, 1e-12)
        l_pct = 100.0 * (u_cl - c_cl) / max(u_cl, 1e-12)
        print(
            f"  Phase +{ph:4d} steps: Cd {u_cd:.4f} -> {c_cd:.4f} ({d_pct:+.2f}%), "
            f"Cl_rms {u_cl:.4f} -> {c_cl:.4f} ({l_pct:+.2f}%)"
        )

    gif_path: Path | None = None
    if export_gif:
        gif_path = export_comparison_gif(
            env, unc_roll, ctl_roll, Path(out_dir) / "cylinder_afc.gif", fps=10
        )
        size_kb = gif_path.stat().st_size / 1024.0
        print(f"Saved comparison GIF: {gif_path} ({size_kb:.1f} KB)")

    print(f"Total runtime: {time.perf_counter() - t0:.1f}s")
    unc_summary = {"cd_mean": unc_roll["cd_late"], "cl_rms": unc_roll["cl_rms_late"]}
    ctl_summary = {
        "cd_mean": ctl_roll["cd_late"],
        "cl_rms": ctl_roll["cl_rms_late"],
        "drag_reduction_pct": cd_red,
        "cl_rms_reduction_pct": cl_red,
        "act_rms": ctl_roll["act_rms_late"],
    }
    return bench, unc_summary, ctl_summary, gif_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Re=100 Cylinder AFC Benchmark & CEM Demo")
    parser.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--n-iters", type=int, default=12)
    parser.add_argument("--pop-size", type=int, default=18)
    parser.add_argument("--elite-k", type=int, default=5)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()
    run_demo(
        backend=args.backend, seed=args.seed, out_dir=args.out_dir,
        n_iters=args.n_iters, pop_size=args.pop_size, elite_k=args.elite_k,
        export_gif=not args.no_gif,
    )


if __name__ == "__main__":
    main()
