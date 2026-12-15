"""Publication-quality benchmark plots and surface-sensor POMDP animation for v0.6b."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import CylinderAFCEnv


def _aggregate_curves(
    runs: list[dict[str, Any]],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    steps = np.array([pt["timesteps"] for pt in runs[0]["curve"]], dtype=np.float64)
    vals = np.array(
        [[pt["episode_return"] for pt in r["curve"]] for r in runs], dtype=np.float64
    )
    return steps, vals.mean(axis=0), vals.std(axis=0)


def _metric_stats(runs: list[dict[str, Any]], key: str) -> tuple[float, float]:
    arr = np.array([r["final_eval"][key] for r in runs], dtype=np.float64)
    return float(arr.mean()), float(arr.std())


def _plot_learning_panel(
    ax: Any,
    groups: dict[str, list[dict[str, Any]]],
    *,
    title: str,
    unc_return: float,
) -> None:
    styles = {
        "surface_mlp": ("Surface Cp (h=1) + MLP-PPO", "#ea580c", "--", "s"),
        "surface_gru": ("Surface Cp (h=1) + GRU-PPO", "#1d4ed8", "-", "o"),
        "wake_oracle": ("Wake Oracle (66p, h=2) + MLP", "#059669", "-.", "^"),
    }
    for key, (label, color, ls, marker) in styles.items():
        if key not in groups or not groups[key]:
            continue
        steps, mean, std = _aggregate_curves(groups[key])
        xk = steps / 1000.0
        ax.plot(
            xk, mean, linestyle=ls, marker=marker, markersize=4.5,
            color=color, lw=2.2, label=label,
        )
        if len(groups[key]) > 1:
            ax.fill_between(xk, mean - std, mean + std, color=color, alpha=0.16)

    ax.axhline(
        unc_return, color="#64748b", linestyle=":", lw=1.4,
        label=f"Uncontrolled ({unc_return:+.1f})",
    )
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("Environment Steps (thousands)", fontsize=9.8)
    ax.set_ylabel("4-Phase Eval Return", fontsize=9.8)
    ax.grid(True, alpha=0.28, linestyle="--")
    ax.legend(loc="lower right", fontsize=8.4, framealpha=0.92)


def _plot_suppression_bars(ax: Any, summary: dict[str, Any]) -> None:
    categories = [
        "Re=100\nDrag Red. (%)",
        "Re=100\nLift RMS (%)",
        "Re=800 LES\nDrag Red. (%)",
        "Re=800 LES\nLift RMS (%)",
    ]
    series = [
        ("Surface MLP (h=1)", "#ea580c", "surface_mlp"),
        ("Surface GRU (h=1)", "#1d4ed8", "surface_gru"),
        ("Wake Oracle (h=2)", "#059669", "wake_oracle"),
    ]
    x = np.arange(len(categories), dtype=np.float64)
    width = 0.27
    re100 = summary["re100_clean"]
    re800 = summary["re800_clean"]

    all_vals: list[float] = []
    for idx, (label, color, key) in enumerate(series):
        m1, s1 = _metric_stats(re100[key], "mean_drag_reduction_pct")
        m2, s2 = _metric_stats(re100[key], "mean_cl_rms_reduction_pct")
        m3, s3 = _metric_stats(re800[key], "mean_drag_reduction_pct")
        m4, s4 = _metric_stats(re800[key], "mean_cl_rms_reduction_pct")
        means = [m1, m2, m3, m4]
        stds = [s1, s2, s3, s4]
        all_vals.extend([m + s for m, s in zip(means, stds, strict=True)])
        all_vals.extend([m - s for m, s in zip(means, stds, strict=True)])
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset, means, width, yerr=stds, capsize=3, color=color, alpha=0.90,
            edgecolor="#0f172a", linewidth=0.6, label=label, error_kw={"elinewidth": 1.0},
        )
        for bar, mv, sv in zip(bars, means, stds, strict=True):
            y_pos = mv + sv + 1.8 if mv >= 0 else mv - sv - 4.8
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, y_pos, f"{mv:+.1f}",
                ha="center", va="bottom" if mv >= 0 else "top", fontsize=7.0, fontweight="bold",
                color="#1e293b",
            )

    lo = min(-8.0, min(all_vals) - 10.0)
    hi = max(65.0, max(all_vals) + 12.0)
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8.8)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("4-Phase Reduction (%)", fontsize=9.8)
    ax.set_title(
        "(c) Clean Surface POMDP vs. Wake Oracle (4-Phase Eval)",
        fontsize=11.5, fontweight="bold", pad=8,
    )
    ax.grid(True, axis="y", alpha=0.28, linestyle="--")
    ax.legend(loc="upper right", fontsize=8.3, framealpha=0.92)


def _plot_noise_panel(ax: Any, summary: dict[str, Any]) -> None:
    re100_n = float(summary["config"]["re100_noise_std"])
    re800_n = float(summary["config"]["re800_noise_std"])
    groups_meta = [
        ("Re=100\nClean\n(σ=0)", summary["re100_clean"]),
        (f"Re=100\nNoisy\n(σ={re100_n:g})", summary["re100_noisy"]),
        ("Re=800 LES\nClean\n(σ=0)", summary["re800_clean"]),
        (f"Re=800 LES\nNoisy\n(σ={re800_n:g})", summary["re800_noisy"]),
    ]
    x = np.arange(len(groups_meta), dtype=np.float64)
    width = 0.34
    all_vals: list[float] = []

    for idx, (label, color, key) in enumerate([
        ("Surface MLP (h=1)", "#ea580c", "surface_mlp"),
        ("Surface GRU (h=1)", "#1d4ed8", "surface_gru"),
    ]):
        means, stds = [], []
        for _, grp in groups_meta:
            m, s = _metric_stats(grp[key], "mean_return")
            means.append(m)
            stds.append(s)
        all_vals.extend([m + s for m, s in zip(means, stds, strict=True)])
        all_vals.extend([m - s for m, s in zip(means, stds, strict=True)])
        offset = (idx - 0.5) * width
        bars = ax.bar(
            x + offset, means, width, yerr=stds, capsize=3.5, color=color, alpha=0.90,
            edgecolor="#0f172a", linewidth=0.6, label=label, error_kw={"elinewidth": 1.1},
        )
        for bar, mv, sv in zip(bars, means, stds, strict=True):
            y_pos = mv + sv + 0.35 if mv >= 0 else mv - sv - 0.55
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, y_pos, f"{mv:+.2f}",
                ha="center", va="bottom" if mv >= 0 else "top", fontsize=8.0, fontweight="bold",
                color="#1e293b",
            )

    lo = min(-2.5, min(all_vals) - 2.0)
    hi = max(9.5, max(all_vals) + 2.2)
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups_meta], fontsize=8.8)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("4-Phase Eval Return", fontsize=9.8)
    ax.set_title(
        "(d) Wall-Sensor Noise Robustness (MLP vs. GRU)",
        fontsize=11.5, fontweight="bold", pad=8,
    )
    ax.grid(True, axis="y", alpha=0.28, linestyle="--")
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)


def export_pomdp_benchmark_figure(summary: dict[str, Any], out_path: Path) -> Path:
    """Export 2x2 publication figure comparing Surface MLP, Surface GRU, and Wake Oracle."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    unc_100 = float(summary["re100_clean"]["surface_gru"][0]["uncontrolled"]["mean_return"])
    unc_800 = float(summary["re800_clean"]["surface_gru"][0]["uncontrolled"]["mean_return"])
    _plot_learning_panel(
        axes[0, 0], summary["re100_clean"],
        title="(a) Re=100 Laminar Surface POMDP (12 Wall Cp Sensors)", unc_return=unc_100,
    )
    _plot_learning_panel(
        axes[0, 1], summary["re800_clean"],
        title="(b) Re=800 Turbulent LES (Cs=0.14) Surface POMDP", unc_return=unc_800,
    )
    _plot_suppression_bars(axes[1, 0], summary)
    _plot_noise_panel(axes[1, 1], summary)

    cfg = summary["config"]
    n_seeds = len(cfg["seeds"])
    fig.suptitle(
        "Wall-Mounted Surface Pressure POMDP: GPU-Native Batched GRU-PPO vs. Memoryless MLP-PPO",
        fontsize=13.8, fontweight="bold", y=0.985, color="#0f172a",
    )
    fig.text(
        0.5, 0.946,
        f"Zero wake probes (12 wall Cp sensors, history=1) | B={cfg['num_envs']} VRAM DLPack "
        f"+ BPTT | {n_seeds} seeds (mean +/- std) | 4-phase deterministic evaluation",
        ha="center", fontsize=9.6, color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.932), h_pad=2.4, w_pad=2.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _vorticity_field(env: CylinderAFCEnv) -> NDArray[np.float32]:
    ux = np.asarray(env._solver.velocity_x(), dtype=np.float32)
    uy = np.asarray(env._solver.velocity_y(), dtype=np.float32)
    dvdx = np.gradient(uy, axis=1)
    dudy = np.gradient(ux, axis=0)
    vort = (dvdx - dudy) * (float(env._diameter) / float(env._u_inlet))
    vort[env.mask > 0] = np.nan
    return vort.astype(np.float32)


def export_surface_pomdp_gif(
    ckpt_path: Path,
    out_path: Path,
    *,
    backend: str = "cuda",
    n_steps: int = 64,
    phase_steps: int = 325,
    fps: int = 8,
    grid: tuple[int, int, float] = (320, 128, 20.0),
    sponge: tuple[int, float] = (32, 0.5),
    warmup_steps: int = 8000,
    n_substeps: int = 100,
    ramp_chunks: int = 5,
) -> Path:
    """Render compact <=2 MB Uncontrolled vs. Surface GRU-PPO (zero wake probes) animation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from matplotlib.gridspec import GridSpec
    from PIL import Image
    from train_afc_recurrent import ActorCriticGRU

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if backend == "cuda" and torch.cuda.is_available() else "cpu")
    agent = ActorCriticGRU(
        obs_dim=int(ckpt["obs_dim"]), hidden_size=int(ckpt["hidden_size"])
    ).to(device)
    agent.load_state_dict(ckpt["state_dict"])
    agent.eval()

    nx, ny, diameter = grid
    sw, ss = sponge
    env_kw: dict[str, Any] = dict(
        nx=nx, ny=ny, diameter=diameter, u_inlet=0.08, reynolds=float(ckpt["reynolds"]),
        smagorinsky_cs=float(ckpt["smagorinsky_cs"]), backend=backend,
        sponge_width=sw, sponge_strength=ss, probe_layout="surface",
        history_len=int(ckpt["history_len"]), include_prev_action=True,
        obs_noise_std=float(ckpt.get("obs_noise_std", 0.0)), warmup_steps=warmup_steps,
        baseline_window=min(2000, warmup_steps), n_substeps=n_substeps,
        ramp_chunks=ramp_chunks, force_sample_stride=5, max_steps=n_steps + 5,
        randomize_phase=False, max_phase_steps=0,
    )
    env_unc = CylinderAFCEnv(**env_kw)
    env_ctl = CylinderAFCEnv(**env_kw)
    env_unc.reset(seed=0, options={"phase_steps": phase_steps})
    obs_ctl, _ = env_ctl.reset(seed=0, options={"phase_steps": phase_steps})

    # Record trajectories first so color/axis limits remain strictly consistent across frames.
    h = agent.initial_hidden(1, device)
    vort_u_list, vort_c_list = [], []
    cd_u, cd_c, cl_u, cl_c, act_c, dcp_list = [], [], [], [], [], []
    for _ in range(n_steps):
        action, h = agent.act_deterministic_step(obs_ctl, h, device)
        _, _, _, _, iu = env_unc.step(np.array([0.0], dtype=np.float32))
        obs_ctl, _, _, _, ic = env_ctl.step(np.array([action], dtype=np.float32))
        vort_u_list.append(_vorticity_field(env_unc))
        vort_c_list.append(_vorticity_field(env_ctl))
        cd_u.append(float(iu["cd_mean"]))
        cd_c.append(float(ic["cd_mean"]))
        cl_u.append(float(iu["cl_mean"]))
        cl_c.append(float(ic["cl_mean"]))
        act_c.append(float(action))
        cp_frame = obs_ctl[: env_ctl.probes.n_probes]
        dcp_list.append((cp_frame[0::2] - cp_frame[1::2]).astype(np.float32))

    probe_ys, probe_xs = env_ctl.probes.ys, env_ctl.probes.xs
    cx, cy = float(env_ctl._cx), float(env_ctl._cy)
    rad = 0.5 * float(env_ctl._diameter)
    x_view = nx - max(sw, 0)  # Crop sponge buffer for crisp physical wake view.
    # Crop outer freestream bands on production grids (ny >= 96) for full-width 1:1 circular view.
    if ny >= 96 and x_view >= 200:
        x0, x1 = 16, x_view
        y0, y1 = max(0, int(round(cy - 1.9 * diameter))), min(ny, int(round(cy + 1.9 * diameter)))
    else:
        x0, x1, y0, y1 = 0, x_view, 0, ny
    env_unc.close()
    env_ctl.close()

    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#1e293b")
    vlim = 4.5 if float(ckpt["reynolds"]) <= 200.0 else 7.5
    steps_x = np.arange(1, n_steps + 1)
    # 5-step trailing moving average smooths jet-ramp reaction spikes to reveal true drag drop.
    win = 5
    cd_u_ma = [float(np.mean(cd_u[max(0, i - win + 1) : i + 1])) for i in range(n_steps)]
    cd_c_ma = [float(np.mean(cd_c[max(0, i - win + 1) : i + 1])) for i in range(n_steps)]
    dcp_arr = np.asarray(dcp_list)
    dcp_lim = max(0.5, float(np.max(np.abs(dcp_arr))) * 1.15)
    cd_lo = min(min(cd_u_ma), min(cd_c_ma)) - 0.08
    cd_hi = max(max(cd_u_ma), max(cd_c_ma)) + 0.08
    cl_lim = max(0.35, max(max(abs(v) for v in cl_u), max(abs(v) for v in cl_c)) * 1.22)

    frames: list[Image.Image] = []
    fig = plt.figure(figsize=(8.4, 6.3), dpi=82)
    fig.patch.set_facecolor("#0f172a")
    gs = GridSpec(
        3, 2, height_ratios=[1.65, 1.65, 1.12], hspace=0.42, wspace=0.44,
        left=0.075, right=0.965, top=0.885, bottom=0.085,
    )

    ax_u = fig.add_subplot(gs[0, :])
    ax_c = fig.add_subplot(gs[1, :])
    ax_f = fig.add_subplot(gs[2, 0])
    ax_s = fig.add_subplot(gs[2, 1])

    im_u = ax_u.imshow(
        vort_u_list[0][y0:y1, x0:x1], origin="lower", cmap=cmap,
        vmin=-vlim, vmax=vlim, aspect="equal",
    )
    im_c = ax_c.imshow(
        vort_c_list[0][y0:y1, x0:x1], origin="lower", cmap=cmap,
        vmin=-vlim, vmax=vlim, aspect="equal",
    )
    ax_c.scatter(
        probe_xs - x0, probe_ys - y0, s=24, c="#facc15", edgecolors="#0f172a",
        linewidths=0.7, zorder=5, label="12 Wall Cp Sensors",
    )

    for ax_flow, lbl in (
        (ax_u, "Uncontrolled Flow  (Open-Loop Karman Vortex Street)"),
        (ax_c, "Surface-Only GRU-PPO  (12 Wall Cp Sensors, Zero Wake Probes)"),
    ):
        ax_flow.set_facecolor("#0f172a")
        ax_flow.set_xticks([])
        ax_flow.set_yticks([])
        ax_flow.set_title(lbl, color="#f8fafc", fontsize=10.0, fontweight="bold", loc="left", pad=4)
        for sp in ax_flow.spines.values():
            sp.set_edgecolor("#334155")

    badge_u = ax_u.text(
        0.99, 0.89, "", transform=ax_u.transAxes, ha="right", va="top", color="#e2e8f0",
        fontsize=8.3, family="monospace",
        bbox={"facecolor": "#0f172a", "alpha": 0.80, "edgecolor": "#475569", "pad": 3},
    )
    badge_c = ax_c.text(
        0.99, 0.89, "", transform=ax_c.transAxes, ha="right", va="top", color="#fde047",
        fontsize=8.3, family="monospace",
        bbox={"facecolor": "#0f172a", "alpha": 0.84, "edgecolor": "#facc15", "pad": 3},
    )
    ax_c.legend(
        loc="lower right", fontsize=7.6, facecolor="#0f172a",
        edgecolor="#475569", labelcolor="#fde047",
    )

    # Jet arrows at top (+90 deg) and bottom (-90 deg) updated each frame.
    cx_v, cy_v = cx - x0, cy - y0
    jet_top = ax_c.annotate("", xy=(cx_v, cy_v + rad + 12), xytext=(cx_v, cy_v + rad + 1),
                            arrowprops={"arrowstyle": "->", "color": "#22d3ee", "lw": 2.0})
    jet_bot = ax_c.annotate("", xy=(cx_v, cy_v - rad - 12), xytext=(cx_v, cy_v - rad - 1),
                            arrowprops={"arrowstyle": "->", "color": "#f472b6", "lw": 2.0})

    # Telemetry axis 1: Rolling-mean Drag Cd and instantaneous Lift Cl (twin axis).
    ax_f.set_facecolor("#1e293b")
    ax_f.tick_params(colors="#cbd5e1", labelsize=7.8)
    ax_f.set_xlim(1, n_steps)
    ax_f.set_ylim(cd_lo, cd_hi)
    ax_f.set_xlabel("Control Step", color="#cbd5e1", fontsize=8.2)
    ax_f.set_ylabel("Drag Cd (5-step avg)", color="#38bdf8", fontsize=8.0)
    ax_f.set_title(
        "Drag Reduction & Lift Suppression", color="#f8fafc", fontsize=9.2, fontweight="bold", pad=4
    )
    ax_f.grid(True, alpha=0.22, color="#94a3b8")
    ax_f2 = ax_f.twinx()
    ax_f2.set_ylim(-cl_lim, cl_lim)
    ax_f2.tick_params(colors="#fda4af", labelsize=7.6)
    ax_f2.set_ylabel("Lift Cl", color="#fda4af", fontsize=8.0, labelpad=3)
    (ln_cdu,) = ax_f.plot([], [], color="#94a3b8", ls="--", lw=1.4, label="Unc Cd")
    (ln_cdc,) = ax_f.plot([], [], color="#38bdf8", lw=2.1, label="GRU Cd")
    (ln_clu,) = ax_f2.plot([], [], color="#94a3b8", ls=":", lw=1.1, alpha=0.75)
    (ln_clc,) = ax_f2.plot([], [], color="#fb7185", lw=1.5, alpha=0.92, label="GRU Cl")
    lines_f = [ln_cdu, ln_cdc, ln_clc]
    ax_f.legend(
        lines_f, [ln.get_label() for ln in lines_f], loc="lower left", ncol=3,
        fontsize=6.8, facecolor="#0f172a", edgecolor="#475569", labelcolor="#e2e8f0",
    )

    # Telemetry axis 2: Live Wall Sensor Differential dCp (6 mirror pairs).
    ax_s.set_facecolor("#1e293b")
    ax_s.tick_params(colors="#cbd5e1", labelsize=7.8)
    pair_labels = ["20°", "45°", "65°", "115°", "135°", "160°"][: dcp_arr.shape[1]]
    bars_dcp = ax_s.bar(
        np.arange(len(pair_labels)), np.zeros(len(pair_labels)), color="#facc15", width=0.58
    )
    ax_s.axhline(0.0, color="#94a3b8", lw=0.8)
    ax_s.set_xticks(np.arange(len(pair_labels)))
    ax_s.set_xticklabels(pair_labels, fontsize=7.6)
    ax_s.set_ylim(-dcp_lim, dcp_lim)
    ax_s.set_xlabel("Wall Sensor Angle (Top - Bottom)", color="#cbd5e1", fontsize=8.2)
    ax_s.set_ylabel("Wall ΔCp", color="#fde047", fontsize=8.0, labelpad=3)
    ax_s.set_title(
        "Live Wall-Sensor ΔCp (Sole GRU Input)",
        color="#f8fafc", fontsize=9.2, fontweight="bold", pad=4,
    )
    ax_s.grid(True, axis="y", alpha=0.22, color="#94a3b8")

    title_txt = fig.suptitle(
        f"Real-World Surface Pressure POMDP (Re={float(ckpt['reynolds']):g}) — GPU-Native GRU-PPO",
        color="#f8fafc", fontsize=11.4, fontweight="bold", y=0.962,
    )
    assert title_txt is not None

    stride = max(1, (n_steps + 33) // 34)
    frame_indices = list(range(0, n_steps, stride))
    if frame_indices[-1] != n_steps - 1:
        frame_indices.append(n_steps - 1)

    for k in frame_indices:
        im_u.set_data(vort_u_list[k][y0:y1, x0:x1])
        im_c.set_data(vort_c_list[k][y0:y1, x0:x1])
        d_pct = 100.0 * (cd_u_ma[k] - cd_c_ma[k]) / max(cd_u_ma[k], 1e-9)
        badge_u.set_text(f"step {k + 1:02d}/{n_steps} | Cd={cd_u_ma[k]:.3f} Cl={cl_u[k]:+.3f}")
        badge_c.set_text(
            f"Cd={cd_c_ma[k]:.3f} ({d_pct:+.1f}%) Cl={cl_c[k]:+.3f} | jet a={act_c[k]:+.2f}"
        )

        mag = 3.0 + 14.0 * abs(act_c[k])
        if act_c[k] >= 0.0:
            jet_top.xy = (cx_v, cy_v + rad + mag)
            jet_top.xyann = (cx_v, cy_v + rad + 1.0)
            jet_bot.xy = (cx_v, cy_v - rad - 1.0)
            jet_bot.xyann = (cx_v, cy_v - rad - mag)
        else:
            jet_top.xy = (cx_v, cy_v + rad + 1.0)
            jet_top.xyann = (cx_v, cy_v + rad + mag)
            jet_bot.xy = (cx_v, cy_v - rad - mag)
            jet_bot.xyann = (cx_v, cy_v - rad - 1.0)

        ln_cdu.set_data(steps_x[: k + 1], cd_u_ma[: k + 1])
        ln_cdc.set_data(steps_x[: k + 1], cd_c_ma[: k + 1])
        ln_clu.set_data(steps_x[: k + 1], cl_u[: k + 1])
        ln_clc.set_data(steps_x[: k + 1], cl_c[: k + 1])

        for bar, val in zip(bars_dcp, dcp_arr[k], strict=True):
            bar.set_height(float(val))
            bar.set_color("#38bdf8" if val >= 0 else "#fb7185")

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        rgb = Image.fromarray(rgba[:, :, :3], mode="RGB")
        frames.append(rgb.quantize(colors=64, method=Image.Quantize.MEDIANCUT))

    plt.close(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:], duration=int(1000 // fps),
        loop=0, optimize=True,
    )
    return out_path
