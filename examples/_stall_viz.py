"""Aerospace visualization helpers for stalled airfoil DSJA active flow control."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl._airfoil_probes import naca4_surface_points_and_normals
from aero_rl.geometry import AirfoilParams
from aero_rl.render import compute_vorticity

_BG = "#0d1117"
_PANEL = "#161b22"
_GRID = "#30363d"
_TEXT = "#e6edf3"
_MUTED = "#8b949e"
_UNC = "#8b949e"
_OL = "#f0883e"
_MLP = "#58a6ff"
_GRU = "#3fb950"
_BLOW = "#ff4d6d"
_SUCK = "#00bbf9"
_GOLD = "#ffd166"


def _dark_vorticity_cmap() -> Any:
    """Dark-centered diverging colormap (cyan -> dark slate -> coral/gold) for dark UIs."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "aero_dark_vort",
        [
            (0.00, "#72efdd"),
            (0.22, "#0096c7"),
            (0.44, "#1b2838"),
            (0.50, "#121721"),
            (0.56, "#2c1d24"),
            (0.78, "#e63946"),
            (1.00, "#ffb703"),
        ],
    )


def _naca4_polygon(
    chord: float, x_pivot: float, y_pivot: float, params: AirfoilParams, n_pts: int = 120
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return closed smooth NACA 4-digit contour (x, y) in lattice coordinates."""
    beta = np.linspace(0.0, np.pi, n_pts)
    xb = 0.5 * (1.0 - np.cos(beta))
    xu, yu, _, _ = naca4_surface_points_and_normals(xb, chord, x_pivot, y_pivot, params, upper=True)
    xl, yl, _, _ = naca4_surface_points_and_normals(
        xb[::-1], chord, x_pivot, y_pivot, params, upper=False
    )
    return np.concatenate([xu, xl, xu[:1]]), np.concatenate([yu, yl, yu[:1]])


def sample_airfoil_surface_cp_profile(
    rho_mean: NDArray[np.floating],
    mask: NDArray[np.uint8],
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams,
    u_inlet: float,
    rho0: float = 1.0,
    n_stations: int = 45,
) -> dict[str, NDArray[np.float64]]:
    """Sample time-averaged Cp along upper and lower NACA surfaces on first fluid layer."""
    ny, nx = mask.shape
    xb = np.linspace(0.015, 0.97, n_stations)
    q_inf = 0.5 * rho0 * (u_inlet**2)
    out: dict[str, NDArray[np.float64]] = {"x_bar": xb}

    for key, is_upper in (("cp_upper", True), ("cp_lower", False)):
        xw, yw, nx_w, ny_w = naca4_surface_points_and_normals(
            xb, chord, x_pivot, y_pivot, params, upper=is_upper
        )
        cp_vals = np.full(n_stations, np.nan, dtype=np.float64)
        for i in range(n_stations):
            for dist in np.arange(0.5, 4.5, 0.25):
                px = int(round(float(xw[i] + dist * nx_w[i])))
                py = int(round(float(yw[i] + dist * ny_w[i])))
                if 1 <= px < nx - 1 and 1 <= py < ny - 1 and mask[py, px] == 0:
                    dp = (float(rho_mean[py, px]) - rho0) / 3.0
                    cp_vals[i] = dp / max(q_inf, 1e-12)
                    break
        out[key] = cp_vals
    return out


def _draw_dsja_arrows(
    ax: Any,
    slot1_coords: NDArray[np.intp],
    slot2_coords: NDArray[np.intp],
    slot1_normal: tuple[float, float],
    slot2_normal: tuple[float, float],
    action: float,
    arrow_len: float,
) -> None:
    mag = min(abs(float(action)), 1.0)
    c1 = _MUTED if mag < 0.03 else (_BLOW if action > 0.0 else _SUCK)
    c2 = _MUTED if mag < 0.03 else (_SUCK if action > 0.0 else _BLOW)
    ax.scatter(slot1_coords[:, 1], slot1_coords[:, 0], s=8, c=c1, zorder=6)
    ax.scatter(slot2_coords[:, 1], slot2_coords[:, 0], s=8, c=c2, zorder=6)
    if mag < 0.03:
        return
    length = arrow_len * (0.35 + 0.65 * mag)
    for coords, normal, blowing, color in (
        (slot1_coords, slot1_normal, action > 0.0, c1),
        (slot2_coords, slot2_normal, action < 0.0, c2),
    ):
        cx = float(np.mean(coords[:, 1])) + 1.4 * normal[0]
        cy = float(np.mean(coords[:, 0])) + 1.4 * normal[1]
        tip = (cx + length * normal[0], cy + length * normal[1])
        start, end = ((cx, cy), tip) if blowing else (tip, (cx, cy))
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.1, "mutation_scale": 11},
            zorder=7,
        )


def _rolling_mean(arr: NDArray[np.float64], win: int = 8) -> NDArray[np.float64]:
    out = np.empty_like(arr)
    for i in range(arr.size):
        out[i] = float(np.mean(arr[max(0, i - win + 1) : i + 1]))
    return out


def export_stall_comparison_gif(
    *,
    unc_frames: list[tuple[NDArray[np.float32], NDArray[np.float32]]],
    ctl_frames: list[tuple[NDArray[np.float32], NDArray[np.float32]]],
    unc_cl: NDArray[np.float64],
    unc_cd: NDArray[np.float64],
    ctl_cl: NDArray[np.float64],
    ctl_cd: NDArray[np.float64],
    ctl_actions: NDArray[np.float64],
    frame_step_indices: list[int],
    mask: NDArray[np.uint8],
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams,
    probe_coords: NDArray[np.intp],
    slot1_coords: NDArray[np.intp],
    slot2_coords: NDArray[np.intp],
    slot1_normal: tuple[float, float],
    slot2_normal: tuple[float, float],
    ctl_title: str,
    gif_path: str | Path,
    fps: int = 10,
    dpi: int = 86,
) -> Path:
    """Render dark-theme aerospace GIF comparing Uncontrolled Stall vs. Closed-Loop DSJA AFC."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    ny, nx = mask.shape
    poly_x, poly_y = _naca4_polygon(chord, x_pivot, y_pivot, params)
    vort_cmap = _dark_vorticity_cmap()
    # Aspect ~3.1:1 (1:1 physical aspect) matches full-width subplot boxes edge-to-edge.
    x_lim = (14, nx - 32)
    y_bot = max(6, int(round(0.22 * ny)))
    y_top = min(ny - 6, int(round(0.80 * ny)))
    y_lim = (y_bot, y_top)
    vort_vmax = 0.042

    steps_axis = np.arange(1, len(unc_cl) + 1)
    unc_cl_sm = _rolling_mean(unc_cl, win=8)
    unc_cd_sm = _rolling_mean(unc_cd, win=8)
    ctl_cl_sm = _rolling_mean(ctl_cl, win=8)
    ctl_cd_sm = _rolling_mean(ctl_cd, win=8)
    unc_ld_sm = unc_cl_sm / np.maximum(unc_cd_sm, 1e-6)
    ctl_ld_sm = ctl_cl_sm / np.maximum(ctl_cd_sm, 1e-6)

    cl_ylim = (
        float(min(np.min(unc_cl_sm), np.min(ctl_cl_sm), 0.2)) - 0.15,
        float(max(np.max(unc_cl_sm), np.max(ctl_cl_sm), 1.6)) + 0.22,
    )

    pil_frames: list[Image.Image] = []
    fig = Figure(figsize=(8.2, 6.2), dpi=dpi, facecolor=_BG)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.32, 1.32, 0.96], hspace=0.30, wspace=0.22)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.935, bottom=0.08)

    ax_top = fig.add_subplot(gs[0, :])
    ax_bot = fig.add_subplot(gs[1, :])
    ax_cl = fig.add_subplot(gs[2, 0])
    ax_act = fig.add_subplot(gs[2, 1])

    short_ctl_title = (
        ctl_title
        if len(ctl_title) <= 68
        else "Closed-Loop Surface Cp GRU-PPO (14 Wall Taps, Zero Wake Probes)"
    )

    for idx, step_i in enumerate(frame_step_indices):
        for ax in (ax_top, ax_bot, ax_cl, ax_act):
            ax.clear()
            ax.set_facecolor(_PANEL)

        # Top: Uncontrolled Deep Stall
        ux_u, uy_u = unc_frames[idx]
        w_u = compute_vorticity(ux_u, uy_u)
        ax_top.imshow(
            w_u, origin="lower", cmap=vort_cmap, vmin=-vort_vmax, vmax=vort_vmax, aspect="equal"
        )
        ax_top.fill(poly_x, poly_y, facecolor="#262c36", edgecolor=_TEXT, linewidth=1.1, zorder=5)
        ax_top.set_xlim(*x_lim)
        ax_top.set_ylim(*y_lim)
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        for sp in ax_top.spines.values():
            sp.set_edgecolor(_GRID)
        ax_top.set_title(
            f"Uncontrolled Deep Stall — NACA 0015 "
            f"(AoA={params.alpha_deg:.0f}°, Re=1500, 2nd-Order Bouzidi)",
            color=_TEXT,
            fontsize=9.4,
            fontweight="bold",
            loc="left",
            pad=4,
        )
        ax_top.text(
            0.985,
            0.91,
            (
                f"Avg Cl = {unc_cl_sm[step_i]:.2f}   Cd = {unc_cd_sm[step_i]:.2f}   "
                f"L/D = {unc_ld_sm[step_i]:.2f}"
            ),
            transform=ax_top.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            color=_TEXT,
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": _BG,
                "edgecolor": _GRID,
                "alpha": 0.88,
            },
            zorder=8,
        )

        # Bottom: Controlled DSJA
        ux_c, uy_c = ctl_frames[idx]
        w_c = compute_vorticity(ux_c, uy_c)
        ax_bot.imshow(
            w_c, origin="lower", cmap=vort_cmap, vmin=-vort_vmax, vmax=vort_vmax, aspect="equal"
        )
        ax_bot.fill(poly_x, poly_y, facecolor="#262c36", edgecolor=_TEXT, linewidth=1.1, zorder=5)
        ax_bot.scatter(
            probe_coords[:, 1],
            probe_coords[:, 0],
            s=13,
            facecolors=_GOLD,
            edgecolors="#0d1117",
            linewidths=0.5,
            zorder=6,
        )
        _draw_dsja_arrows(
            ax_bot,
            slot1_coords,
            slot2_coords,
            slot1_normal,
            slot2_normal,
            float(ctl_actions[step_i]),
            arrow_len=0.38 * chord,
        )
        ax_bot.set_xlim(*x_lim)
        ax_bot.set_ylim(*y_lim)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])
        for sp in ax_bot.spines.values():
            sp.set_edgecolor(_GRID)
        ax_bot.set_title(
            short_ctl_title,
            color=_GRU,
            fontsize=9.4,
            fontweight="bold",
            loc="left",
            pad=4,
        )
        ax_bot.text(
            0.985,
            0.91,
            (
                f"Avg Cl = {ctl_cl_sm[step_i]:.2f}   Cd = {ctl_cd_sm[step_i]:.2f}   "
                f"L/D = {ctl_ld_sm[step_i]:.2f}   a = {ctl_actions[step_i]:+.2f}"
            ),
            transform=ax_bot.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            color=_TEXT,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": _BG, "edgecolor": _GRU, "alpha": 0.90},
            zorder=8,
        )

        # Telemetry left: Rolling-mean Cl curves (smooth, legible trend)
        s_now = step_i + 1
        ax_cl.plot(
            steps_axis[:s_now],
            unc_cl_sm[:s_now],
            color=_UNC,
            ls="--",
            lw=1.5,
            label="Uncontrolled Cl",
        )
        ax_cl.plot(
            steps_axis[:s_now],
            ctl_cl_sm[:s_now],
            color=_GRU,
            lw=2.0,
            label="Surface GRU-PPO Cl",
        )
        ax_cl.set_xlim(1, len(unc_cl))
        ax_cl.set_ylim(*cl_ylim)
        ax_cl.set_xlabel("Control Step", color=_MUTED, fontsize=8.2)
        ax_cl.set_ylabel("Rolling-Mean Cl", color=_TEXT, fontsize=8.2)
        ax_cl.tick_params(colors=_MUTED, labelsize=7.5)
        ax_cl.grid(color=_GRID, alpha=0.45, lw=0.6)
        ax_cl.legend(
            loc="lower right",
            frameon=True,
            facecolor=_BG,
            edgecolor=_GRID,
            labelcolor=_TEXT,
            fontsize=7.3,
        )
        for sp in ax_cl.spines.values():
            sp.set_edgecolor(_GRID)

        # Telemetry right: Action waveform
        a_slice = ctl_actions[:s_now]
        ax_act.axhline(0.0, color=_GRID, lw=0.8)
        ax_act.plot(steps_axis[:s_now], a_slice, color=_GOLD, lw=1.5)
        ax_act.fill_between(
            steps_axis[:s_now], 0.0, a_slice, where=a_slice >= 0.0, color=_BLOW, alpha=0.35
        )
        ax_act.fill_between(
            steps_axis[:s_now], 0.0, a_slice, where=a_slice < 0.0, color=_SUCK, alpha=0.35
        )
        ax_act.set_xlim(1, len(unc_cl))
        ax_act.set_ylim(-1.14, 1.14)
        ax_act.set_xlabel("Control Step", color=_MUTED, fontsize=8.2)
        ax_act.set_ylabel("DSJA Action a(t)", color=_TEXT, fontsize=8.2)
        ax_act.tick_params(colors=_MUTED, labelsize=7.5)
        ax_act.grid(color=_GRID, alpha=0.45, lw=0.6)
        for sp in ax_act.spines.values():
            sp.set_edgecolor(_GRID)

        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba())
        rgb = Image.fromarray(np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8), mode="RGB")
        pil_frames.append(rgb.quantize(colors=96, method=Image.Quantize.MEDIANCUT))

    out = Path(gif_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(20, int(round(1000.0 / fps)))
    pil_frames[0].save(
        out,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out


def export_stall_summary_figure(
    *,
    unc_mean_fields: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    ctl_mean_fields: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    mask: NDArray[np.uint8],
    chord: float,
    x_pivot: float,
    y_pivot: float,
    params: AirfoilParams,
    u_inlet: float,
    slot1_range: tuple[float, float],
    slot2_range: tuple[float, float],
    benchmark_summary: dict[str, Any],
    ctl_label: str,
    png_path: str | Path,
) -> Path:
    """Export 4-panel aerospace scientific summary PNG (streamlines, Cp, learning, bar chart)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ny, nx = mask.shape
    poly_x, poly_y = _naca4_polygon(chord, x_pivot, y_pivot, params)
    ux_u, uy_u, rho_u = unc_mean_fields
    ux_c, uy_c, rho_c = ctl_mean_fields
    spd_u = np.hypot(ux_u, uy_u) / max(u_inlet, 1e-8)
    spd_c = np.hypot(ux_c, uy_c) / max(u_inlet, 1e-8)

    # Wide 1:1 physical zoom around airfoil & wake (~2.6:1 aspect) filling Panel (a) cleanly.
    x0, x1 = max(2, int(x_pivot - 0.85 * chord)), min(nx - 34, int(x_pivot + 3.45 * chord))
    y0, y1 = max(2, int(y_pivot - 0.82 * chord)), min(ny - 2, int(y_pivot + 0.90 * chord))
    rec_u = int(np.sum((ux_u[y0:y1, x0:x1] < 0.0) & (mask[y0:y1, x0:x1] == 0)))
    rec_c = int(np.sum((ux_c[y0:y1, x0:x1] < 0.0) & (mask[y0:y1, x0:x1] == 0)))
    rec_red = 100.0 * (rec_u - rec_c) / max(rec_u, 1)

    fig = Figure(figsize=(14.0, 9.4), dpi=160, facecolor=_BG)
    canvas = FigureCanvasAgg(fig)
    outer = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], wspace=0.22, hspace=0.30)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.915, bottom=0.075)
    fig.suptitle(
        f"High-AoA Stalled Airfoil Active Reattachment Control — NACA 0015 "
        f"(AoA={params.alpha_deg:.0f}°, Re=1500, 2nd-Order Bouzidi)",
        color=_TEXT,
        fontsize=13,
        fontweight="bold",
        y=0.965,
    )

    # Panel (a): Split top/bottom time-averaged velocity + streamlines
    sub_a = outer[0, 0].subgridspec(2, 1, hspace=0.24)
    xs_grid = np.arange(x0, x1, dtype=np.float64)
    ys_grid = np.arange(y0, y1, dtype=np.float64)
    a1_title = f"(a1) Uncontrolled Mean |u|/U∞ — Recirculation: {rec_u} cells"
    a2_title = f"(a2) {ctl_label} — Recirculation: {rec_c} cells ({-rec_red:+.0f}%)"
    for row_i, (spd, ux_m, uy_m, title, tcolor) in enumerate(
        (
            (spd_u, ux_u, uy_u, a1_title, _TEXT),
            (spd_c, ux_c, uy_c, a2_title, _GRU),
        )
    ):
        ax = fig.add_subplot(sub_a[row_i, 0])
        ax.set_facecolor(_PANEL)
        ax.imshow(
            spd[y0:y1, x0:x1],
            extent=(x0, x1, y0, y1),
            origin="lower",
            cmap="inferno",
            vmin=0.0,
            vmax=1.45,
            aspect="equal",
        )
        ax.streamplot(
            xs_grid,
            ys_grid,
            ux_m[y0:y1, x0:x1],
            uy_m[y0:y1, x0:x1],
            color=(1.0, 1.0, 1.0, 0.55),
            density=1.1,
            linewidth=0.75,
            arrowsize=0.65,
        )
        if np.any((ux_m[y0:y1, x0:x1] < 0.0) & (mask[y0:y1, x0:x1] == 0)):
            ax.contour(
                xs_grid,
                ys_grid,
                ux_m[y0:y1, x0:x1],
                levels=[0.0],
                colors=[_SUCK],
                linewidths=1.3,
                linestyles="--",
            )
        ax.fill(poly_x, poly_y, facecolor="#21262d", edgecolor=_TEXT, linewidth=1.0, zorder=6)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, color=tcolor, fontsize=9.4, fontweight="bold", loc="left", pad=4)
        for sp in ax.spines.values():
            sp.set_edgecolor(_GRID)

    # Panel (b): Time-averaged Surface Pressure Distribution -Cp(x/c)
    ax_cp = fig.add_subplot(outer[0, 1])
    ax_cp.set_facecolor(_PANEL)
    cp_u = sample_airfoil_surface_cp_profile(rho_u, mask, chord, x_pivot, y_pivot, params, u_inlet)
    cp_c = sample_airfoil_surface_cp_profile(rho_c, mask, chord, x_pivot, y_pivot, params, u_inlet)
    xb = cp_u["x_bar"]
    ax_cp.axvspan(*slot1_range, color=_BLOW, alpha=0.16, label="DSJA Slot 1")
    ax_cp.axvspan(*slot2_range, color=_SUCK, alpha=0.16, label="DSJA Slot 2")
    ax_cp.plot(xb, -cp_u["cp_upper"], color=_UNC, ls="--", lw=1.8, label="Uncontrolled (Suction)")
    ax_cp.plot(xb, -cp_u["cp_lower"], color=_UNC, ls=":", lw=1.4, label="Uncontrolled (Pressure)")
    ax_cp.plot(xb, -cp_c["cp_upper"], color=_GRU, lw=2.2, label=f"{ctl_label} (Suction)")
    ax_cp.plot(xb, -cp_c["cp_lower"], color=_MLP, lw=1.6, ls="-.", label=f"{ctl_label} (Pressure)")
    ax_cp.axhline(0.0, color=_GRID, lw=0.8)
    ax_cp.set_xlim(0.0, 1.0)
    ax_cp.set_xlabel("Normalized Chord  x / c", color=_TEXT, fontsize=9.5)
    ax_cp.set_ylabel(
        "Suction Pressure  -Cp  (higher = stronger suction)", color=_TEXT, fontsize=9.5
    )
    ax_cp.set_title(
        "(b) Time-Averaged Surface Pressure -Cp(x/c)",
        color=_TEXT,
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=6,
    )
    ax_cp.tick_params(colors=_MUTED, labelsize=8.5)
    ax_cp.grid(color=_GRID, alpha=0.45, lw=0.6)
    ax_cp.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor=_BG,
        edgecolor=_GRID,
        labelcolor=_TEXT,
        fontsize=7.6,
    )
    for sp in ax_cp.spines.values():
        sp.set_edgecolor(_GRID)

    # Panel (c): Multi-Seed Learning Curves
    ax_lc = fig.add_subplot(outer[1, 0])
    ax_lc.set_facecolor(_PANEL)
    for key, label, color in (
        ("wake_mlp", "Wake MLP-PPO (B=16, 3 seeds)", _MLP),
        ("surface_gru", "Surface Cp GRU-PPO (h=1, B=16, 3 seeds)", _GRU),
    ):
        runs = benchmark_summary.get(key, [])
        if not runs:
            continue
        ts = np.asarray(runs[0]["eval_timesteps"], dtype=np.float64) / 1000.0
        rets = np.asarray([r["eval_returns"] for r in runs], dtype=np.float64)
        mean_r = rets.mean(axis=0)
        std_r = rets.std(axis=0)
        ax_lc.plot(ts, mean_r, color=color, lw=2.2, label=label)
        if rets.shape[0] > 1:
            ax_lc.fill_between(ts, mean_r - std_r, mean_r + std_r, color=color, alpha=0.20)

    unc_ret = float(benchmark_summary["uncontrolled"]["mean_return"])
    ol_ret = float(benchmark_summary["open_loop_best"]["mean_return"])
    ol_fp = float(benchmark_summary["open_loop_best"]["f_plus"])
    st_ret = max(
        float(benchmark_summary["static_pos"]["mean_return"]),
        float(benchmark_summary["static_neg"]["mean_return"]),
    )
    ax_lc.axhline(ol_ret, color=_OL, ls="--", lw=1.5, label=f"Open-Loop Opt (F+={ol_fp:.2f})")
    ax_lc.axhline(st_ret, color=_BLOW, ls=":", lw=1.4, label="Static Anti-Cheat (best a=±1)")
    ax_lc.axhline(unc_ret, color=_UNC, ls="-.", lw=1.2, label="Uncontrolled Stall")
    ax_lc.set_xlabel("Environment Steps (×1,000)", color=_TEXT, fontsize=9.5)
    ax_lc.set_ylabel("4-Phase Eval Return", color=_TEXT, fontsize=9.5)
    ax_lc.set_title(
        "(c) GPU-Native Batched PPO Training Curves",
        color=_TEXT,
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=6,
    )
    ax_lc.tick_params(colors=_MUTED, labelsize=8.5)
    ax_lc.grid(color=_GRID, alpha=0.45, lw=0.6)
    ax_lc.legend(
        loc="lower right",
        frameon=True,
        facecolor=_BG,
        edgecolor=_GRID,
        labelcolor=_TEXT,
        fontsize=7.8,
    )
    for sp in ax_lc.spines.values():
        sp.set_edgecolor(_GRID)

    # Panel (d): 4-Phase Deterministic Comparison Bar Chart (Cl, Cd, L/D)
    ax_bar = fig.add_subplot(outer[1, 1])
    ax_bar.set_facecolor(_PANEL)

    def _agg_metric(entry: Any, field: str) -> tuple[float, float]:
        if isinstance(entry, list):
            vals = [float(r["best_eval"][field]) for r in entry]
            return float(np.mean(vals)), float(np.std(vals))
        return float(entry[field]), 0.0

    methods = [
        ("Unctrl", benchmark_summary["uncontrolled"], _UNC),
        ("Static\n+1", benchmark_summary["static_pos"], "#bc4749"),
        ("Static\n-1", benchmark_summary["static_neg"], "#9d4edd"),
        (f"Open-Loop\nF+={ol_fp:.2f}", benchmark_summary["open_loop_best"], _OL),
    ]
    if benchmark_summary.get("wake_mlp"):
        methods.append(("Wake\nMLP-PPO", benchmark_summary["wake_mlp"], _MLP))
    if benchmark_summary.get("surface_gru"):
        methods.append(("Surface Cp\nGRU-PPO", benchmark_summary["surface_gru"], _GRU))

    x_pos = np.arange(len(methods), dtype=np.float64)
    w = 0.26
    cl_m, cl_s = zip(*[_agg_metric(m[1], "mean_cl") for m in methods], strict=True)
    cd_m, cd_s = zip(*[_agg_metric(m[1], "mean_cd") for m in methods], strict=True)
    ld_m, ld_s = zip(*[_agg_metric(m[1], "mean_ld") for m in methods], strict=True)

    b1 = ax_bar.bar(
        x_pos - w,
        cl_m,
        width=w,
        yerr=cl_s,
        capsize=2.5,
        color=_MLP,
        label="Cl (Lift)",
        ecolor=_TEXT,
    )
    b2 = ax_bar.bar(
        x_pos, cd_m, width=w, yerr=cd_s, capsize=2.5, color=_BLOW, label="Cd (Drag)", ecolor=_TEXT
    )
    b3 = ax_bar.bar(
        x_pos + w,
        ld_m,
        width=w,
        yerr=ld_s,
        capsize=2.5,
        color=_GRU,
        label="L/D (Efficiency)",
        ecolor=_TEXT,
    )
    for bars, vals, errs in ((b1, cl_m, cl_s), (b2, cd_m, cd_s), (b3, ld_m, ld_s)):
        for rect, v, e in zip(bars, vals, errs, strict=True):
            ax_bar.text(
                rect.get_x() + rect.get_width() * 0.5,
                rect.get_height() + float(e) + 0.06,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                color=_TEXT,
                fontsize=7.3,
                fontweight="bold",
            )
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels([m[0] for m in methods], color=_TEXT, fontsize=8.2)
    top_y = max(v + e for v, e in zip(ld_m, ld_s, strict=True))
    ax_bar.set_ylim(0.0, top_y * 1.24)
    ax_bar.set_ylabel("4-Phase Steady-Window Value", color=_TEXT, fontsize=9.5)
    ax_bar.set_title(
        "(d) 4-Phase Deterministic Aerodynamic Benchmark",
        color=_TEXT,
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=6,
    )
    ax_bar.tick_params(colors=_MUTED, labelsize=8.5)
    ax_bar.grid(axis="y", color=_GRID, alpha=0.45, lw=0.6)
    ax_bar.legend(
        loc="upper left",
        frameon=True,
        facecolor=_BG,
        edgecolor=_GRID,
        labelcolor=_TEXT,
        fontsize=8.0,
    )
    for sp in ax_bar.spines.values():
        sp.set_edgecolor(_GRID)

    out = Path(png_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(str(out))
    return out
