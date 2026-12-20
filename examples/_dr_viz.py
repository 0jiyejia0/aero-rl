"""Publication-grade 3-panel visualization for the v0.8b DR Generalization & Refill benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def export_dr_v08b_figure(results: dict[str, Any], out_path: Path) -> Path:
    """Render 3-panel summary: (a) cross-Re generalization, (b) +-25% gust, (c) Refill spike."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    palette = {
        "uncontrolled": "#64748b",
        "specialist_re200": "#d97706",
        "dr_gru_ppo": "#2563eb",
        "dr_sac": "#059669",
    }
    labels = {
        "uncontrolled": "Uncontrolled",
        "specialist_re200": "Specialist (Re=200)",
        "dr_gru_ppo": "DR GRU-PPO + Aux",
        "dr_sac": "DR Batched SAC",
    }
    markers = {
        "specialist_re200": "s",
        "dr_gru_ppo": "o",
        "dr_sac": "^",
    }

    fig = plt.figure(figsize=(17.2, 5.4), dpi=220)
    outer = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.15, 1.0], wspace=0.28)

    # --- Panel (a): Cross-Re Generalization (Re in [80, 800], log-x) ---
    ax_a = fig.add_subplot(outer[0, 0])
    re_list = [float(r) for r in results["re_sweep"]["reynolds_list"]]
    re_arr = np.array(re_list, dtype=np.float64)
    re_lo, re_hi = float(results["config"]["reynolds_range"][0]), float(
        results["config"]["reynolds_range"][1]
    )

    ax_a.axvspan(min(re_arr) * 0.88, re_lo, color="#fef3c7", alpha=0.55, zorder=0)
    ax_a.axvspan(re_hi, max(re_arr) * 1.12, color="#fef3c7", alpha=0.55, zorder=0)
    ax_a.axvline(200.0, color="#d97706", ls=":", lw=1.1, alpha=0.85, zorder=1)
    ax_a.axhline(0.0, color="#94a3b8", ls="--", lw=0.9, zorder=1)

    for key in ("specialist_re200", "dr_gru_ppo", "dr_sac"):
        rows = results["re_sweep"]["methods"][key]
        means = np.array([rows[str(int(r))]["mean_drag_reduction_pct_mean"] for r in re_list])
        stds = np.array([rows[str(int(r))]["mean_drag_reduction_pct_std"] for r in re_list])
        ax_a.plot(
            re_arr, means, color=palette[key], marker=markers[key], lw=2.0, ms=5.5,
            label=labels[key], zorder=3,
        )
        ax_a.fill_between(re_arr, means - stds, means + stds, color=palette[key], alpha=0.16)

    ax_a.set_xscale("log")
    ax_a.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_a.set_xticks(re_list)
    ax_a.set_xticklabels([str(int(r)) for r in re_list])
    ax_a.set_xlim(min(re_arr) * 0.90, max(re_arr) * 1.10)
    y_lo, y_hi = ax_a.get_ylim()
    y_span = max(y_hi - y_lo, 5.0)
    ax_a.set_ylim(y_lo - 0.08 * y_span, y_hi + 0.24 * y_span)
    y_top = ax_a.get_ylim()[1]
    ax_a.text(
        np.sqrt(min(re_arr) * re_lo), y_top - 0.04 * (y_top - ax_a.get_ylim()[0]),
        "OOD", ha="center", va="top", fontsize=7.8, color="#92400e", fontweight="bold",
    )
    ax_a.text(
        np.sqrt(re_hi * max(re_arr)), y_top - 0.04 * (y_top - ax_a.get_ylim()[0]),
        "OOD", ha="center", va="top", fontsize=7.8, color="#92400e", fontweight="bold",
    )
    ax_a.text(
        np.sqrt(re_lo * re_hi), y_top - 0.04 * (y_top - ax_a.get_ylim()[0]),
        f"DR Train [{int(re_lo)}, {int(re_hi)}]",
        ha="center", va="top", fontsize=7.8, color="#1e3a8a", fontweight="bold",
    )
    ax_a.set_xlabel("Test Reynolds Number Re (log scale)")
    ax_a.set_ylabel("Held-Out Drag Reduction (%)")
    ax_a.set_title("(a) Cross-Re Generalization (Surface Cp, h=1)")
    ax_a.grid(True, which="major", ls=":", alpha=0.35)
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.92)

    # --- Panel (b): Unseen Bipolar +-25% Step Gust Response ---
    sub_b = GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 1], height_ratios=[0.36, 1.0], hspace=0.14
    )
    ax_bu = fig.add_subplot(sub_b[0, 0])
    ax_bc = fig.add_subplot(sub_b[1, 0], sharex=ax_bu)

    gust_trace = results["gust_eval"]["trace"]
    u_ratio = np.asarray(gust_trace["u_inlet_ratio"], dtype=np.float64)
    steps = np.arange(1, u_ratio.size + 1)

    ax_bu.plot(steps, u_ratio, color="#0f172a", lw=1.9)
    ax_bu.axhline(1.0, color="#94a3b8", ls="--", lw=0.8)
    ax_bu.fill_between(
        steps, 1.0, u_ratio, where=u_ratio > 1.001, color="#fecaca", alpha=0.6
    )
    ax_bu.fill_between(
        steps, 1.0, u_ratio, where=u_ratio < 0.999, color="#bfdbfe", alpha=0.6
    )
    ax_bu.set_ylabel(r"$u_{\mathrm{in}} / u_0$")
    ax_bu.set_ylim(0.65, 1.38)
    ax_bu.set_yticks([0.75, 1.0, 1.25])
    ax_bu.tick_params(labelbottom=False)
    ax_bu.set_title("(b) Unseen ±25% Bipolar Gust Impulse (Re=200)")
    ax_bu.grid(True, ls=":", alpha=0.35)

    for key, ls, lw in (
        ("uncontrolled", "--", 1.5),
        ("specialist_re200", "-.", 1.6),
        ("dr_sac", "-", 1.6),
        ("dr_gru_ppo", "-", 2.1),
    ):
        cd_t = np.asarray(gust_trace["cd"][key], dtype=np.float64)
        ax_bc.plot(steps, cd_t, color=palette[key], ls=ls, lw=lw, label=labels[key])

    # Shade surge/drop intervals consistently across Cd plot.
    surge = u_ratio > 1.05
    drop = u_ratio < 0.95
    if np.any(surge):
        ax_bc.axvspan(steps[surge][0], steps[surge][-1], color="#fecaca", alpha=0.22, zorder=0)
    if np.any(drop):
        ax_bc.axvspan(steps[drop][0], steps[drop][-1], color="#bfdbfe", alpha=0.22, zorder=0)

    # Compact summary annotation of 4-phase Held-Out gust drag reduction.
    g_sum = results["gust_eval"]["methods"]
    dr_g = g_sum["dr_gru_ppo"]["mean_drag_reduction_pct_mean"]
    sp_g = g_sum["specialist_re200"]["mean_drag_reduction_pct_mean"]
    sac_g = g_sum["dr_sac"]["mean_drag_reduction_pct_mean"]
    c_lo, c_hi = ax_bc.get_ylim()
    c_sp = max(c_hi - c_lo, 1.0)
    ax_bc.set_ylim(c_lo - 0.16 * c_sp, c_hi + 0.16 * c_sp)
    ax_bc.text(
        0.98, 0.97,
        f"4-Phase ΔCd:\nDR GRU: {dr_g:+.1f}%\nDR SAC: {sac_g:+.1f}%\nSpec.: {sp_g:+.1f}%",
        transform=ax_bc.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
    )
    ax_bc.set_xlabel("Control Step t")
    ax_bc.set_ylabel(r"Drag Coefficient $C_d(t)$")
    ax_bc.grid(True, ls=":", alpha=0.35)
    ax_bc.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2)

    # --- Panel (c): Hot-Start Neighborhood Refill vs. Legacy Zero-Init ---
    sub_c = GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 2], height_ratios=[1.0, 0.65], hspace=0.42
    )
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[1, 0])

    refill = results["refill_bench"]
    z_tr = np.asarray(refill["airfoil_2d"]["zero_init_drho_trace"], dtype=np.float64) * 1e3
    r_tr = np.asarray(refill["airfoil_2d"]["refill_drho_trace"], dtype=np.float64) * 1e3
    t_ax = np.arange(0, z_tr.size)

    ax_c1.plot(t_ax, z_tr, color="#dc2626", marker="x", lw=1.8, ms=4.5, label="v0.7 Zero-Init")
    ax_c1.plot(
        t_ax, r_tr, color="#2563eb", marker="o", lw=2.0, ms=4.0, label="v0.8b Neighbor Refill"
    )
    ax_c1.fill_between(t_ax, r_tr, z_tr, where=z_tr >= r_tr, color="#fca5a5", alpha=0.25)
    ax_c1.set_xlabel("Post-Morph LBM Steps (t=0 at morph)")
    ax_c1.set_ylabel(r"Max $|\Delta\rho| \times 10^3$")
    ax_c1.set_title("(c) Hot-Start Refill Acoustic Suppression")
    ax_c1.grid(True, ls=":", alpha=0.35)
    ax_c1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Grouped bar comparison for 2D Airfoil Peak & 3D Wing Peak/RMS |drho|.
    cats = ["2D Airfoil\nPeak", "3D Wing\nPeak", "3D Wing\nRMS"]
    z_bars = [
        refill["airfoil_2d"]["peak_zero_init_max_drho"] * 1e3,
        refill["wing_3d"]["peak_zero_init_max_drho"] * 1e3,
        refill["wing_3d"]["rms_zero_init_drho"] * 1e3,
    ]
    r_bars = [
        refill["airfoil_2d"]["peak_refill_max_drho"] * 1e3,
        refill["wing_3d"]["peak_refill_max_drho"] * 1e3,
        refill["wing_3d"]["rms_refill_drho"] * 1e3,
    ]
    drops = [
        refill["airfoil_2d"]["spike_reduction_pct"],
        refill["wing_3d"]["spike_reduction_pct"],
        refill["wing_3d"]["rms_reduction_pct"],
    ]
    x_pos = np.arange(3)
    w = 0.34
    ax_c2.bar(x_pos - w / 2, z_bars, width=w, color="#ef4444", alpha=0.85, label="Zero-Init")
    ax_c2.bar(x_pos + w / 2, r_bars, width=w, color="#2563eb", alpha=0.90, label="Refill")
    bar_max = max(max(z_bars), max(r_bars), 1e-6)
    ax_c2.set_ylim(0.0, bar_max * 1.42)
    for i, drop in enumerate(drops):
        ax_c2.text(
            x_pos[i], max(z_bars[i], r_bars[i]) + 0.06 * bar_max,
            f"-{drop:.0f}%", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color="#1e3a8a",
        )
    ax_c2.set_xticks(x_pos)
    ax_c2.set_xticklabels(cats)
    ax_c2.set_ylabel(r"$|\Delta\rho|\!\times\!10^3$")
    ax_c2.grid(True, axis="y", ls=":", alpha=0.35)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.13)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path
