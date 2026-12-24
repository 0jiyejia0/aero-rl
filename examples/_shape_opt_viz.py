"""4-panel publication visualization for v0.9b 2D CST & 3D Local B-Spline shape optimization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def export_shape_opt_v09b_figure(summary: dict[str, Any], fig_path: Path) -> Path:
    """Render 2x2 publication summary figure (`docs/assets/shape_opt_v09b.png`, <= 500 KB)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.6,
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.7,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
        }
    )

    fig = plt.figure(figsize=(14.4, 9.4), dpi=135)
    fig.patch.set_facecolor("#ffffff")
    outer = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        wspace=0.26,
        hspace=0.34,
        left=0.065,
        right=0.975,
        top=0.905,
        bottom=0.075,
    )

    c_base = "#555555"
    c_naca = "#d95f02"
    c_cem = "#7570b3"
    c_cma = "#1b7837"
    c_bo = "#2166ac"
    c_rnd = "#999999"

    # ---- Panel (a): 2D Airfoil Geometry Overlay + Surface Pressure / Camber ----
    b2 = summary["bench_2d"]
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 0], height_ratios=[1.35, 1.0], hspace=0.36
    )
    ax_geo = fig.add_subplot(gs_a[0])
    ax_thk = fig.add_subplot(gs_a[1])

    prof = b2["profiles"]
    xs = np.asarray(prof["x"], dtype=np.float64)
    best_cst_key = b2["best_cst_method"]
    best_cst_lbl = b2["method_labels"][best_cst_key]

    def _plot_foil(ax, data: dict[str, Any], color: str, ls: str, lw: float, label: str) -> None:
        yu = np.asarray(data["y_upper"], dtype=np.float64)
        yl = np.asarray(data["y_lower"], dtype=np.float64)
        ax.plot(xs, yu, ls, color=color, lw=lw, label=label)
        ax.plot(xs, yl, ls, color=color, lw=lw)
        if ls == "-":
            ax.fill_between(xs, yl, yu, color=color, alpha=0.12)

    _plot_foil(ax_geo, prof["baseline"], c_base, ":", 1.6, "Baseline NACA 0012 (t=12.0%)")
    _plot_foil(
        ax_geo,
        prof["naca_cmaes"],
        c_naca,
        "--",
        1.8,
        f"4D NACA CMA-ES (L/D={b2['cold']['naca_cmaes']['ld']:.2f}, "
        f"t={100*b2['cold']['naca_cmaes']['max_thickness']:.1f}%)",
    )
    _plot_foil(
        ax_geo,
        prof[best_cst_key],
        c_cma,
        "-",
        2.2,
        f"{best_cst_lbl} (L/D={b2['cold'][best_cst_key]['ld']:.2f}, "
        f"t={100*b2['cold'][best_cst_key]['max_thickness']:.1f}%)",
    )
    ax_geo.axhline(0.0, color="#cccccc", lw=0.7)
    ax_geo.set_xlim(-0.02, 1.02)
    y_top_max = max(
        float(np.max(prof["naca_cmaes"]["y_upper"])),
        float(np.max(prof[best_cst_key]["y_upper"])),
        0.16,
    )
    ax_geo.set_ylim(-0.12, y_top_max * 1.48)
    ax_geo.set_ylabel("Airfoil y / c (Unrotated)")
    ax_geo.set_title(
        f"(a) 2D CST vs. NACA4 Geometry (Re={b2['reynolds']:.0f}, Bouzidi + NSCBC, t >= 12%)",
        fontweight="bold",
    )
    ax_geo.grid(True, ls=":", alpha=0.45)
    ax_geo.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.3)

    # Bottom subpanel of (a): Camber line & thickness comparison showing CST aft-loading freedom.
    ax_thk.plot(xs, prof["baseline"]["camber"], ":", color=c_base, lw=1.4, label="NACA 0012 camber")
    ax_thk.plot(xs, prof["naca_cmaes"]["camber"], "--", color=c_naca, lw=1.7, label="NACA4 camber")
    ax_thk.plot(xs, prof[best_cst_key]["camber"], "-", color=c_cma, lw=2.1, label="CST camber")
    ax_thk.plot(
        xs,
        prof[best_cst_key]["thickness"],
        "-.",
        color=c_bo,
        lw=1.6,
        label="CST thickness t(x)",
    )
    ax_thk.axhline(
        0.12, color="#cc4444", lw=0.9, ls="--", alpha=0.7, label="Min t_max = 0.12 floor"
    )
    thk_hi = max(
        float(np.max(prof[best_cst_key]["thickness"])),
        float(np.max(prof[best_cst_key]["camber"])),
        0.14,
    )
    ax_thk.set_ylim(-0.01, thk_hi * 1.52)
    ax_thk.set_xlim(-0.02, 1.02)
    ax_thk.set_xlabel("Chordwise Coordinate x / c")
    ax_thk.set_ylabel("Camber / Thickness")
    ax_thk.grid(True, ls=":", alpha=0.45)
    ax_thk.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=2, fontsize=6.9)

    # ---- Panel (b): 2D Equal-Budget Optimization Convergence Curves ----
    ax_b = fig.add_subplot(outer[0, 1])
    ev2 = np.asarray(b2["eval_axis"], dtype=np.float64)
    style_2d = [
        ("random_cst", "9D CST Random Search", c_rnd, ":", 1.5),
        ("naca_cmaes", "4D NACA CMA-ES", c_naca, "--", 1.9),
        ("cst_cem", "9D CST Diagonal CEM", c_cem, "-.", 1.9),
        ("cst_cmaes", "9D CST Full-Cov CMA-ES", c_cma, "-", 2.3),
        ("cst_bo", "9D CST Matérn-5/2 GP-BO", c_bo, "-", 2.3),
    ]
    all_vals_b: list[float] = []
    for key, lbl, col, ls, lw in style_2d:
        if key not in b2["curves"]:
            continue
        arr = np.asarray(b2["curves"][key], dtype=np.float64)
        all_vals_b.extend([float(arr.min()), float(arr.max())])
        ax_b.plot(ev2[: arr.size], arr, ls, color=col, lw=lw, label=lbl)
    ax_b.axhline(
        b2["baseline_reward"], color=c_base, lw=1.0, ls=":", label="Baseline NACA 0012 (0°)"
    )
    ylo_b = min(all_vals_b + [float(b2["baseline_reward"])])
    yhi_b = max(all_vals_b + [float(b2["baseline_reward"])])
    sp_b = max(0.3, yhi_b - ylo_b)
    ax_b.set_ylim(ylo_b - 0.10 * sp_b, yhi_b + 0.22 * sp_b)
    ax_b.set_xlim(1, ev2[-1])
    ax_b.set_xlabel(f"CFD Evaluations (Equal Budget = {int(ev2[-1])}, Feasible Best-So-Far)")
    ax_b.set_ylabel(r"Feasible Reward ($C_l / C_d$, $t_{\max} \geq 0.12$)")
    ax_b.set_title("(b) 2D Airfoil Optimization Convergence (Equal CFD Budget)", fontweight="bold")
    ax_b.grid(True, ls=":", alpha=0.45)
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.95)

    # ---- Panel (c): 3D Local B-Spline Support Profile + 3D Equal-Budget Convergence ----
    b3 = summary["bench_3d"]
    gs_c = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1, 0], height_ratios=[0.95, 1.35], hspace=0.42
    )
    ax_sup = fig.add_subplot(gs_c[0])
    ax_c3 = fig.add_subplot(gs_c[1])

    sup = b3["local_support_demo"]
    sx = np.asarray(sup["s"], dtype=np.float64)
    ax_sup.axvspan(
        0.0, 0.75, color="#e8f5e9", alpha=0.55, label="Exact zero-support zone (s < 0.75)"
    )
    ax_sup.plot(
        sx,
        sup["bernstein_disp"],
        "--",
        color=c_naca,
        lw=1.9,
        label="Global Bernstein (4x2x2): upstream bleed",
    )
    ax_sup.plot(
        sx,
        sup["bspline_disp"],
        "-",
        color=c_cma,
        lw=2.3,
        label="Local B-Spline (6x2x2, p=2): exact 0.0 for s < 0.75",
    )
    ax_sup.set_xlim(0.0, 1.0)
    ax_sup.set_ylim(-0.06, 1.15)
    ax_sup.set_xlabel("Normalized Rear-FFD Streamwise Coord s")
    ax_sup.set_ylabel("Norm. |Δy(s)|")
    ax_sup.set_title("(c) 3D Local B-Spline Support & Fastback Convergence", fontweight="bold")
    ax_sup.grid(True, ls=":", alpha=0.45)
    ax_sup.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.0)

    ev3 = np.asarray(b3["eval_axis"], dtype=np.float64)
    style_3d = [
        ("bernstein_cem", "Global Bernstein 8D CEM", c_naca, "--", 1.9),
        ("bspline_cem", "Local B-Spline 16D CEM", c_cem, "-.", 1.9),
        ("bspline_cmaes", "Local B-Spline 16D CMA-ES", c_cma, "-", 2.3),
        ("bspline_bo", "Local B-Spline 16D GP-BO", c_bo, "-", 2.3),
    ]
    all_vals_c: list[float] = []
    for key, lbl, col, ls, lw in style_3d:
        if key not in b3["curves"]:
            continue
        arr = np.asarray(b3["curves"][key], dtype=np.float64)
        all_vals_c.extend([float(arr.min()), float(arr.max())])
        ax_c3.plot(ev3[: arr.size], arr, ls, color=col, lw=lw, label=lbl)
    ylo_c = min(all_vals_c)
    yhi_c = max(all_vals_c)
    sp_c = max(0.05, yhi_c - ylo_c)
    ax_c3.set_ylim(ylo_c - 0.12 * sp_c, yhi_c + 0.22 * sp_c)
    ax_c3.set_xlim(1, ev3[-1])
    ax_c3.set_xlabel(f"3D CFD Evaluations (NSCBC, Budget = {int(ev3[-1])})")
    ax_c3.set_ylabel("Aero-Balance Reward J")
    ax_c3.grid(True, ls=":", alpha=0.45)
    ax_c3.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.2)

    # ---- Panel (d): Independent Cold-Start Verification Summary (2D L/D + 3D Cd) ----
    gs_d = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1, 1], height_ratios=[1.0, 1.08], hspace=0.48
    )
    ax_d2 = fig.add_subplot(gs_d[0])
    ax_d3 = fig.add_subplot(gs_d[1])

    order_2d = ["baseline", "naca_cmaes", "cst_cem", "cst_cmaes", "cst_bo"]
    lbls_2d = ["NACA\n0012", "4D NACA\nCMA-ES", "9D CST\nCEM", "9D CST\nCMA-ES", "9D CST\nGP-BO"]
    cols_2d = [c_base, c_naca, c_cem, c_cma, c_bo]
    vals_2d = [b2["cold"][k]["ld"] for k in order_2d]
    x2 = np.arange(len(order_2d))
    bars2 = ax_d2.bar(x2, vals_2d, width=0.58, color=cols_2d)
    ax_d2.set_xticks(x2, lbls_2d, fontsize=7.6)
    ax_d2.set_ylabel(r"Cold-Start $C_l / C_d$")
    ax_d2.set_ylim(min(0.0, min(vals_2d) - 0.1), max(vals_2d) * 1.26)
    ax_d2.set_title("(d) Independent Cold-Start Verification (2D & 3D)", fontweight="bold")
    ax_d2.grid(True, axis="y", ls=":", alpha=0.45)
    for bar, v in zip(bars2, vals_2d, strict=True):
        v_disp = 0.0 if abs(v) < 1e-4 else v
        ax_d2.text(
            bar.get_x() + bar.get_width() / 2,
            max(v_disp, 0.0) + max(vals_2d) * 0.03,
            f"{v_disp:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    order_3d = ["baseline", "bernstein_cem", "bspline_cem", "bspline_cmaes", "bspline_bo"]
    lbls_3d = [
        "Baseline\n25°",
        "Bernstein\n8D CEM",
        "B-Spline\n16D CEM",
        "B-Spline\n16D CMA-ES",
        "B-Spline\n16D GP-BO",
    ]
    cols_3d = [c_base, c_naca, c_cem, c_cma, c_bo]
    vals_3d = [b3["cold"][k]["cd"] for k in order_3d]
    base_cd3 = b3["cold"]["baseline"]["cd"]
    x3 = np.arange(len(order_3d))
    bars3 = ax_d3.bar(x3, vals_3d, width=0.58, color=cols_3d, zorder=3)
    ax_d3.axhline(base_cd3, color=c_base, lw=0.9, ls=":", zorder=1)
    ax_d3.set_xticks(x3, lbls_3d, fontsize=7.4)
    ax_d3.set_ylabel(r"Cold-Start 3D $C_d$")
    ymin3 = min(vals_3d) * 0.80
    ymax3 = max(vals_3d) * 1.20
    ax_d3.set_ylim(ymin3, ymax3)
    ax_d3.grid(True, axis="y", ls=":", alpha=0.45, zorder=0)
    for idx, (bar, v) in enumerate(zip(bars3, vals_3d, strict=True)):
        pct = 100.0 * (v - base_cd3) / max(base_cd3, 1e-12)
        txt = f"{v:.3f}" if idx == 0 else f"{v:.3f}\n({pct:+.1f}%)"
        ax_d3.text(
            bar.get_x() + bar.get_width() / 2,
            v + (ymax3 - ymin3) * 0.025,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            zorder=5,
            bbox={
                "boxstyle": "round,pad=0.14",
                "facecolor": "#ffffff",
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )
    sp = b3["nscbc_speedup"]
    ax_d3.text(
        0.985,
        0.04,
        (
            f"NSCBC eval speedup: {sp['speedup_x']:.2f}x "
            f"({sp['zouhe_eval_s']:.2f}s -> {sp['nscbc_eval_s']:.2f}s/eval; "
            f"V/V0 >= 90%)"
        ),
        transform=ax_d3.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f3f9f4", "edgecolor": "#8bc49a"},
    )

    fig.suptitle(
        "aero-rl v0.9.1 — Pure-NumPy 2D CST + 3D Local B-Spline FFD + "
        "Full-Cov CMA-ES & TuRBO GP-BO (NSCBC)",
        fontsize=12.4,
        fontweight="bold",
        y=0.965,
    )
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=135)
    plt.close(fig)
    return fig_path
