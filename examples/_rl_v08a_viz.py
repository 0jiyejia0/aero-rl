"""Publication-quality 4-panel benchmark visualization for v0.8a RL & ERA/OKID-LQG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _val_std(rec: dict[str, Any], key: str) -> tuple[float, float]:
    if f"{key}_mean" in rec:
        return float(rec[f"{key}_mean"]), float(rec.get(f"{key}_std", 0.0))
    return float(rec.get(key, 0.0)), 0.0


def export_rl_v08a_figure(summary: dict[str, Any], fig_path: str | Path) -> Path:
    """Export 4-panel publication-quality figure for v0.8a held-out benchmarks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=170)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # ------------------------------------------------------------------
    # (a) Re=100 Laminar Cylinder (Held-Out Phases: 162, 487, 812, 1137)
    # ------------------------------------------------------------------
    ba = summary["bench_a_re100"]
    items_a = [
        ("ERA-LQG\n(Surface)", ba["era_lqg_surface"], "#64748b"),
        ("ERA-LQG\n(Wake)", ba["era_lqg_wake"], "#475569"),
        ("13D CEM\n(Hand-Sym)", ba["cem_13d"], "#d97706"),
        ("Equiv.\nTanh-PPO", ba["equiv_tanh_ppo"], "#2563eb"),
        ("Equiv.\nBatched SAC", ba["equiv_sac"], "#059669"),
    ]
    xs_a = np.arange(len(items_a))
    means_a = [_val_std(r, "mean_return")[0] for _, r, _ in items_a]
    stds_a = [_val_std(r, "mean_return")[1] for _, r, _ in items_a]
    colors_a = [c for _, _, c in items_a]

    bars_a = ax_a.bar(
        xs_a, means_a, yerr=stds_a, capsize=4, width=0.58,
        color=colors_a, edgecolor="#1e293b", linewidth=0.8, alpha=0.92,
    )
    cem_ret = means_a[2]
    ax_a.axhline(cem_ret, color="#d97706", linestyle="--", linewidth=1.1, alpha=0.85)
    ax_a.axhline(0.0, color="#94a3b8", linewidth=0.7)
    ax_a.set_xticks(xs_a, [lbl for lbl, _, _ in items_a])
    ax_a.set_ylabel("Held-Out 4-Phase Return")
    ax_a.set_title("(a) Re=100 Cylinder AFC — Held-Out Phases (162, 487, 812, 1137)")
    ax_a.grid(axis="y", alpha=0.25)

    ymin_a = min(0.0, min(m - s for m, s in zip(means_a, stds_a, strict=True)) - 2.2)
    ymax_a = max(means_a) + max(stds_a) + 3.4
    ax_a.set_ylim(ymin_a, ymax_a)
    for bar, (_, r, _), m, s in zip(bars_a, items_a, means_a, stds_a, strict=True):
        cd_pct = _val_std(r, "mean_drag_reduction_pct")[0]
        act_rms = _val_std(r, "mean_act_rms")[0]
        y_txt = (m + s + 0.35) if m >= 0 else (m - s - 1.55)
        ax_a.text(
            bar.get_x() + bar.get_width() * 0.5,
            y_txt,
            f"{m:+.2f}\nCd -{cd_pct:.1f}%\n|a|={act_rms:.2f}",
            ha="center",
            va="bottom" if m >= 0 else "top",
            fontsize=7.3,
            color="#0f172a",
        )

    # ------------------------------------------------------------------
    # (b) Re=800 LES Wall-Surface Cp POMDP (Clean & Noisy sigma=0.50)
    # ------------------------------------------------------------------
    bb = summary["bench_b_re800"]
    methods_b = [
        ("ERA-LQG\n(Surf)", "era_lqg", "#64748b"),
        ("v0.6b\nGRU-PPO", "v06b_gru", "#94a3b8"),
        ("Asym.\nBatched SAC", "asym_sac", "#059669"),
        ("Asym. Tanh\nGRU+Aux", "asym_gru_aux", "#2563eb"),
    ]
    xs_b = np.arange(len(methods_b))
    w_b = 0.34
    clean_m = [_val_std(bb["clean"][k], "mean_return")[0] for _, k, _ in methods_b]
    clean_s = [_val_std(bb["clean"][k], "mean_return")[1] for _, k, _ in methods_b]
    noisy_m = [_val_std(bb["noisy"][k], "mean_return")[0] for _, k, _ in methods_b]
    noisy_s = [_val_std(bb["noisy"][k], "mean_return")[1] for _, k, _ in methods_b]
    oracle_m, oracle_s = _val_std(bb["wake_oracle"], "mean_return")

    b1 = ax_b.bar(
        xs_b - w_b * 0.5, clean_m, yerr=clean_s, width=w_b, capsize=3.5,
        color="#2563eb", edgecolor="#1e293b", linewidth=0.75, alpha=0.92,
        label="Clean Wall $C_p$ ($\\sigma=0$)",
    )
    b2 = ax_b.bar(
        xs_b + w_b * 0.5, noisy_m, yerr=noisy_s, width=w_b, capsize=3.5,
        color="#f97316", edgecolor="#1e293b", linewidth=0.75, alpha=0.90,
        label="Noisy Wall $C_p$ ($\\sigma=0.50$)",
    )
    ax_b.axhline(
        oracle_m, color="#0f766e", linestyle="--", linewidth=1.3,
        label=f"Wake Oracle Upper Bound ({oracle_m:+.2f})",
    )
    if oracle_s > 0:
        ax_b.axhspan(oracle_m - oracle_s, oracle_m + oracle_s, color="#0f766e", alpha=0.10)
    ax_b.axhline(0.0, color="#94a3b8", linewidth=0.7)
    ax_b.set_xticks(xs_b, [lbl for lbl, _, _ in methods_b])
    ax_b.set_ylabel("Held-Out 4-Phase Return")
    ax_b.set_title("(b) Re=800 LES Surface $C_p$ POMDP (12 Taps, h=1) — Closing Oracle Gap")
    ax_b.grid(axis="y", alpha=0.25)
    ymin_b = min(-2.0, min(clean_m + noisy_m) - 2.5)
    ymax_b = max(oracle_m + oracle_s, max(clean_m + noisy_m)) + 4.5
    ax_b.set_ylim(ymin_b, ymax_b)
    for bars, vals, errs in ((b1, clean_m, clean_s), (b2, noisy_m, noisy_s)):
        for bar, m, s in zip(bars, vals, errs, strict=True):
            y_t = (m + s + 0.3) if m >= 0 else (m - s - 0.4)
            ax_b.text(
                bar.get_x() + bar.get_width() * 0.5,
                y_t,
                f"{m:+.1f}",
                ha="center",
                va="bottom" if m >= 0 else "top",
                fontsize=7.6,
            )
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # (c) GRU Hidden-State Real-Time Force Reconstruction (12 Wall Cp Only)
    # ------------------------------------------------------------------
    tr = bb["physics_recon"]
    steps_c = np.arange(len(tr["cd_true"]))
    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)

    l1 = ax_c.plot(
        steps_c, tr["cd_true"], color="#1d4ed8", linewidth=1.9, label="True $C_d(t)$"
    )
    l2 = ax_c.plot(
        steps_c, tr["cd_pred"], color="#60a5fa", linestyle="--", linewidth=1.7,
        label=f"GRU $\\hat{{C}}_d(t)$ ($R^2={tr['r2_cd']:.3f}$)",
    )
    l3 = ax_c2.plot(
        steps_c, tr["cl_true"], color="#dc2626", linewidth=1.6, alpha=0.85, label="True $C_l(t)$"
    )
    l4 = ax_c2.plot(
        steps_c, tr["cl_pred"], color="#fb923c", linestyle=":", linewidth=2.0,
        label=f"GRU $\\hat{{C}}_l(t)$ ($R^2={tr['r2_cl']:.3f}$)",
    )
    ax_c.set_xlabel("Control Step $t$ (Held-Out Phase, Pure 12 Wall $C_p$ Deployment)")
    ax_c.set_ylabel("Drag Coefficient $C_d$", color="#1d4ed8")
    ax_c2.set_ylabel("Lift Coefficient $C_l$", color="#dc2626")
    ax_c.set_title("(c) GRU Hidden-State Force Observer (Re=800 LES, Zero Wake Sensors)")
    ax_c.grid(alpha=0.25)
    cd_lo = min(tr["cd_true"] + tr["cd_pred"]) - 0.15
    cd_hi = max(tr["cd_true"] + tr["cd_pred"]) + 0.85
    ax_c.set_ylim(cd_lo, cd_hi)
    cl_abs = max(1.0, max(abs(v) for v in tr["cl_true"] + tr["cl_pred"]) * 1.55)
    ax_c2.set_ylim(-cl_abs, cl_abs)
    lines_c = l1 + l2 + l3 + l4
    ax_c.legend(
        lines_c, [ln.get_label() for ln in lines_c],
        loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.6,
    )

    # ------------------------------------------------------------------
    # (d) AoA=20 deg Stalled Airfoil (NACA 0015 Bouzidi, 14 Wall Cp)
    # ------------------------------------------------------------------
    bc = summary["bench_c_stall"]
    items_d = [
        ("Uncontrolled\n(Stalled)", bc["uncontrolled"], "#94a3b8"),
        ("ERA-LQG\n(Surface)", bc["era_lqg_surface"], "#64748b"),
        ("Open-Loop\n$F^+=0.65$", bc["open_loop_best"], "#d97706"),
        ("Asym.\nBatched SAC", bc["asym_sac"], "#059669"),
        ("Asym. Tanh\nGRU+Aux", bc["asym_gru_aux"], "#2563eb"),
    ]
    xs_d = np.arange(len(items_d))
    means_d = [_val_std(r, "mean_return")[0] for _, r, _ in items_d]
    stds_d = [_val_std(r, "mean_return")[1] for _, r, _ in items_d]
    colors_d = [c for _, _, c in items_d]

    bars_d = ax_d.bar(
        xs_d, means_d, yerr=stds_d, capsize=4, width=0.58,
        color=colors_d, edgecolor="#1e293b", linewidth=0.8, alpha=0.92,
    )
    ax_d.axhline(means_d[2], color="#d97706", linestyle="--", linewidth=1.1, alpha=0.85)
    ax_d.set_xticks(xs_d, [lbl for lbl, _, _ in items_d])
    ax_d.set_ylabel("Held-Out 4-Phase Return")
    ax_d.set_title("(d) AoA=20° Stalled Airfoil Bouzidi DSJA — Held-Out (125, 375, 625, 875)")
    ax_d.grid(axis="y", alpha=0.25)
    ymin_d = min(0.0, min(m - s for m, s in zip(means_d, stds_d, strict=True)) - 6.0)
    ymax_d = max(m + s for m, s in zip(means_d, stds_d, strict=True)) + 19.0
    ax_d.set_ylim(ymin_d, ymax_d)
    for bar, (_, r, _), m, s in zip(bars_d, items_d, means_d, stds_d, strict=True):
        ld_v = _val_std(r, "mean_ld")[0]
        cl_g = _val_std(r, "mean_cl_gain_pct")[0]
        ax_d.text(
            bar.get_x() + bar.get_width() * 0.5,
            m + s + 1.4,
            f"{m:+.1f}\nL/D={ld_v:.2f}\nCl {cl_g:+.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#0f172a",
        )

    fig.suptitle(
        "aero-rl v0.8a: GPU-Native RL Core (TanhNormal + Asymmetric Critic + Aux Physics + "
        "Equivariance + Batched SAC) vs. Pure-NumPy ERA/OKID-LQG",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    out = Path(fig_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out
