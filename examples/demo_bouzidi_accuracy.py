"""Benchmark 2nd-order Bouzidi curved-boundary accuracy, sub-grid smoothness, and GPU overhead.

Generates a two-panel publication figure (`docs/assets/bouzidi_convergence.png`):
  - Left:  2D offset Poiseuille & 3D circular pipe Hagen-Poiseuille log-log grid convergence
           (Staircase O(dx) vs. Bouzidi O(dx^2)).
  - Right: 3D sphere sub-grid translation Cd(dx) smoothness across dx in [0, 1] with
           CUDA throughput (MLUPS) overhead callout.

Example:
    python examples/demo_bouzidi_accuracy.py --backend auto
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    available_backends,
    box_channel_curved_links,
    create_solver,
    sphere_curved_links,
    sphere_mask,
)

# Exact D3Q19 discrete velocity tables for analytical circular pipe wall distance extraction.
_CX3 = np.array([0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0], dtype=np.intp)
_CY3 = np.array([0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1], dtype=np.intp)
_CZ3 = np.array([0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1], dtype=np.intp)


def _poiseuille_2d_error(
    backend: str, ny: int, q_bot: float, q_top: float, use_bouzidi: bool
) -> tuple[float, float]:
    h_eff = float(ny - 3) + q_bot + q_top
    y_bot = 1.0 - q_bot
    y_top = float(ny - 2) + q_top

    cfg = SolverConfig(
        nx=4 * ny,
        ny=ny,
        nu=0.12,
        u_inlet=0.006,
        collision=CollisionModel.TRT,
        trt_magic=0.1875,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    mask = np.zeros((cfg.ny, cfg.nx), dtype=np.uint8)
    mask[0, :] = 1
    mask[-1, :] = 1

    solver = create_solver(backend, cfg)
    solver.set_obstacle_mask(mask)
    if use_bouzidi:
        coords, dirs, q_vals = box_channel_curved_links(mask, y_bot=y_bot, y_top=y_top)
        solver.set_curved_boundary_links(coords, dirs, q_vals)
    solver.reset()

    steps = int(np.ceil(5.5 * h_eff * h_eff / cfg.nu))
    solver.step(steps)

    rho = solver.density()
    ux = solver.velocity_x()
    xm = cfg.nx // 2
    yc = cfg.ny // 2
    span_x = max(4, cfg.nx // 4)
    grad_p = -(float(rho[yc, xm + span_x]) - float(rho[yc, xm - span_x])) / (3.0 * 2.0 * span_x)
    rho_loc = float(rho[yc, xm])

    ys = np.arange(1, cfg.ny - 1, dtype=np.float64)
    u_exact = grad_p / (2.0 * rho_loc * float(cfg.nu)) * (ys - y_bot) * (y_top - ys)
    u_num = ux[1:-1, xm].astype(np.float64)
    l2_err = float(np.linalg.norm(u_num - u_exact) / np.linalg.norm(u_exact))
    return h_eff, l2_err


def _pipe_3d_curved_links(
    mask: NDArray[np.uint8], cy: float, cz: float, radius: float
) -> tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]]:
    nz, ny, nx = mask.shape
    solid = mask != 0
    fluid = ~solid
    zs_l, ys_l, xs_l, ds_l, qs_l = [], [], [], [], []
    r2 = radius * radius

    for d in range(1, 19):
        dx, dy, dz = int(_CX3[d]), int(_CY3[d]), int(_CZ3[d])
        a = float(dy * dy + dz * dz)
        if a == 0.0:
            continue
        x0, x1 = max(0, -dx), nx - max(0, dx)
        y0, y1 = max(0, -dy), ny - max(0, dy)
        z0, z1 = max(0, -dz), nz - max(0, dz)
        hit = (
            fluid[z0:z1, y0:y1, x0:x1]
            & solid[z0 + dz : z1 + dz, y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        )
        iz, iy, ix = np.nonzero(hit)
        if iz.size == 0:
            continue
        iz = iz + z0
        iy = iy + y0
        ix = ix + x0
        dy0 = iy.astype(np.float64) - cy
        dz0 = iz.astype(np.float64) - cz
        b = 2.0 * (dy0 * dy + dz0 * dz)
        c = dy0 * dy0 + dz0 * dz0 - r2
        q = (-b + np.sqrt(np.maximum(0.0, b * b - 4.0 * a * c))) / (2.0 * a)
        zs_l.append(iz.astype(np.intp, copy=False))
        ys_l.append(iy.astype(np.intp, copy=False))
        xs_l.append(ix.astype(np.intp, copy=False))
        ds_l.append(np.full(iz.size, d, dtype=np.uint8))
        qs_l.append(np.clip(q, 1e-4, 1.0).astype(np.float32))

    coords = np.column_stack(
        [np.concatenate(zs_l), np.concatenate(ys_l), np.concatenate(xs_l)]
    )
    return np.ascontiguousarray(coords, dtype=np.intp), np.concatenate(ds_l), np.concatenate(qs_l)


def _pipe_3d_error(backend: str, radius: float, use_bouzidi: bool) -> tuple[float, float]:
    span = 2 * int(np.ceil(radius)) + 4
    cfg = SolverConfig(
        nx=3 * span,
        ny=span,
        nz=span,
        nu=0.12,
        u_inlet=0.008,
        collision=CollisionModel.TRT,
        trt_magic=0.1875,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    cy = 0.5 * (cfg.ny - 1)
    cz = 0.5 * (cfg.nz - 1)
    yy, zz = np.meshgrid(
        np.arange(cfg.ny, dtype=np.float64) - cy,
        np.arange(cfg.nz, dtype=np.float64) - cz,
        indexing="ij",
    )
    r2_grid = yy * yy + zz * zz
    solid_yz = (r2_grid >= radius * radius).T  # (nz, ny)
    mask = np.broadcast_to(solid_yz[:, :, None], (cfg.nz, cfg.ny, cfg.nx)).astype(np.uint8).copy()

    solver = create_solver(backend, cfg)
    solver.set_obstacle_mask(mask)
    if use_bouzidi:
        coords, dirs, q_vals = _pipe_3d_curved_links(mask, cy, cz, radius)
        solver.set_curved_boundary_links(coords, dirs, q_vals)
    solver.reset()

    steps = int(np.ceil(8.0 * radius * radius / cfg.nu))
    solver.step(steps)

    rho = solver.density()
    ux = solver.velocity_x()
    xm = cfg.nx // 2
    span_x = max(4, cfg.nx // 4)
    fluid_slice = mask[:, :, xm] == 0
    rho_hi = float(rho[:, :, xm + span_x][fluid_slice].mean())
    rho_lo = float(rho[:, :, xm - span_x][fluid_slice].mean())
    grad_p = -(rho_hi - rho_lo) / (3.0 * 2.0 * span_x)
    rho_loc = float(rho[:, :, xm][fluid_slice].mean())

    u_exact = grad_p / (4.0 * rho_loc * float(cfg.nu)) * (radius * radius - r2_grid.T[fluid_slice])
    u_num = ux[:, :, xm][fluid_slice].astype(np.float64)
    l2_err = float(np.linalg.norm(u_num - u_exact) / np.linalg.norm(u_exact))
    return 2.0 * radius, l2_err


def _sphere_shift_study(
    backend: str,
    grid: tuple[int, int, int],
    radius: float,
    shifts: NDArray[np.float64],
    steps: int,
) -> dict[str, Any]:
    nx, ny, nz = grid
    u_inlet = 0.04
    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        nu=0.045,
        u_inlet=u_inlet,
        collision=CollisionModel.TRT,
        trt_magic=0.1875,
        boundary=BoundaryCondition.ChannelFreeSlip,
        sponge_width=max(8, nx // 7),
        sponge_strength=0.4,
    )
    cy, cz = 0.5 * (ny - 1), 0.5 * (nz - 1)
    q_area = 0.5 * (u_inlet**2) * float(np.pi * radius * radius)
    solver = create_solver(backend, cfg)
    cd_stair: list[float] = []
    cd_bouz: list[float] = []

    for dx in shifts:
        cx = 0.30 * nx + float(dx)
        mask = sphere_mask(nx, ny, nz, cx, cy, cz, radius)

        solver.set_obstacle_mask(mask)
        solver.reset()
        solver.step(steps)
        cd_stair.append(solver.compute_forces().fx / q_area)

        coords, dirs, q_vals = sphere_curved_links(mask, cx, cy, cz, radius)
        solver.set_curved_boundary_links(coords, dirs, q_vals)
        solver.reset()
        solver.step(steps)
        cd_bouz.append(solver.compute_forces().fx / q_area)

    arr_s = np.asarray(cd_stair, dtype=np.float64)
    arr_b = np.asarray(cd_bouz, dtype=np.float64)
    return {
        "shifts": shifts.tolist(),
        "cd_stair": arr_s.tolist(),
        "cd_bouz": arr_b.tolist(),
        "std_stair": float(np.std(arr_s)),
        "std_bouz": float(np.std(arr_b)),
        "ptp_stair": float(np.ptp(arr_s)),
        "ptp_bouz": float(np.ptp(arr_b)),
        "std_ratio": float(np.std(arr_s) / max(np.std(arr_b), 1e-12)),
    }


def _benchmark_throughput_3d(
    backend: str, grid: tuple[int, int, int], radius: float, warmup: int, timed: int
) -> dict[str, Any]:
    nx, ny, nz = grid
    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        nu=0.015,
        u_inlet=0.05,
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelFreeSlip,
        smagorinsky_cs=0.16,
        sponge_width=max(8, nx // 8),
        sponge_strength=0.4,
    )
    cx, cy, cz = 0.30 * nx, 0.5 * (ny - 1), 0.5 * (nz - 1)
    mask = sphere_mask(nx, ny, nz, cx, cy, cz, radius)
    coords, dirs, q_vals = sphere_curved_links(mask, cx, cy, cz, radius)
    n_unique_cells = int(np.unique(coords, axis=0).shape[0])

    solver = create_solver(backend, cfg)
    solver.set_obstacle_mask(mask)
    solver.reset()
    solver.step(warmup)
    off_samples: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        solver.step(timed)
        _ = solver.compute_forces()
        dt = time.perf_counter() - t0
        off_samples.append((nx * ny * nz * timed) / (max(dt, 1e-6) * 1e6))
    mlups_off = float(np.median(off_samples))

    solver.set_curved_boundary_links(coords, dirs, q_vals)
    solver.reset()
    solver.step(warmup)
    on_samples: list[float] = []
    for _ in range(3):
        t1 = time.perf_counter()
        solver.step(timed)
        _ = solver.compute_forces()
        dt = time.perf_counter() - t1
        on_samples.append((nx * ny * nz * timed) / (max(dt, 1e-6) * 1e6))
    mlups_on = float(np.median(on_samples))

    return {
        "grid": list(grid),
        "n_links": int(coords.shape[0]),
        "n_curved_cells": n_unique_cells,
        "curved_cell_frac": float(n_unique_cells / (nx * ny * nz)),
        "mlups_off": float(mlups_off),
        "mlups_on": float(mlups_on),
        "overhead_pct": float((1.0 - mlups_on / max(mlups_off, 1e-9)) * 100.0),
    }


def _fit_slope(xs: list[float], ys: list[float]) -> float:
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def _plot_figure(summary: dict[str, Any], fig_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "legend.fontsize": 8.6,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 5.15), dpi=145)
    fig.patch.set_facecolor("#ffffff")

    # Left panel: log-log spatial convergence (dx = 1 / L_char).
    p2 = summary["poiseuille_2d"]
    p3 = summary["pipe_3d"]
    dx2 = [1.0 / h for h in p2["h_eff"]]
    dx3 = [1.0 / d for d in p3["diameters"]]

    ax_l.loglog(
        dx2,
        p2["err_stair"],
        "s--",
        color="#d95f02",
        lw=1.8,
        ms=6.5,
        label=f"2D Poiseuille Staircase (slope {p2['order_stair']:.2f})",
    )
    ax_l.loglog(
        dx2,
        p2["err_bouz"],
        "o-",
        color="#1b7837",
        lw=2.3,
        ms=7.0,
        label=f"2D Poiseuille Bouzidi (slope {p2['order_bouz']:.2f})",
    )
    ax_l.loglog(
        dx3,
        p3["err_stair"],
        "^--",
        color="#e7298a",
        lw=1.8,
        ms=6.5,
        label=f"3D Pipe Staircase (slope {p3['order_stair']:.2f})",
    )
    ax_l.loglog(
        dx3,
        p3["err_bouz"],
        "D-",
        color="#2166ac",
        lw=2.3,
        ms=6.5,
        label=f"3D Pipe Bouzidi (slope {p3['order_bouz']:.2f})",
    )

    # Reference O(dx) and O(dx^2) slope guides placed cleanly away from curves.
    dx_ref = np.array([min(dx2 + dx3) * 1.02, max(dx2 + dx3) * 0.96])
    ax_l.loglog(
        dx_ref, 2.2 * dx_ref, ":", color="#666666", lw=1.35, label=r"Reference $O(\Delta x)$"
    )
    ax_l.loglog(
        dx_ref, 1.3 * dx_ref**2, "-.", color="#222222", lw=1.35, label=r"Reference $O(\Delta x^2)$"
    )

    e_min = min(min(p2["err_bouz"]), min(p3["err_bouz"]))
    e_max = max(max(p2["err_stair"]), max(p3["err_stair"]))
    ax_l.set_ylim(e_min * 0.14, e_max * 2.4)
    ax_l.set_xlabel(r"Normalized Grid Spacing $\Delta x / L_{\mathrm{char}}$")
    ax_l.set_ylabel(r"Relative $L_2$ Velocity Error")
    ax_l.set_title("Spatial Convergence: Staircase vs. Bouzidi (2D & 3D)", fontweight="bold")
    ax_l.grid(True, which="both", ls=":", alpha=0.45)
    ax_l.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)

    # Right panel: 3D sphere sub-grid translation Cd(dx) smoothness + GPU throughput badge.
    sh = summary["sphere_shift_3d"]
    bench = summary["throughput_3d"]
    shifts = np.asarray(sh["shifts"], dtype=np.float64)
    cd_s = np.asarray(sh["cd_stair"], dtype=np.float64)
    cd_b = np.asarray(sh["cd_bouz"], dtype=np.float64)

    ax_r.plot(
        shifts,
        cd_s,
        "s--",
        color="#d95f02",
        lw=2.0,
        ms=6.5,
        label=f"Staircase Half-Way (std={sh['std_stair']:.4f}, ptp={sh['ptp_stair']:.4f})",
    )
    ax_r.plot(
        shifts,
        cd_b,
        "o-",
        color="#2166ac",
        lw=2.4,
        ms=6.5,
        label=f"Bouzidi 2nd-Order (std={sh['std_bouz']:.4f}, ptp={sh['ptp_bouz']:.4f})",
    )
    ax_r.fill_between(
        shifts,
        cd_b.mean() - sh["std_bouz"],
        cd_b.mean() + sh["std_bouz"],
        color="#2166ac",
        alpha=0.14,
    )

    y_lo = min(float(cd_s.min()), float(cd_b.min()))
    y_hi = max(float(cd_s.max()), float(cd_b.max()))
    span_y = max(0.02, y_hi - y_lo)
    ax_r.set_ylim(y_lo - 0.58 * span_y, y_hi + 0.38 * span_y)
    ax_r.set_xlim(-0.04, 1.04)
    ax_r.set_xlabel(r"Sub-Grid Sphere Center Shift $\Delta x$ (lattice cells)")
    ax_r.set_ylabel(r"3D Sphere Drag Coefficient $C_d$")
    ax_r.set_title("Sub-Grid Drag Smoothness (3D Sphere Translation)", fontweight="bold")
    ax_r.grid(True, ls=":", alpha=0.45)
    ax_r.legend(loc="upper right", frameon=True, framealpha=0.94)

    g_str = "x".join(str(v) for v in bench["grid"])
    badge = (
        f"Drag jitter reduction: {sh['std_ratio']:.1f}x lower std "
        f"({sh['ptp_stair'] / max(sh['ptp_bouz'], 1e-12):.1f}x lower ptp)\n"
        f"{summary['backend'].upper()} {g_str} (RR+LES+Sponge, "
        f"{bench['curved_cell_frac'] * 100:.2f}% curved cells):\n"
        f"Bouzidi OFF: {bench['mlups_off']:.0f} MLUPS  |  "
        f"Bouzidi ON: {bench['mlups_on']:.0f} MLUPS ({bench['overhead_pct']:.1f}% overhead)"
    )
    ax_r.text(
        0.03,
        0.04,
        badge,
        transform=ax_r.transAxes,
        fontsize=8.2,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "#f4f7fb", "edgecolor": "#9eb3c8"},
    )

    fig.suptitle(
        "aero-rl v0.5.0 — Sparse Bouzidi (2001) 2nd-Order Curved Boundaries",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=145)
    plt.close(fig)
    return fig_path


def run_demo(
    *,
    backend: str = "auto",
    nys_2d: tuple[int, ...] = (11, 17, 25, 37),
    radii_3d: tuple[float, ...] = (4.8, 6.8, 10.2, 13.8),
    shift_grid: tuple[int, int, int] = (96, 40, 40),
    shift_radius: float = 6.2,
    shift_steps: int = 2200,
    n_shifts: int = 11,
    bench_grid: tuple[int, int, int] = (128, 64, 64),
    bench_radius: float = 12.2,
    bench_warmup: int = 400,
    bench_steps: int = 1500,
    out_dir: Path | None = Path("outputs/bouzidi_demo"),
    fig_path: Path = Path("docs/assets/bouzidi_convergence.png"),
) -> tuple[dict[str, Any], Path]:
    resolved = (
        ("cuda" if "cuda" in available_backends() else "cpu") if backend == "auto" else backend
    )

    # 1. 2D sub-grid offset Poiseuille convergence.
    h_vals, e2_s, e2_b = [], [], []
    for ny in nys_2d:
        h, es = _poiseuille_2d_error(resolved, ny, q_bot=0.25, q_top=0.35, use_bouzidi=False)
        _, eb = _poiseuille_2d_error(resolved, ny, q_bot=0.25, q_top=0.35, use_bouzidi=True)
        h_vals.append(h)
        e2_s.append(es)
        e2_b.append(eb)
    dx2 = [1.0 / h for h in h_vals]
    order2_s = _fit_slope(dx2, e2_s)
    order2_b = _fit_slope(dx2, e2_b)
    print(
        f"[{resolved.upper()}] 2D Offset Poiseuille: "
        f"stair order={order2_s:.2f} (min={e2_s[-1]:.4e}) | "
        f"bouzidi order={order2_b:.2f} (min={e2_b[-1]:.4e})"
    )

    # 2. 3D non-integer circular pipe convergence.
    d_vals, e3_s, e3_b = [], [], []
    for r in radii_3d:
        diam, es = _pipe_3d_error(resolved, r, use_bouzidi=False)
        _, eb = _pipe_3d_error(resolved, r, use_bouzidi=True)
        d_vals.append(diam)
        e3_s.append(es)
        e3_b.append(eb)
    dx3 = [1.0 / d for d in d_vals]
    order3_s = _fit_slope(dx3, e3_s)
    order3_b = _fit_slope(dx3, e3_b)
    print(
        f"[{resolved.upper()}] 3D Circular Pipe:     "
        f"stair order={order3_s:.2f} (min={e3_s[-1]:.4e}) | "
        f"bouzidi order={order3_b:.2f} (min={e3_b[-1]:.4e})"
    )

    # 3. 3D sphere sub-grid translation drag smoothness.
    shifts = np.linspace(0.0, 1.0, n_shifts)
    sh = _sphere_shift_study(resolved, shift_grid, shift_radius, shifts, shift_steps)
    print(
        f"[{resolved.upper()}] 3D Sphere Shift:      "
        f"stair std={sh['std_stair']:.5f} vs bouzidi std={sh['std_bouz']:.5f} "
        f"({sh['std_ratio']:.2f}x smoother)"
    )

    # 4. 3D throughput benchmark (Bouzidi OFF vs ON).
    bench = _benchmark_throughput_3d(resolved, bench_grid, bench_radius, bench_warmup, bench_steps)
    print(
        f"[{resolved.upper()}] 3D Throughput {bench['grid']}: "
        f"OFF={bench['mlups_off']:.0f} MLUPS, ON={bench['mlups_on']:.0f} MLUPS "
        f"(overhead={bench['overhead_pct']:+.2f}%, curved={bench['n_curved_cells']:,} cells)"
    )

    summary: dict[str, Any] = {
        "backend": resolved,
        "poiseuille_2d": {
            "ny": list(nys_2d),
            "h_eff": h_vals,
            "err_stair": e2_s,
            "err_bouz": e2_b,
            "order_stair": order2_s,
            "order_bouz": order2_b,
        },
        "pipe_3d": {
            "radii": list(radii_3d),
            "diameters": d_vals,
            "err_stair": e3_s,
            "err_bouz": e3_b,
            "order_stair": order3_s,
            "order_bouz": order3_b,
        },
        "sphere_shift_3d": sh,
        "throughput_3d": bench,
    }
    saved = _plot_figure(summary, fig_path)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved figure: {saved} ({saved.stat().st_size / 1024:.1f} KB)")
    return summary, saved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Bouzidi 2nd-order convergence & smoothness demo.")
    p.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--fig-path", type=Path, default=Path("docs/assets/bouzidi_convergence.png"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/bouzidi_demo"))
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_demo(backend=a.backend, out_dir=a.out_dir, fig_path=a.fig_path)
