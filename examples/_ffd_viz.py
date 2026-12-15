"""PyVista 3/4-view surface-Cp + FFD-cage + wake-Q figure and morph GIF exporter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import TriangleMesh, render_3d_comparison_frame, render_3d_triview_frame


def compute_wake_q_and_omega_x(
    ux: NDArray[np.float32],
    uy: NDArray[np.float32],
    uz: NDArray[np.float32],
    mask: NDArray[np.uint8],
    x_cut_start: float,
    sponge_trim: int = 20,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute 3D Q-criterion and streamwise vorticity omega_x isolating rear/wake vortices."""
    dux_dz, dux_dy, dux_dx = np.gradient(ux)
    duy_dz, duy_dy, duy_dx = np.gradient(uy)
    duz_dz, duz_dy, duz_dx = np.gradient(uz)

    s_xy = 0.5 * (dux_dy + duy_dx)
    s_xz = 0.5 * (dux_dz + duz_dx)
    s_yz = 0.5 * (duy_dz + duz_dy)
    o_xy = 0.5 * (dux_dy - duy_dx)
    o_xz = 0.5 * (dux_dz - duz_dx)
    o_yz = 0.5 * (duy_dz - duz_dy)
    s_sq = dux_dx**2 + duy_dy**2 + duz_dz**2 + 2.0 * (s_xy**2 + s_xz**2 + s_yz**2)
    o_sq = 2.0 * (o_xy**2 + o_xz**2 + o_yz**2)
    q_crit = np.ascontiguousarray(0.5 * (o_sq - s_sq), dtype=np.float32)
    omega_x = np.ascontiguousarray(duz_dy - duy_dz, dtype=np.float32)

    halo = mask != 0
    for _ in range(2):
        cur = halo.copy()
        halo[1:, :, :] |= cur[:-1, :, :]
        halo[:-1, :, :] |= cur[1:, :, :]
        halo[:, 1:, :] |= cur[:, :-1, :]
        halo[:, :-1, :] |= cur[:, 1:, :]
        halo[:, :, 1:] |= cur[:, :, :-1]
        halo[:, :, :-1] |= cur[:, :, 1:]
    q_crit[halo] = 0.0

    nz, ny, nx = ux.shape
    x_cut = max(2, min(nx - 4, int(round(x_cut_start))))
    q_crit[:, :, :x_cut] = 0.0
    q_crit[:2, :, :] = q_crit[-2:, :, :] = 0.0
    q_crit[:, :3, :] = q_crit[:, -2:, :] = 0.0
    if 0 < sponge_trim < nx - x_cut:
        q_crit[:, :, -sponge_trim:] = 0.0
    return q_crit, omega_x


def _mesh_to_pv(
    pv: Any, mesh: TriangleMesh, scalar_name: str, values: NDArray[np.float32]
) -> Any:
    n_tris = mesh.n_triangles
    pts = np.ascontiguousarray(mesh.vertices.reshape(3 * n_tris, 3), dtype=np.float32)
    faces = np.empty((n_tris, 4), dtype=np.int32)
    faces[:, 0] = 3
    faces[:, 1:] = np.arange(3 * n_tris, dtype=np.int32).reshape(n_tris, 3)
    poly = pv.PolyData(pts, faces.ravel())
    poly.cell_data[scalar_name] = np.ascontiguousarray(values, dtype=np.float32)
    cleaned = poly.clean(tolerance=1e-5)
    smooth = cleaned.cell_data_to_point_data()
    return smooth.compute_normals(split_vertices=True, feature_angle=38.0, auto_orient_normals=True)


def _ffd_cage_lines(pv: Any, cp_grid: NDArray[np.float64]) -> Any:
    """Build PyVista PolyData wireframe edges connecting a (nx, ny, nz, 3) FFD lattice."""
    nx_c, ny_c, nz_c, _ = cp_grid.shape
    pts = cp_grid.reshape(-1, 3).astype(np.float32)

    def idx(i: int, j: int, k: int) -> int:
        return (i * ny_c + j) * nz_c + k

    segs: list[list[int]] = []
    for i in range(nx_c):
        for j in range(ny_c):
            for k in range(nz_c):
                a = idx(i, j, k)
                if i + 1 < nx_c:
                    segs.append([2, a, idx(i + 1, j, k)])
                if j + 1 < ny_c:
                    segs.append([2, a, idx(i, j + 1, k)])
                if k + 1 < nz_c:
                    segs.append([2, a, idx(i, j, k + 1)])
    return pv.PolyData(pts, lines=np.asarray(segs, dtype=np.int32).ravel())


def _add_road_and_camera(
    pl: Any, pv: Any, base_mesh: TriangleMesh, dims: tuple[int, int, int]
) -> None:
    _, ny, nz = dims
    x0, x1 = float(base_mesh.bounds_min[0]), float(base_mesh.bounds_max[0])
    body_len = x1 - x0
    zc = 0.5 * (nz - 1)
    road = pv.Plane(
        center=(x0 + 0.85 * body_len, 0.0, zc),
        direction=(0.0, 1.0, 0.0),
        i_size=2.5 * body_len,
        j_size=0.88 * nz,
        i_resolution=18,
        j_resolution=10,
    )
    pl.add_mesh(road, color="#0d1b2e", opacity=0.92, show_edges=True, edge_color="#1e3554")
    # Fixed rear-side 3/4 isometric camera framing nose, rear FFD cage, stilts, and full wake.
    focus = (x0 + 0.80 * body_len, 0.16 * ny, zc)
    pl.camera_position = [
        (focus[0] + 0.95 * body_len, focus[1] + 0.86 * body_len, zc + 1.62 * body_len),
        focus,
        (0.0, 1.0, 0.0),
    ]
    pl.camera.zoom(1.06)


def _render_flow_panel(
    pv: Any,
    *,
    case: dict[str, Any],
    base_mesh: TriangleMesh,
    cp_grid: NDArray[np.float64],
    q_level: float,
    wx_lim: float,
    cp_clim: tuple[float, float],
    window_size: tuple[int, int],
    title: str,
    show_bars: bool,
) -> NDArray[np.uint8]:
    from matplotlib.colors import LinearSegmentedColormap

    nx, ny, nz = case["dims"]
    pl = pv.Plotter(off_screen=True, window_size=window_size)
    pl.set_background("#08101e", top="#162640")
    pl.enable_anti_aliasing("msaa")
    _add_road_and_camera(pl, pv, base_mesh, case["dims"])

    body_pv = _mesh_to_pv(pv, case["body_mesh"], "Cp", case["body_cp"])
    sbar = {
        "title": "Surface Cp",
        "color": "#e2e8f0",
        "title_font_size": 10,
        "label_font_size": 9,
        "vertical": False,
        "position_x": 0.04,
        "position_y": 0.03,
        "width": 0.36,
        "height": 0.05,
        "n_labels": 2,
        "fmt": "%+.1f",
    }
    pl.add_mesh(
        body_pv,
        scalars="Cp",
        cmap="coolwarm",
        clim=cp_clim,
        smooth_shading=True,
        specular=0.45,
        specular_power=26,
        show_scalar_bar=show_bars,
        scalar_bar_args=sbar,
    )
    if case.get("stilts_mesh") is not None:
        stilts_pv = _mesh_to_pv(pv, case["stilts_mesh"], "Cp", case["stilts_cp"])
        pl.add_mesh(
            stilts_pv, scalars="Cp", cmap="coolwarm", clim=cp_clim, smooth_shading=True,
            show_scalar_bar=False,
        )

    # Subtle translucent FFD lattice wireframe showing the active rear control volume.
    pl.add_mesh(_ffd_cage_lines(pv, cp_grid), color="#38bdf8", line_width=1.6, opacity=0.65)

    vortex_cmap = LinearSegmentedColormap.from_list(
        "vortex_ca", ["#00d4ff", "#7dd3fc", "#f8fafc", "#fcd34d", "#ff9f1c"]
    )
    vol = pv.ImageData(dimensions=(nx, ny, nz), origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0))
    vol["Q"] = case["q_crit"].ravel()
    vol["omega_x"] = (case["omega_x"] * np.float32(case["wx_scale"])).ravel()
    vbar = {
        "title": "Wake Q (omega_x*)",
        "color": "#e2e8f0",
        "title_font_size": 10,
        "label_font_size": 9,
        "vertical": False,
        "position_x": 0.58,
        "position_y": 0.03,
        "width": 0.38,
        "height": 0.05,
        "n_labels": 2,
        "fmt": "%+.1f",
    }
    for idx, (mult, opa) in enumerate(((0.55, 0.22), (1.0, 0.78))):
        surf = vol.contour(isosurfaces=[q_level * mult], scalars="Q")
        if surf.n_points > 0:
            surf = surf.smooth_taubin(n_iter=10, pass_band=0.15)
            pl.add_mesh(
                surf,
                scalars="omega_x",
                cmap=vortex_cmap,
                clim=[-wx_lim, wx_lim],
                opacity=opa,
                smooth_shading=True,
                specular=0.35,
                show_scalar_bar=(show_bars and idx == 1),
                scalar_bar_args=vbar,
            )

    pl.add_text(title, position="upper_left", font_size=9, color="#f8fafc", shadow=False)
    img = np.asarray(pl.screenshot(return_img=True), dtype=np.uint8)
    pl.close()
    return np.ascontiguousarray(img[:, :, :3])


def _render_morph_panel(
    pv: Any,
    *,
    base_mesh: TriangleMesh,
    deformed_mesh: TriangleMesh,
    stilts_mesh: TriangleMesh | None,
    disp_pct: NDArray[np.float32],
    cp_grid: NDArray[np.float64],
    cp_base: NDArray[np.float64],
    dims: tuple[int, int, int],
    disp_max: float,
    window_size: tuple[int, int],
    title: str,
) -> NDArray[np.uint8]:
    pl = pv.Plotter(off_screen=True, window_size=window_size)
    pl.set_background("#08101e", top="#162640")
    pl.enable_anti_aliasing("msaa")
    _add_road_and_camera(pl, pv, base_mesh, dims)

    # Translucent ghost baseline silhouette highlights exactly where material tapered/lifted.
    ghost = _mesh_to_pv(pv, base_mesh, "z", np.zeros(base_mesh.n_triangles, dtype=np.float32))
    pl.add_mesh(ghost, color="#94a3b8", opacity=0.18, smooth_shading=True, show_scalar_bar=False)

    def_pv = _mesh_to_pv(pv, deformed_mesh, "disp", disp_pct)
    dbar = {
        "title": "Surface Morph  ds / L (%)",
        "color": "#e2e8f0",
        "title_font_size": 10,
        "label_font_size": 9,
        "vertical": False,
        "position_x": 0.24,
        "position_y": 0.03,
        "width": 0.52,
        "height": 0.05,
        "n_labels": 2,
        "fmt": "%.1f",
    }
    pl.add_mesh(
        def_pv,
        scalars="disp",
        cmap="inferno",
        clim=(0.0, max(disp_max, 0.5)),
        smooth_shading=True,
        specular=0.40,
        show_scalar_bar=True,
        scalar_bar_args=dbar,
    )
    if stilts_mesh is not None:
        st_pv = _mesh_to_pv(
            pv, stilts_mesh, "z", np.zeros(stilts_mesh.n_triangles, dtype=np.float32)
        )
        pl.add_mesh(st_pv, color="#64748b", smooth_shading=True, show_scalar_bar=False)

    # Render deformed FFD lattice cage + anchored (cyan) vs active displaced (gold) control nodes.
    pl.add_mesh(_ffd_cage_lines(pv, cp_grid), color="#38bdf8", line_width=2.1, opacity=0.88)
    moved = np.linalg.norm(cp_grid - cp_base, axis=-1) > 1e-6
    pts_fixed = cp_grid[~moved].reshape(-1, 3)
    pts_moved = cp_grid[moved].reshape(-1, 3)
    if pts_fixed.size:
        pl.add_points(
            pts_fixed.astype(np.float32),
            color="#38bdf8",
            point_size=9,
            render_points_as_spheres=True,
        )
    if pts_moved.size:
        pl.add_points(
            pts_moved.astype(np.float32),
            color="#facc15",
            point_size=12,
            render_points_as_spheres=True,
        )

    pl.add_text(title, position="upper_left", font_size=9, color="#f8fafc", shadow=False)
    img = np.asarray(pl.screenshot(return_img=True), dtype=np.uint8)
    pl.close()
    return np.ascontiguousarray(img[:, :, :3])


def _render_telemetry_row(
    width_px: int,
    height_px: int,
    ablation: dict[str, Any],
    history: dict[str, Any],
    cold_results: dict[str, dict[str, Any]],
    meta_subtitle: str,
) -> NDArray[np.uint8]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    dpi = 100
    fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#0b1324")
    canvas = FigureCanvasAgg(fig)
    ax1, ax2, ax3 = fig.subplots(1, 3, gridspec_kw={"wspace": 0.28})

    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#0f1a30")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.grid(color="#334155", alpha=0.45, linewidth=0.6)

    # Panel 1: 1D FFD sub-grid smoothness ablation (Bouzidi 2nd-order vs. Staircase).
    shifts = np.asarray(ablation["disp_cells"], dtype=np.float64)
    cd_stair = np.asarray(ablation["cd_staircase"], dtype=np.float64)
    cd_bouz = np.asarray(ablation["cd_bouzidi"], dtype=np.float64)
    ax1.plot(shifts, cd_stair, "s--", color="#fb7185", lw=1.8, ms=4.5, label="Staircase (Half-Way)")
    ax1.plot(shifts, cd_bouz, "o-", color="#38bdf8", lw=2.2, ms=4.5, label="Bouzidi (2nd-Order)")
    ratio = float(ablation.get("smoothness_ratio", 1.0))
    ax1.set_title(
        f"1D FFD Sub-Grid Smoothness ({ratio:.1f}x smoother)", color="#f8fafc", fontsize=9.5
    )
    ax1.set_xlabel("Rear Control Displacement (cells)", color="#e2e8f0", fontsize=8.8)
    ax1.set_ylabel("Drag Coefficient Cd", color="#e2e8f0", fontsize=8.8)
    leg1 = ax1.legend(loc="best", fontsize=7.8, facecolor="#0b1324", edgecolor="#334155")
    for t in leg1.get_texts():
        t.set_color("#f1f5f9")

    # Panel 2: CEM vs Random Search convergence curve (best-so-far objective reward).
    base_rew = float(history.get("baseline_reward", history["cem_best_reward"][0]))
    ax2.axhline(base_rew, color="#94a3b8", ls=":", lw=1.3, label=f"Baseline ({base_rew:.3f})")
    ax2.plot(
        history["random_evals"],
        history["random_best_reward"],
        "--",
        color="#f97316",
        lw=2.0,
        label="Random Search (best)",
    )
    ax2.plot(
        history["cem_evals"],
        history["cem_best_reward"],
        "-",
        color="#22c55e",
        lw=2.3,
        label="CEM FFD-RL (best)",
    )
    if "cem_elite_reward" in history:
        ax2.plot(
            history["cem_iter_evals"],
            history["cem_elite_reward"],
            "o:",
            color="#38bdf8",
            lw=1.6,
            ms=4.2,
            label="CEM elite mean",
        )
    all_r = list(history["random_best_reward"]) + list(history["cem_best_reward"]) + [base_rew]
    r_lo, r_hi = min(all_r), max(all_r)
    r_pad = max(0.03, 0.25 * (r_hi - r_lo))
    ax2.set_ylim(r_lo - r_pad, r_hi + 0.65 * r_pad)
    n_dim = int(history.get("n_params", 10))
    ax2.set_title(f"{n_dim}D C1-FFD Optimization Convergence", color="#f8fafc", fontsize=9.5)
    ax2.set_xlabel("CFD Evaluations (VRAM Snapshot Hot-Start)", color="#e2e8f0", fontsize=8.8)
    ax2.set_ylabel("Objective Reward  J(z)", color="#e2e8f0", fontsize=8.8)
    leg2 = ax2.legend(loc="lower right", fontsize=7.5, facecolor="#0b1324", edgecolor="#334155")
    for t in leg2.get_texts():
        t.set_color("#f1f5f9")

    # Panel 3: Independent cold-start 6-DoF & volume comparison.
    labels = ["Baseline", "Random", "CEM Opt"]
    keys = ["baseline", "random", "cem"]
    x = np.arange(len(labels))
    w = 0.24
    cds = [cold_results[k]["cd"] for k in keys]
    cls = [cold_results[k]["cl"] for k in keys]
    cms = [abs(cold_results[k]["cmz"]) for k in keys]
    vols = [100.0 * cold_results[k]["volume_ratio"] for k in keys]
    ax3.bar(x - w, cds, w, color="#38bdf8", label="Cd (drag)")
    ax3.bar(x, cls, w, color="#fb7185", label="Cl (lift)")
    ax3.bar(x + w, cms, w, color="#facc15", label="|Cmz| (pitch)")
    y_top = max(max(cds), max(abs(v) for v in cls), 0.5) * 1.85
    y_bot = min(0.0, min(cls) * 1.25)
    ax3.set_ylim(y_bot, y_top)
    for i, (cd_v, cl_v, vol_v) in enumerate(zip(cds, cls, vols, strict=True)):
        ax3.text(
            i,
            max(cd_v, cl_v, 0.0) + 0.03 * (y_top - y_bot),
            f"Cd={cd_v:.3f}\nCl={cl_v:+.2f}\nV={vol_v:.1f}%",
            ha="center",
            va="bottom",
            color="#f8fafc",
            fontsize=7.4,
            fontweight="bold",
        )
    ax3.axhline(0.0, color="#64748b", lw=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.set_title("Cold-Start Steady Verification (6-DoF + Vol)", color="#f8fafc", fontsize=9.5)
    ax3.set_ylabel("Coefficient Value", color="#e2e8f0", fontsize=8.8)
    leg3 = ax3.legend(
        loc="upper right", ncol=3, fontsize=7.0, facecolor="#0b1324", edgecolor="#334155"
    )
    for t in leg3.get_texts():
        t.set_color("#f1f5f9")

    fig.text(0.5, 0.02, meta_subtitle, ha="center", va="bottom", color="#94a3b8", fontsize=8.2)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.22, wspace=0.26)
    canvas.draw()
    return np.ascontiguousarray(np.asarray(canvas.buffer_rgba())[:, :, :3], dtype=np.uint8)


def _try_import_pyvista(use_pyvista: bool) -> Any | None:
    if not use_pyvista:
        return None
    try:
        import pyvista as pv

        return pv
    except ImportError:
        return None


def export_ffd_summary_figure(
    *,
    base_case: dict[str, Any],
    opt_case: dict[str, Any],
    cp_base: NDArray[np.float64],
    cp_opt: NDArray[np.float64],
    ablation: dict[str, Any],
    history: dict[str, Any],
    cold_results: dict[str, dict[str, Any]],
    meta_subtitle: str,
    out_path: Path,
    use_pyvista: bool = True,
) -> Path:
    """Export 3-viewport PyVista comparison + 3-panel telemetry PNG (with render_3d fallback)."""
    from PIL import Image

    pv = _try_import_pyvista(use_pyvista)
    if pv is None:
        nx, ny, nz = base_case["dims"]
        top_rgb = render_3d_comparison_frame(
            (base_case["ux"], base_case["uy"], base_case["uz"], base_case["mask"]),
            (opt_case["ux"], opt_case["uy"], opt_case["uz"], opt_case["mask"]),
            z_index=nz // 2,
            y_index=max(2, min(ny - 2, int(round(base_case["ref_point"][1])))),
            x_wake=min(nx - 4, int(round(base_case["body_mesh"].bounds_max[0] + 0.2 * nx))),
            top_label=f"Baseline (Cd={base_case['cd']:.3f}, Cl={base_case['cl']:+.3f})",
            bottom_label=f"CEM FFD-Optimized (Cd={opt_case['cd']:.3f}, Cl={opt_case['cl']:+.3f})",
            dpi=100,
        )
        width_px = int(top_rgb.shape[1])
    else:
        pos_q = np.concatenate([c["q_crit"][c["q_crit"] > 0.0] for c in (base_case, opt_case)])
        q_level = max(float(np.percentile(pos_q, 97.6)), 1e-6) if pos_q.size else 1e-5
        wx_lim = max(
            float(np.percentile(np.abs(base_case["omega_x"] * base_case["wx_scale"]), 99.4)),
            float(np.percentile(np.abs(opt_case["omega_x"] * opt_case["wx_scale"]), 99.4)),
            0.5,
        )
        cp_clim = (-0.95, 0.95)
        vp = (520, 420)
        d_cd = 100.0 * (opt_case["cd"] - base_case["cd"]) / max(abs(base_case["cd"]), 1e-12)
        d_cl = 100.0 * (opt_case["cl"] - base_case["cl"]) / max(abs(base_case["cl"]), 1e-12)
        p1 = _render_flow_panel(
            pv,
            case=base_case,
            base_mesh=base_case["body_mesh"],
            cp_grid=cp_base,
            q_level=q_level,
            wx_lim=wx_lim,
            cp_clim=cp_clim,
            window_size=vp,
            title=(
                f"Baseline (25 deg Fastback)\n"
                f"Cd={base_case['cd']:.3f}, Cl={base_case['cl']:+.3f}"
            ),
            show_bars=True,
        )
        p2 = _render_flow_panel(
            pv,
            case=opt_case,
            base_mesh=base_case["body_mesh"],
            cp_grid=cp_opt,
            q_level=q_level,
            wx_lim=wx_lim,
            cp_clim=cp_clim,
            window_size=vp,
            title=(
                f"CEM FFD-Optimized (Bouzidi 2nd-Order)\n"
                f"Cd={opt_case['cd']:.3f} ({d_cd:+.1f}%), Cl={opt_case['cl']:+.3f} ({d_cl:+.1f}%)"
            ),
            show_bars=False,
        )
        disp_pct = (100.0 * opt_case["disp_mag"] / opt_case["ref_length"]).astype(np.float32)
        p3 = _render_morph_panel(
            pv,
            base_mesh=base_case["body_mesh"],
            deformed_mesh=opt_case["body_mesh"],
            stilts_mesh=opt_case.get("stilts_mesh"),
            disp_pct=disp_pct,
            cp_grid=cp_opt,
            cp_base=cp_base,
            dims=base_case["dims"],
            disp_max=float(np.max(disp_pct)) if disp_pct.size else 1.0,
            window_size=vp,
            title=(
                f"C1 FFD Morph & Control Cage\n"
                f"Max ds={float(np.max(disp_pct)):.1f}% L, "
                f"V/V0={100 * opt_case['volume_ratio']:.1f}%"
            ),
        )
        sep = np.full((vp[1], 2, 3), np.array([51, 65, 85], dtype=np.uint8), dtype=np.uint8)
        top_rgb = np.hstack([p1, sep, p2, sep, p3])
        width_px = int(top_rgb.shape[1])

    bot_rgb = _render_telemetry_row(width_px, 340, ablation, history, cold_results, meta_subtitle)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack([top_rgb, bot_rgb]), mode="RGB").save(out_path, optimize=True)
    return out_path


def _render_gif_banner(width_px: int, alpha: float, kf: dict[str, Any]) -> NDArray[np.uint8]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    dpi = 100
    fig = Figure(figsize=(width_px / dpi, 0.58), dpi=dpi, facecolor="#08101e")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.03, 0.18, 0.34, 0.28])
    ax.set_facecolor("#1e293b")
    ax.barh([0], [alpha], color="#38bdf8", height=1.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#475569")
    stage = (
        "Baseline" if alpha < 0.02 else ("CEM FFD-Optimized" if alpha > 0.98 else "FFD Morphing")
    )
    fig.text(
        0.03, 0.62, f"{stage}  ({100.0 * alpha:5.1f}%)", color="#f8fafc", fontsize=9.2,
        fontweight="bold", va="bottom",
    )
    metrics_txt = (
        f"Cd = {kf['cd']:.4f}   |   Cl = {kf['cl']:+.4f}   |   "
        f"Cmz = {kf['cmz']:+.4f}   |   V / V0 = {100.0 * kf['volume_ratio']:.1f}%"
    )
    fig.text(
        0.97, 0.48, metrics_txt, color="#e2e8f0", fontsize=9.5, fontweight="bold",
        ha="right", va="center",
    )
    canvas.draw()
    return np.ascontiguousarray(np.asarray(canvas.buffer_rgba())[:, :, :3], dtype=np.uint8)


def export_ffd_morph_gif(
    *,
    keyframes: list[dict[str, Any]],
    cp_base: NDArray[np.float64],
    out_path: Path,
    use_pyvista: bool = True,
) -> Path:
    """Export fixed 3/4-view morph GIF (<= 2 MB) across real CFD keyframes."""
    from PIL import Image

    pv = _try_import_pyvista(use_pyvista)
    base_kf, opt_kf = keyframes[0], keyframes[-1]
    frames: list[NDArray[np.uint8]] = []

    # Build smooth playback sequence: hold baseline -> morph forward -> hold optimized -> ease back.
    seq_idx = [0, 0, 0] + list(range(len(keyframes))) + [len(keyframes) - 1] * 5
    seq_idx += list(range(len(keyframes) - 2, 0, -1))

    if pv is None:
        nx, ny, nz = base_kf["dims"]
        yi = max(2, min(ny - 2, int(round(base_kf["ref_point"][1]))))
        xw = min(nx - 4, int(round(base_kf["body_mesh"].bounds_max[0] + 0.2 * nx)))
        for idx in seq_idx:
            kf = keyframes[idx]
            frames.append(
                render_3d_triview_frame(
                    kf["ux"], kf["uy"], kf["uz"], kf["mask"],
                    z_index=nz // 2, y_index=yi, x_wake=xw,
                    title=(
                        f"FFD Morph {100 * kf['alpha']:.0f}% | "
                        f"Cd={kf['cd']:.3f}, Cl={kf['cl']:+.3f}"
                    ),
                    dpi=80,
                )
            )
    else:
        pos_q = np.concatenate([c["q_crit"][c["q_crit"] > 0.0] for c in (base_kf, opt_kf)])
        q_level = max(float(np.percentile(pos_q, 97.6)), 1e-6) if pos_q.size else 1e-5
        wx_lim = max(
            float(np.percentile(np.abs(base_kf["omega_x"] * base_kf["wx_scale"]), 99.4)),
            float(np.percentile(np.abs(opt_kf["omega_x"] * opt_kf["wx_scale"]), 99.4)),
            0.5,
        )
        disp_max = max(float(np.max(100.0 * opt_kf["disp_mag"] / opt_kf["ref_length"])), 0.5)
        vp = (480, 380)
        sep = np.full((vp[1], 2, 3), np.array([51, 65, 85], dtype=np.uint8), dtype=np.uint8)

        rendered_unique: dict[int, NDArray[np.uint8]] = {}
        for k_idx, kf in enumerate(keyframes):
            left = _render_flow_panel(
                pv,
                case=kf,
                base_mesh=base_kf["body_mesh"],
                cp_grid=kf["cp_grid"],
                q_level=q_level,
                wx_lim=wx_lim,
                cp_clim=(-0.95, 0.95),
                window_size=vp,
                title="Surface Cp + Wake Q-Criterion (Bouzidi 2nd-Order)",
                show_bars=True,
            )
            disp_pct = (100.0 * kf["disp_mag"] / kf["ref_length"]).astype(np.float32)
            right = _render_morph_panel(
                pv,
                base_mesh=base_kf["body_mesh"],
                deformed_mesh=kf["body_mesh"],
                stilts_mesh=kf.get("stilts_mesh"),
                disp_pct=disp_pct,
                cp_grid=kf["cp_grid"],
                cp_base=cp_base,
                dims=kf["dims"],
                disp_max=disp_max,
                window_size=vp,
                title="C1 FFD Control Lattice & Surface Morph (ds/L)",
            )
            top = np.hstack([left, sep, right])
            bot = _render_gif_banner(int(top.shape[1]), float(kf["alpha"]), kf)
            rendered_unique[k_idx] = np.vstack([top, bot])
        frames = [rendered_unique[i] for i in seq_idx]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(f, mode="RGB").quantize(colors=192, method=Image.Quantize.MEDIANCUT)
        for f in frames
    ]
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=220,
        loop=0,
        optimize=True,
    )
    return out_path
