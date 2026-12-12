"""PyVista surface-Cp + Q-criterion 3D comparison figure exporter for Ahmed Body wind tunnel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import TriangleMesh, render_3d_comparison_frame


def compute_wake_q_and_omega_x(
    ux: NDArray[np.float32],
    uy: NDArray[np.float32],
    uz: NDArray[np.float32],
    mask: NDArray[np.uint8],
    x_nose: float,
    x_slant_start: float,
    sponge_trim: int = 24,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute 3D Q-criterion and streamwise vorticity omega_x isolating slant/wake vortices."""
    # Array layout is (nz, ny, nx): axis 0 = z, axis 1 = y, axis 2 = x.
    dux_dz, dux_dy, dux_dx = np.gradient(ux)
    duy_dz, duy_dy, duy_dx = np.gradient(uy)
    duz_dz, duz_dy, duz_dx = np.gradient(uz)

    s_xy, s_xz, s_yz = 0.5 * (dux_dy + duy_dx), 0.5 * (dux_dz + duz_dx), 0.5 * (duy_dz + duz_dy)
    o_xy, o_xz, o_yz = 0.5 * (dux_dy - duy_dx), 0.5 * (dux_dz - duz_dx), 0.5 * (duy_dz - duz_dy)
    s_sq = dux_dx**2 + duy_dy**2 + duz_dz**2 + 2.0 * (s_xy**2 + s_xz**2 + s_yz**2)
    o_sq = 2.0 * (o_xy**2 + o_xz**2 + o_yz**2)
    q_crit = np.ascontiguousarray(0.5 * (o_sq - s_sq), dtype=np.float32)
    omega_x = np.ascontiguousarray(duz_dy - duy_dz, dtype=np.float32)

    # Dilate solid mask by 2 cells so near-wall stair-step noise never occludes the CAD skin.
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

    # Keep vortices from rear slant start downstream while hiding nose/inlet/road-edge noise.
    nz, ny, nx = ux.shape
    x_cut = max(int(round(x_nose)), int(round(x_slant_start)))
    q_crit[:, :, :x_cut] = 0.0
    q_crit[:2, :, :] = q_crit[-2:, :, :] = 0.0
    q_crit[:, :3, :] = q_crit[:, -2:, :] = 0.0
    if sponge_trim > 0 and sponge_trim < nx - x_cut:
        q_crit[:, :, -sponge_trim:] = 0.0
    return q_crit, omega_x


def _mesh_to_pyvista(pv: Any, mesh: TriangleMesh, cp: NDArray[np.float32]) -> Any:
    n_tris = mesh.n_triangles
    pts = np.ascontiguousarray(mesh.vertices.reshape(3 * n_tris, 3), dtype=np.float32)
    faces = np.empty((n_tris, 4), dtype=np.int32)
    faces[:, 0] = 3
    faces[:, 1:] = np.arange(3 * n_tris, dtype=np.int32).reshape(n_tris, 3)
    poly = pv.PolyData(pts, faces.ravel())
    poly.cell_data["Cp"] = np.ascontiguousarray(cp, dtype=np.float32)
    # Weld coincident STL vertices and average Cp cleanly while keeping sharp slant/base creases.
    cleaned = poly.clean(tolerance=1e-5)
    smooth = cleaned.cell_data_to_point_data()
    return smooth.compute_normals(split_vertices=True, feature_angle=35.0, auto_orient_normals=True)


def _render_pyvista_panel(
    pv: Any,
    case: dict[str, Any],
    q_level: float,
    wx_lim: float,
    cp_clim: tuple[float, float],
    window_size: tuple[int, int],
    show_bars: bool,
) -> NDArray[np.uint8]:
    from matplotlib.colors import LinearSegmentedColormap

    nx, ny, nz = case["dims"]
    body_mesh: TriangleMesh = case["body_mesh"]
    stilts_mesh: TriangleMesh = case["stilts_mesh"]
    q_crit: NDArray[np.float32] = case["q_crit"]
    omega_x: NDArray[np.float32] = case["omega_x"]

    pl = pv.Plotter(off_screen=True, window_size=window_size)
    pl.set_background("#08101e", top="#162640")
    pl.enable_anti_aliasing("msaa")

    # Moving ground plane at y = 0 with subtle lane grid lines.
    x0, x1 = float(body_mesh.bounds_min[0]), float(body_mesh.bounds_max[0])
    body_len = x1 - x0
    zc = 0.5 * (nz - 1)
    road = pv.Plane(
        center=(x0 + 0.90 * body_len, 0.0, zc),
        direction=(0.0, 1.0, 0.0),
        i_size=2.6 * body_len,
        j_size=0.86 * nz,
        i_resolution=20,
        j_resolution=10,
    )
    pl.add_mesh(road, color="#0d1b2e", opacity=0.92, show_edges=True, edge_color="#233b5c")

    # Smooth CAD body + 4 stilts colored by sampled surface Cp (stagnation red / suction blue).
    body_pv = _mesh_to_pyvista(pv, body_mesh, case["body_cp"])
    stilts_pv = _mesh_to_pyvista(pv, stilts_mesh, case["stilts_cp"])
    sbar_args = {
        "title": "Surface Cp",
        "color": "#e2e8f0",
        "title_font_size": 11,
        "label_font_size": 9,
        "vertical": False,
        "position_x": 0.05,
        "position_y": 0.04,
        "width": 0.34,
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
        specular_power=28,
        show_scalar_bar=show_bars,
        scalar_bar_args=sbar_args,
    )
    pl.add_mesh(
        stilts_pv,
        scalars="Cp",
        cmap="coolwarm",
        clim=cp_clim,
        smooth_shading=True,
        specular=0.35,
        show_scalar_bar=False,
    )

    # Distinct cyan/amber vortex colormap so twin C-pillar +/-omega_x* tubes pop against Cp body.
    vortex_cmap = LinearSegmentedColormap.from_list(
        "vortex_ca", ["#00d4ff", "#7dd3fc", "#f8fafc", "#fcd34d", "#ff9f1c"]
    )
    vol = pv.ImageData(dimensions=(nx, ny, nz), origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0))
    vol["Q"] = q_crit.ravel()
    vol["omega_x"] = (omega_x * np.float32(case["wx_scale"])).ravel()

    vbar_args = {
        "title": "Wake Q  (omega_x*)",
        "color": "#e2e8f0",
        "title_font_size": 11,
        "label_font_size": 9,
        "vertical": False,
        "position_x": 0.61,
        "position_y": 0.04,
        "width": 0.34,
        "height": 0.05,
        "n_labels": 2,
        "fmt": "%+.1f",
    }
    for idx, (mult, opacity) in enumerate(((0.55, 0.24), (1.0, 0.78))):
        surf = vol.contour(isosurfaces=[q_level * mult], scalars="Q")
        if surf.n_points > 0:
            surf = surf.smooth_taubin(n_iter=12, pass_band=0.14)
            pl.add_mesh(
                surf,
                scalars="omega_x",
                cmap=vortex_cmap,
                clim=[-wx_lim, wx_lim],
                opacity=opacity,
                smooth_shading=True,
                specular=0.38,
                show_scalar_bar=(show_bars and idx == 1),
                scalar_bar_args=vbar_args,
            )

    # Fixed elevated side-rear isometric camera framing curved nose, slanted deck, stilts & wake.
    focus = (x0 + 0.72 * body_len, 0.16 * ny, zc)
    pl.camera_position = [
        (focus[0] + 0.85 * body_len, focus[1] + 0.92 * body_len, zc + 1.62 * body_len),
        focus,
        (0.0, 1.0, 0.0),
    ]
    pl.camera.zoom(1.18)

    phi = case["slant_deg"]
    tag = case["regime_label"]
    header = (
        f"Ahmed Body  phi = {phi:.0f} deg  ({tag})\n"
        f"Cd={case['cd']:.3f},  Cl={case['cl']:+.3f},  Cm={case['cm']:+.3f}   "
        f"[Body {case['body_drag_pct']:.1f}% / Stilts {case['stilts_drag_pct']:.1f}%]"
    )
    pl.add_text(header, position="upper_left", font_size=10, color="#f8fafc", shadow=False)
    img = np.asarray(pl.screenshot(return_img=True), dtype=np.uint8)
    pl.close()
    return np.ascontiguousarray(img[:, :, :3])


def _render_telemetry_strip(
    width_px: int,
    height_px: int,
    results: list[dict[str, Any]],
    meta_subtitle: str,
) -> NDArray[np.uint8]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    dpi = 100
    fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#0b1324")
    canvas = FigureCanvasAgg(fig)
    ax_pol, ax_bar = fig.subplots(1, 2, gridspec_kw={"wspace": 0.28})

    angles = np.array([r["slant_deg"] for r in results], dtype=np.float64)
    cds = np.array([r["cd"] for r in results], dtype=np.float64)
    cls = np.array([r["cl"] for r in results], dtype=np.float64)
    gammas = np.array([r.get("gamma_c", 0.0) for r in results], dtype=np.float64)
    slant_suction = np.array([-r.get("slant_cp", 0.0) for r in results], dtype=np.float64)
    cd_body = np.array([r["cd_body"] for r in results], dtype=np.float64)
    cd_stilts = np.array([r["cd_stilts"] for r in results], dtype=np.float64)

    for ax in (ax_pol, ax_bar):
        ax.set_facecolor("#0f1a30")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9.0)
        ax.grid(color="#334155", alpha=0.45, linewidth=0.6)

    # Left: Slant transition across phi (Lift Cl, Slant Suction -Cp, and C-pillar circulation).
    l1 = ax_pol.plot(angles, cls, "o-", color="#ff6b6b", lw=2.3, ms=6.5, label="Lift  Cl")
    l2 = ax_pol.plot(
        angles, slant_suction, "s--", color="#00d4ff", lw=2.0, ms=5.8, label="Slant Suction  -Cp"
    )
    for a, v in zip(angles, cls, strict=True):
        ax_pol.annotate(
            f"{v:+.3f}", (a, v), textcoords="offset points", xytext=(0, 7),
            ha="center", color="#fecdd3", fontsize=8.2, fontweight="bold",
        )
    ax_pol.set_xticks(angles)
    ax_pol.set_xticklabels([f"{a:.0f}°" for a in angles])
    ax_pol.set_xlabel("Rear Slant Angle  phi", color="#e2e8f0", fontsize=9.5)
    ax_pol.set_ylabel("Cl  /  -Cp (slant)", color="#e2e8f0", fontsize=9.5)
    ax_pol.set_title(
        "Rear-Slant Transition: Lift, Slant Suction & C-Pillar Vortex",
        color="#f8fafc",
        fontsize=10.0,
    )
    y_lo = min(float(cls.min()), float(slant_suction.min())) - 0.14
    y_hi = max(float(cls.max()), float(slant_suction.max())) + 0.16
    ax_pol.set_ylim(y_lo, y_hi)

    ax_r = ax_pol.twinx()
    ax_r.spines["right"].set_color("#ffd166")
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["bottom"].set_visible(False)
    ax_r.tick_params(colors="#fde68a", labelsize=8.8)
    l3 = ax_r.plot(
        angles, gammas, "^:", color="#ffd166", lw=2.1, ms=6.2, label="C-Pillar Circulation  Gamma_C"
    )
    g_span = max(float(gammas.max() - gammas.min()), 0.05)
    ax_r.set_ylim(float(gammas.min()) - 0.45 * g_span, float(gammas.max()) + 0.55 * g_span)
    ax_r.set_ylabel("C-Pillar Circulation  Gamma_C", color="#fde68a", fontsize=9.2)

    lines = l1 + l2 + l3
    leg1 = ax_pol.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="lower left",
        ncol=2,
        fontsize=7.6,
        facecolor="#0b1324",
        edgecolor="#334155",
    )
    for t in leg1.get_texts():
        t.set_color("#f1f5f9")

    # Right: Stacked multi-part uint8 drag breakdown (Body id=1 vs. 4 Stilts id=2).
    x_pos = np.arange(angles.size)
    width = 0.50
    ax_bar.bar(
        x_pos, cd_body, width, color="#38bdf8", edgecolor="#08101e", label="Main Body (mask id=1)"
    )
    ax_bar.bar(
        x_pos,
        cd_stilts,
        width,
        bottom=cd_body,
        color="#f97316",
        edgecolor="#08101e",
        label="4 Stilts (mask id=2)",
    )
    stilt_pcts = [r["stilts_drag_pct"] for r in results]
    for i, (tot, pct_s) in enumerate(zip(cds, stilt_pcts, strict=True)):
        ax_bar.text(
            i,
            tot + 0.025,
            f"Cd={tot:.3f}\n({pct_s:.1f}% stilts)",
            ha="center",
            va="bottom",
            color="#f8fafc",
            fontsize=8.2,
            fontweight="bold",
        )
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels([f"{a:.0f}°" for a in angles])
    ax_bar.set_xlabel("Rear Slant Angle  phi", color="#e2e8f0", fontsize=9.5)
    ax_bar.set_ylabel("Drag Coefficient  Cd", color="#e2e8f0", fontsize=9.5)
    ax_bar.set_title(
        "Multi-Part Drag Decomposition (compute_body_wrenches)",
        color="#f8fafc",
        fontsize=10.0,
    )
    ax_bar.set_ylim(0.0, float(cds.max()) * 1.42)
    leg2 = ax_bar.legend(
        loc="upper center", ncol=2, fontsize=8.2, facecolor="#0b1324", edgecolor="#334155"
    )
    for t in leg2.get_texts():
        t.set_color("#f1f5f9")

    fig.text(0.5, 0.02, meta_subtitle, ha="center", va="bottom", color="#94a3b8", fontsize=8.3)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.87, bottom=0.22, wspace=0.34)
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)


def export_ahmed_comparison_figure(
    results: list[dict[str, Any]],
    hero_cases: tuple[dict[str, Any], dict[str, Any]],
    out_path: Path,
    *,
    meta_subtitle: str,
    use_pyvista: bool = True,
) -> Path:
    """Export side-by-side 25-deg vs 35-deg PyVista Cp+Q figure with 6-DoF telemetry strip."""
    from PIL import Image

    pv = None
    if use_pyvista:
        try:
            import pyvista as _pv

            pv = _pv
        except ImportError:
            pv = None

    case_a, case_b = hero_cases
    if pv is None:
        nx, ny, nz = case_a["dims"]
        top_rgb = render_3d_comparison_frame(
            (case_a["ux"], case_a["uy"], case_a["uz"], case_a["mask"]),
            (case_b["ux"], case_b["uy"], case_b["uz"], case_b["mask"]),
            z_index=nz // 2,
            y_index=max(2, min(ny - 2, int(round(case_a["ref_point"][1])))),
            x_wake=min(nx - 4, int(round(case_a["body_mesh"].bounds_max[0] + 0.25 * nx))),
            top_label=f"Ahmed {case_a['slant_deg']:.0f} deg (Cd={case_a['cd']:.3f})",
            bottom_label=f"Ahmed {case_b['slant_deg']:.0f} deg (Cd={case_b['cd']:.3f})",
            dpi=100,
        )
        width_px = int(top_rgb.shape[1])
    else:
        pos_q = np.concatenate([c["q_crit"][c["q_crit"] > 0.0] for c in (case_a, case_b)])
        q_level = max(float(np.percentile(pos_q, 97.5)), 1e-6) if pos_q.size else 1e-5
        wx_lim = max(
            float(np.percentile(np.abs(case_a["omega_x"] * case_a["wx_scale"]), 99.4)),
            float(np.percentile(np.abs(case_b["omega_x"] * case_b["wx_scale"]), 99.4)),
            0.5,
        )
        cp_clim = (-0.95, 0.95)
        vp_size = (680, 470)
        left_img = _render_pyvista_panel(
            pv, case_a, q_level, wx_lim, cp_clim, vp_size, show_bars=True
        )
        right_img = _render_pyvista_panel(
            pv, case_b, q_level, wx_lim, cp_clim, vp_size, show_bars=False
        )
        # Thin 2px divider between the two 3D viewports.
        sep = np.full((vp_size[1], 2, 3), np.array([51, 65, 85], dtype=np.uint8), dtype=np.uint8)
        top_rgb = np.hstack([left_img, sep, right_img])
        width_px = int(top_rgb.shape[1])

    bot_rgb = _render_telemetry_strip(width_px, 340, results, meta_subtitle)
    final_rgb = np.vstack([top_rgb, bot_rgb])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(final_rgb, mode="RGB").save(out_path, optimize=True)
    return out_path
