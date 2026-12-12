"""Blockbuster 3D PyVista visualization (and render_3d fallback) for external STL wind tunnels.

Imports ``pyvista``, ``matplotlib``, and ``PIL`` lazily inside rendering functions so importing
this module or ``aero_rl`` never pulls in heavy visualization dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import TriangleMesh

Track = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]


def save_mask_diagnostic(mask: NDArray[np.uint8], out_path: Path) -> Path:
    """Save 3 orthographic projections of a 3D uint8 obstacle mask to verify orientation/holes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    solid = mask != 0
    nz, ny, nx = solid.shape
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=130, facecolor="#0c1322")
    views = (
        (solid.any(axis=0), f"Side Silhouette XY (nx={nx}, ny={ny})", "x (flow ->)", "y (up)"),
        (solid.any(axis=1), f"Top Silhouette XZ (nx={nx}, nz={nz})", "x (flow ->)", "z (span)"),
        (solid.any(axis=2).T, f"Front Silhouette YZ (nz={nz}, ny={ny})", "z (span)", "y (up)"),
    )
    for ax, (img, title, xl, yl) in zip(axes, views, strict=True):
        ax.set_facecolor("#101b30")
        ax.imshow(img, origin="lower", cmap="GnBu", aspect="equal", interpolation="nearest")
        ax.set_title(title, color="#e8eef6", fontsize=9.5)
        ax.set_xlabel(xl, color="#9fb3c8", fontsize=8.5)
        ax.set_ylabel(yl, color="#9fb3c8", fontsize=8.5)
        ax.tick_params(colors="#8ba2bd", labelsize=7.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _compute_wake_q(
    ux: NDArray[np.float32],
    uy: NDArray[np.float32],
    uz: NDArray[np.float32],
    mask: NDArray[np.uint8],
    x_start: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute Q-criterion and streamwise vorticity omega_x strictly in the downstream wake."""
    dux_dz, dux_dy, dux_dx = np.gradient(ux)
    duy_dz, duy_dy, duy_dx = np.gradient(uy)
    duz_dz, duz_dy, duz_dx = np.gradient(uz)

    omega_x = (duz_dy - duy_dz).astype(np.float32)
    s_sq = (
        dux_dx**2
        + duy_dy**2
        + duz_dz**2
        + 0.5 * ((dux_dy + duy_dx) ** 2 + (dux_dz + duz_dx) ** 2 + (duy_dz + duz_dy) ** 2)
    )
    o_sq = 0.5 * ((dux_dy - duy_dx) ** 2 + (dux_dz - duz_dx) ** 2 + (duy_dz - duz_dy) ** 2)
    q = (0.5 * (o_sq - s_sq)).astype(np.float32)

    # Dilate solid mask by 2 cells and keep vortices downstream of the rear wing to keep car clean.
    halo = mask != 0
    for _ in range(2):
        cur = halo.copy()
        halo[1:, :, :] |= cur[:-1, :, :]
        halo[:-1, :, :] |= cur[1:, :, :]
        halo[:, 1:, :] |= cur[:, :-1, :]
        halo[:, :-1, :] |= cur[:, 1:, :]
        halo[:, :, 1:] |= cur[:, :, :-1]
        halo[:, :, :-1] |= cur[:, :, 1:]
    q[halo] = 0.0
    q[:, :, : max(0, x_start)] = 0.0
    q[:2, :, :] = q[-2:, :, :] = 0.0
    q[:, :2, :] = q[:, -2:, :] = 0.0
    q[:, :, -4:] = 0.0
    return q, omega_x


def _build_pv_surface(pv: Any, mesh: TriangleMesh, cp: NDArray[np.float32]) -> Any:
    """Convert TriangleMesh + face Cp into a smooth-shaded PyVista PolyData with point Cp."""
    n = mesh.n_triangles
    pts = np.ascontiguousarray(mesh.vertices.reshape(n * 3, 3), dtype=np.float32)
    faces = np.empty((n, 4), dtype=np.int64)
    faces[:, 0] = 3
    faces[:, 1:] = np.arange(n * 3, dtype=np.int64).reshape(n, 3)
    poly = pv.PolyData(pts, faces.ravel())
    poly.cell_data["Cp"] = np.ascontiguousarray(cp, dtype=np.float32)
    # Merge shared vertices within sub-millivoxel tolerance for smooth specular shading & Cp.
    poly = poly.clean(point_merging=True, tolerance=1e-5)
    poly = poly.cell_data_to_point_data(pass_cell_data=False)
    return poly.compute_normals(
        point_normals=True,
        cell_normals=False,
        auto_orient_normals=False,
        split_vertices=True,
        feature_angle=45.0,
    )


def _seed_car_streamlines(
    pv: Any, bmin: NDArray[np.float64], bmax: NDArray[np.float64], nx: int, ny: int, nz: int
) -> Any:
    """Build an aerodynamic multi-layer streamline rake hugging the vehicle envelope."""
    x_seed = max(4.0, float(bmin[0]) - 8.0)
    height = float(bmax[1] - bmin[1])
    half_w = 0.5 * float(bmax[2] - bmin[2])
    zc = 0.5 * float(bmin[2] + bmax[2])
    seeds: list[tuple[float, float, float]] = []

    # Centerline vertical column sweeps over nose, Halo, airbox, and rear wing upwash.
    for fy in (0.12, 0.24, 0.38, 0.54, 0.72):
        y = min(ny - 4.0, max(2.2, float(bmin[1]) + fy * height))
        for fz in (-0.10, 0.0, 0.10):
            seeds.append((x_seed, y, zc + fz * half_w))

    # Lateral wing/sidepod/wheel-arch rake captures front-wing outwash and twin wake vortices.
    for fy, z_fracs in (
        (0.14, (-0.82, -0.54, -0.28, 0.28, 0.54, 0.82)),
        (0.32, (-0.86, -0.58, -0.32, 0.32, 0.58, 0.86)),
        (0.54, (-0.64, -0.34, 0.34, 0.64)),
    ):
        y = min(ny - 4.0, max(2.2, float(bmin[1]) + fy * height))
        for fz in z_fracs:
            z = float(np.clip(zc + fz * half_w, 3.0, nz - 4.0))
            seeds.append((x_seed, y, z))

    return pv.PolyData(np.asarray(seeds, dtype=np.float32))


def _extract_tracks(
    pv: Any,
    vol: Any,
    bmin: NDArray[np.float64],
    bmax: NDArray[np.float64],
    nx: int,
    ny: int,
    nz: int,
) -> tuple[Any, list[Track]]:
    """Integrate 3D streamlines and convert arclength to physical advection time."""
    stream = vol.streamlines_from_source(
        _seed_car_streamlines(pv, bmin, bmax, nx, ny, nz),
        vectors="velocity",
        integration_direction="forward",
        max_length=float(nx) * 1.15,
        initial_step_length=0.5,
        step_unit="cl",
    )
    pts_all = np.asarray(stream.points, dtype=np.float64)
    spd_all = np.asarray(stream["speed"], dtype=np.float64)
    lines = np.asarray(stream.lines, dtype=np.int64)
    tracks: list[Track] = []
    pos = 0
    while pos < lines.size:
        cnt = int(lines[pos])
        ids = lines[pos + 1 : pos + 1 + cnt]
        pos += 1 + cnt
        if cnt < 10:
            continue
        pts, spd = pts_all[ids], spd_all[ids]
        ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        mid_spd = np.maximum(0.5 * (spd[:-1] + spd[1:]), 0.22)
        t = np.concatenate([[0.0], np.cumsum(ds / mid_spd)])
        if t[-1] > 28.0:
            tracks.append((t, pts, spd))
    return stream, tracks


def _build_tracer_frame(
    pv: Any,
    tracks: list[Track],
    phase: float,
    period: float = 54.0,
    tail_len: float = 20.0,
    n_seg: int = 14,
) -> tuple[Any, Any]:
    """Generate tapered speed-colored comet streaks and bright head beads at loop phase."""
    pts_list: list[NDArray[np.float64]] = []
    spd_list: list[NDArray[np.float64]] = []
    rad_list: list[NDArray[np.float64]] = []
    cells: list[NDArray[np.int64]] = []
    heads: list[NDArray[np.float64]] = []
    offset = 0
    taper_r = np.linspace(0.08, 0.36, n_seg)

    for idx, (t, pts, spd) in enumerate(tracks):
        t_first = ((phase + (idx * 0.37) % 1.0) % 1.0) * period
        for t_head in np.arange(t_first, t[-1] + tail_len, period):
            t0, t1 = max(0.0, t_head - tail_len), min(t[-1], t_head)
            if t1 - t0 < 2.5:
                continue
            ts = np.linspace(t0, t1, n_seg)
            xyz = np.column_stack([np.interp(ts, t, pts[:, c]) for c in range(3)])
            pts_list.append(xyz)
            spd_list.append(np.interp(ts, t, spd))
            rad_list.append(taper_r)
            cells.append(np.concatenate([[n_seg], np.arange(offset, offset + n_seg)]))
            offset += n_seg
            if 0.0 <= t_head <= t[-1]:
                heads.append(xyz[-1])

    poly = pv.PolyData(np.vstack(pts_list), lines=np.concatenate(cells))
    poly["speed"] = np.concatenate(spd_list).astype(np.float32)
    poly["radius"] = np.concatenate(rad_list).astype(np.float32)
    tubes = poly.tube(scalars="radius", absolute=True, n_sides=8)
    head_cloud = pv.PolyData(np.asarray(heads, dtype=np.float32))
    return tubes, head_cloud


def _setup_hero_camera(pl: Any, bmin: NDArray[np.float64], bmax: NDArray[np.float64]) -> None:
    """Place a fixed wide-screen front-upper-right 3/4 hero camera framing car + wake."""
    car_len = float(bmax[0] - bmin[0])
    car_h = float(bmax[1] - bmin[1])
    focus = (
        float(bmin[0] + 0.58 * car_len),
        float(bmin[1] + 0.32 * car_h),
        float(0.5 * (bmin[2] + bmax[2])),
    )
    az = np.deg2rad(36.0)
    el = np.deg2rad(22.5)
    rad = 1.62 * car_len
    pl.camera.position = (
        float(focus[0] - rad * np.cos(el) * np.cos(az)),
        float(focus[1] + rad * np.sin(el)),
        float(focus[2] + rad * np.cos(el) * np.sin(az)),
    )
    pl.camera.focal_point = focus
    pl.camera.up = (0.0, 1.0, 0.0)
    pl.camera.view_angle = 29.0


def _flow_cmap() -> Any:
    """High-contrast cyan-aqua-gold velocity colormap that never clashes with red/blue Cp."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "aero_flow", ["#1e40af", "#06b6d4", "#5eead4", "#fde047", "#ffffff"]
    )


def _build_static_plotter(
    pv: Any,
    mesh: TriangleMesh,
    cp: NDArray[np.float32],
    fields: tuple[NDArray[np.float32], ...],
    mask: NDArray[np.uint8],
    u_inlet: float,
    header_text: str,
    window_size: tuple[int, int],
) -> tuple[Any, list[Track]]:
    _, ux, uy, uz = fields
    nz, ny, nx = ux.shape
    bmin, bmax = mesh.bounds_min, mesh.bounds_max
    car_len = float(bmax[0] - bmin[0])
    speed_norm = np.sqrt(ux * ux + uy * uy + uz * uz, dtype=np.float32) / np.float32(u_inlet)

    vol = pv.ImageData(dimensions=(nx, ny, nz), origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0))
    vol["velocity"] = np.column_stack([ux.ravel(), uy.ravel(), uz.ravel()])
    vol["speed"] = speed_norm.ravel()
    q_wake, wx = _compute_wake_q(ux, uy, uz, mask, x_start=int(round(bmax[0] - 0.06 * car_len)))
    vol["q_wake"] = q_wake.ravel()
    vol["wx_norm"] = (wx * np.float32(car_len / u_inlet)).ravel()

    stream, tracks = _extract_tracks(pv, vol, bmin, bmax, nx, ny, nz)
    car_pv = _build_pv_surface(pv, mesh, cp)

    pl = pv.Plotter(off_screen=True, window_size=window_size)
    pl.set_background("#060b16", top="#162642")
    pl.enable_anti_aliasing("msaa")

    # Smooth CAD car surface colored by surface Cp (auto-scaled symmetric contrast).
    cp_lim = float(np.clip(np.percentile(np.abs(cp), 98.5), 0.45, 1.05))
    flow_cmap = _flow_cmap()
    pl.add_mesh(
        car_pv,
        scalars="Cp",
        cmap="RdBu_r",
        clim=(-cp_lim, cp_lim),
        smooth_shading=True,
        specular=0.62,
        specular_power=28,
        ambient=0.20,
        scalar_bar_args={
            "title": "Surface Cp",
            "title_font_size": 12,
            "label_font_size": 10,
            "color": "#e8eef6",
            "n_labels": 2,
            "fmt": "%+.2f",
            "position_x": 0.03,
            "position_y": 0.045,
            "width": 0.22,
            "height": 0.045,
        },
    )

    # Subtle wake-only Q-criterion vortices strictly behind the rear wing (never occludes car).
    q_pos = q_wake[q_wake > 0.0]
    if q_pos.size > 100:
        q_lvl = float(np.percentile(q_pos, 95.2))
        if q_lvl > 1e-8:
            iso = vol.contour(isosurfaces=[q_lvl], scalars="q_wake")
            if iso.n_points > 0:
                iso = iso.smooth_taubin(n_iter=14, pass_band=0.14)
                wx_lim = max(float(np.percentile(np.abs(iso["wx_norm"]), 95)), 0.5)
                pl.add_mesh(
                    iso,
                    scalars="wx_norm",
                    cmap="RdBu_r",
                    clim=(-wx_lim, wx_lim),
                    opacity=0.28,
                    smooth_shading=True,
                    show_scalar_bar=False,
                )

    # Translucent studio rolling road + fine wireframe reference grid at y = 0.
    road_c = (float(bmin[0] + 0.62 * car_len), -0.05, float(0.5 * (bmin[2] + bmax[2])))
    road_solid = pv.Plane(
        center=(road_c[0], -0.15, road_c[2]),
        direction=(0, 1, 0),
        i_size=float(nx) * 0.92,
        j_size=float(nz) * 0.95,
    )
    pl.add_mesh(road_solid, color="#0a1222", opacity=0.82, lighting=False)
    road_grid = pv.Plane(
        center=road_c,
        direction=(0, 1, 0),
        i_size=float(nx) * 0.92,
        j_size=float(nz) * 0.95,
        i_resolution=24,
        j_resolution=10,
    )
    pl.add_mesh(road_grid, style="wireframe", color="#2a4368", line_width=0.85, opacity=0.45)

    # Faint continuous guide ribbons reveal full 3D aerodynamic trajectories beneath bright comets.
    if stream.n_points > 0:
        pl.add_mesh(
            stream.tube(radius=0.085, n_sides=6),
            scalars="speed",
            cmap=flow_cmap,
            clim=(0.20, 1.32),
            opacity=0.22,
            smooth_shading=True,
            show_scalar_bar=False,
        )

    pl.add_text(header_text, position="upper_left", font_size=10.5, color="#eef3f9")
    _setup_hero_camera(pl, bmin, bmax)
    return pl, tracks


def _render_fallback_slices(
    fields: tuple[NDArray[np.float32], ...],
    mask: NDArray[np.uint8],
    title: str,
    png_path: Path,
) -> Path:
    """Matplotlib render_3d fallback when PyVista is disabled or unavailable."""
    from PIL import Image

    from aero_rl.render_3d import render_3d_triview_frame

    _, ux, uy, uz = fields
    frame = render_3d_triview_frame(ux, uy, uz, mask, title=title)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(png_path)
    return png_path


def render_stl_showcase(
    mesh: TriangleMesh,
    cp: NDArray[np.float32],
    fields: tuple[NDArray[np.float32], ...],
    mask: NDArray[np.uint8],
    *,
    u_inlet: float,
    header_text: str,
    png_path: Path | None = None,
    gif_path: Path | None = None,
    n_frames: int = 36,
    use_pyvista: bool = True,
    keyframes_dir: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Export high-res hero cover PNG and seamless animated 3D flow-tracer GIF."""
    if use_pyvista:
        try:
            import pyvista as pv
            from PIL import Image
        except ImportError:
            use_pyvista = False

    if not use_pyvista:
        saved_png = None
        if png_path is not None:
            saved_png = _render_fallback_slices(fields, mask, header_text, png_path)
        return saved_png, None

    pv.OFF_SCREEN = True
    flow_cmap = _flow_cmap()
    saved_png: Path | None = None
    saved_gif: Path | None = None

    if png_path is not None:
        pl_hi, tracks_hi = _build_static_plotter(
            pv, mesh, cp, fields, mask, u_inlet, header_text, (1088, 612)
        )
        if tracks_hi:
            streaks, heads = _build_tracer_frame(pv, tracks_hi, phase=0.25)
            pl_hi.add_mesh(
                streaks,
                scalars="speed",
                cmap=flow_cmap,
                clim=(0.20, 1.32),
                smooth_shading=True,
                opacity=0.95,
                scalar_bar_args={
                    "title": "Flow Speed U/U_inf",
                    "title_font_size": 12,
                    "label_font_size": 10,
                    "color": "#e8eef6",
                    "n_labels": 2,
                    "fmt": "%.1f",
                    "position_x": 0.75,
                    "position_y": 0.045,
                    "width": 0.22,
                    "height": 0.045,
                },
            )
            pl_hi.add_mesh(
                heads,
                color="#fffbeb",
                render_points_as_spheres=True,
                point_size=4.8,
                opacity=0.95,
            )
        png_path.parent.mkdir(parents=True, exist_ok=True)
        img_hi = pl_hi.screenshot(return_img=True)[:, :, :3]
        pl_hi.close()
        Image.fromarray(np.ascontiguousarray(img_hi, dtype=np.uint8)).save(
            png_path, optimize=True, compress_level=9
        )
        saved_png = png_path

    if gif_path is not None:
        pl, tracks = _build_static_plotter(
            pv, mesh, cp, fields, mask, u_inlet, header_text, (896, 504)
        )
        frames: list[NDArray[np.uint8]] = []
        a_streaks, a_heads = None, None
        for k in range(n_frames):
            if a_streaks is not None:
                pl.remove_actor(a_streaks, render=False)
                pl.remove_actor(a_heads, render=False)
            if tracks:
                streaks, heads = _build_tracer_frame(pv, tracks, phase=k / n_frames)
                a_streaks = pl.add_mesh(
                    streaks,
                    scalars="speed",
                    cmap=flow_cmap,
                    clim=(0.20, 1.32),
                    smooth_shading=True,
                    opacity=0.95,
                    show_scalar_bar=(k == 0),
                    scalar_bar_args={
                        "title": "Flow Speed U/U_inf",
                        "title_font_size": 11,
                        "label_font_size": 9,
                        "color": "#e8eef6",
                        "n_labels": 2,
                        "fmt": "%.1f",
                        "position_x": 0.74,
                        "position_y": 0.045,
                        "width": 0.22,
                        "height": 0.045,
                    },
                    render=False,
                )
                a_heads = pl.add_mesh(
                    heads,
                    color="#fffbeb",
                    render_points_as_spheres=True,
                    point_size=4.4,
                    opacity=0.95,
                    render=False,
                )
            pl.render()
            img = pl.screenshot(return_img=True)[:, :, :3]
            frames.append(np.ascontiguousarray(img, dtype=np.uint8))
        pl.close()

        if keyframes_dir is not None and frames:
            keyframes_dir.mkdir(parents=True, exist_ok=True)
            for idx in sorted({0, len(frames) // 2, len(frames) - 1}):
                Image.fromarray(frames[idx]).save(keyframes_dir / f"keyframe_{idx:02d}.png")

        gif_path.parent.mkdir(parents=True, exist_ok=True)
        pil_frames = [
            Image.fromarray(f, mode="RGB").quantize(colors=192, method=Image.Quantize.MEDIANCUT)
            for f in frames
        ]
        pil_frames[0].save(
            gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=max(1, int(round(1000.0 / 15))),
            loop=0,
            optimize=True,
        )
        saved_gif = gif_path

    return saved_png, saved_gif
