"""ParaView-style 3D perspective showcase of a finite-span wing and its wingtip vortices.

Requires the optional `[viz3d]` extra (`pip install -e ".[viz3d]"`). Runs a 128x64x64 3D D3Q19
simulation (CUDA recommended) and exports a fixed 45-deg isometric animated flow-tracer GIF.
"""

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    Wing3DParams,
    available_backends,
    create_solver,
    wing3d_mask,
)
from aero_rl.geometry_3d import DEFAULT_WING_THICKNESS, WING_CAMBER_POS

Track = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]


def build_cad_wing_mesh(
    pv: Any,
    params: Wing3DParams,
    grid: tuple[int, int, int, float, float],
    sweep_deg: float,
) -> Any:
    """Build a smooth closed CAD-style NACA 3D wing surface aligned with lattice coordinates."""
    nx, ny, nz, mean_chord, span = grid
    x_pivot = 0.26 * nx
    y_pivot = 0.5 * (ny - 1)
    z_center = 0.5 * (nz - 1)

    xc = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 36)))
    yt = 5.0 * DEFAULT_WING_THICKNESS * (
        0.2969 * np.sqrt(xc)
        - 0.1260 * xc
        - 0.3516 * xc**2
        + 0.2843 * xc**3
        - 0.1036 * xc**4
    )
    p = WING_CAMBER_POS
    if params.m == 0.0:
        yc = np.zeros_like(xc)
    else:
        front = (params.m / (p * p)) * (2.0 * p * xc - xc * xc)
        rear = (params.m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc * xc)
        yc = np.where(xc < p, front, rear)
    x_loop = np.concatenate([xc[::-1], xc[1:]])
    y_loop = np.concatenate([(yc + yt)[::-1], (yc - yt)[1:]])

    z_vals = np.linspace(z_center - 0.5 * span, z_center + 0.5 * span, 49)
    abs_dz = np.abs(z_vals - z_center)
    s = abs_dz / (0.5 * span)
    c_root = (2.0 * mean_chord) / (1.0 + params.taper_ratio)
    chord_z = c_root * (1.0 - (1.0 - params.taper_ratio) * s)
    x_qc_z = x_pivot + abs_dz * float(np.tan(np.deg2rad(sweep_deg)))
    alpha_z = np.deg2rad(params.alpha_deg + params.twist_deg * s)

    # Forward rotation from wing-local (lx, ly) to world (x, y); +alpha pitches LE up (+y).
    lx = (x_loop[None, :] - 0.25) * chord_z[:, None]
    ly = y_loop[None, :] * chord_z[:, None]
    cos_a = np.cos(alpha_z)[:, None]
    sin_a = np.sin(alpha_z)[:, None]
    xx = x_qc_z[:, None] + lx * cos_a + ly * sin_a
    yy = y_pivot - lx * sin_a + ly * cos_a
    zz = np.broadcast_to(z_vals[:, None], xx.shape)

    skin = pv.StructuredGrid(xx, yy, zz).extract_surface(algorithm="dataset_surface")
    caps = [
        pv.PolyData(
            np.column_stack([xx[e, :-1], yy[e, :-1], zz[e, :-1]]),
            faces=np.concatenate([[xx.shape[1] - 1], np.arange(xx.shape[1] - 1)]),
        ).triangulate()
        for e in (0, -1)
    ]
    return skin.merge(caps).clean().compute_normals(auto_orient_normals=True, feature_angle=45.0)


def compute_clean_omega_x(
    uy: NDArray[np.float32],
    uz: NDArray[np.float32],
    mask: NDArray[np.uint8],
    grid: tuple[int, int, int, float, float],
) -> NDArray[np.float32]:
    """Compute streamwise vorticity omega_x isolating primary trailing wingtip vortices cleanly."""
    nx, ny, nz, mean_chord, span = grid
    omega_x = (np.gradient(uz, axis=1) - np.gradient(uy, axis=0)).astype(np.float32)

    # 3-voxel dilated halo + inboard wing-chord mask keep the CAD wing skin spotless.
    halo = mask != 0
    for _ in range(3):
        cur = halo.copy()
        halo[1:, :, :] |= cur[:-1, :, :]
        halo[:-1, :, :] |= cur[1:, :, :]
        halo[:, 1:, :] |= cur[:, :-1, :]
        halo[:, :-1, :] |= cur[:, 1:, :]
        halo[:, :, 1:] |= cur[:, :, :-1]
        halo[:, :, :-1] |= cur[:, :, 1:]

    z_c = 0.5 * (nz - 1)
    z_arr = np.arange(nz, dtype=np.float64)
    inboard = np.abs(z_arr - z_c) < 0.47 * span
    over_wing = np.arange(nx, dtype=np.float64) < (0.26 * nx + 0.95 * mean_chord)
    omega_x[halo] = 0.0
    omega_x[inboard[:, None, None] & np.ones((1, ny, 1), dtype=bool) & over_wing] = 0.0

    # Keep only primary trailing vortex sign on each half-span (left: +Wx, right: -Wx).
    left = (z_arr < z_c)[:, None, None]
    omega_x = np.where(left, np.maximum(omega_x, 0.0), np.minimum(omega_x, 0.0))
    omega_x[:2, :, :] = omega_x[-2:, :, :] = 0.0
    omega_x[:, :2, :] = omega_x[:, -2:, :] = 0.0
    omega_x[:, :, :2] = omega_x[:, :, -2:] = 0.0
    return omega_x.astype(np.float32)


def _seed_streamlines(
    pv: Any,
    omega_x: NDArray[np.float32],
    grid: tuple[int, int, int, float, float],
) -> Any:
    nx, ny, nz, mean_chord, span = grid
    x_seed = int(round(0.26 * nx + 0.95 * mean_chord))
    y_pivot = 0.5 * (ny - 1)
    z_center = 0.5 * (nz - 1)
    seeds: list[tuple[float, float, float]] = []

    sl = omega_x[:, :, x_seed]
    half_z = nz // 2
    z_l, y_l = np.unravel_index(int(np.argmax(sl[:half_z])), sl[:half_z].shape)
    z_r, y_r = np.unravel_index(int(np.argmin(sl[half_z:])), sl[half_z:].shape)
    for y_c, z_c in ((float(y_l), float(z_l)), (float(y_r), float(z_r + half_z))):
        for rad, n_pts in ((2.0, 5), (4.5, 6)):
            for ang in np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False):
                seeds.append(
                    (
                        float(x_seed),
                        y_c + rad * float(np.sin(ang)),
                        z_c + rad * float(np.cos(ang)),
                    )
                )
    for z_pos in np.linspace(z_center - 0.30 * span, z_center + 0.30 * span, 7):
        seeds.append((0.26 * nx + 0.05 * mean_chord, y_pivot + 5.2, float(z_pos)))
    return pv.PolyData(np.asarray(seeds, dtype=np.float32))


def extract_streamline_tracks(
    pv: Any,
    vol: Any,
    omega_x: NDArray[np.float32],
    grid: tuple[int, int, int, float, float],
) -> tuple[Any, list[Track]]:
    """Integrate bidirectional 3D streamlines and compute physical travel-time tracks."""
    stream = vol.streamlines_from_source(
        _seed_streamlines(pv, omega_x, grid),
        vectors="velocity",
        integration_direction="both",
        max_length=128.0,
        initial_step_length=0.45,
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
        if cnt < 6:
            continue
        pts = pts_all[ids]
        spd = spd_all[ids]
        if pts[0, 0] > pts[-1, 0]:
            pts = pts[::-1]
            spd = spd[::-1]
        # Integrate physical advection time dt = ds / |u| so tracers speed up in fast flow.
        ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        mid_spd = np.maximum(0.5 * (spd[:-1] + spd[1:]), 0.25)
        t = np.concatenate([[0.0], np.cumsum(ds / mid_spd)])
        if t[-1] > 14.0:
            tracks.append((t, pts, spd))
    return stream, tracks


def build_tracer_frame(
    pv: Any,
    tracks: list[Track],
    phase: float,
    period: float = 38.0,
    tail_len: float = 13.5,
    n_seg: int = 12,
) -> tuple[Any, Any]:
    """Build tapered comet-tail streaks and glowing head beads at seamless loop phase in [0, 1)."""
    pts_list: list[NDArray[np.float64]] = []
    spd_list: list[NDArray[np.float64]] = []
    rad_list: list[NDArray[np.float64]] = []
    cells: list[NDArray[np.int64]] = []
    heads: list[NDArray[np.float64]] = []
    offset = 0
    taper_r = np.linspace(0.05, 0.32, n_seg)

    for idx, (t, pts, spd) in enumerate(tracks):
        t_first = ((phase + (idx * 0.37) % 1.0) % 1.0) * period
        for t_head in np.arange(t_first, t[-1] + tail_len, period):
            t0 = max(0.0, t_head - tail_len)
            t1 = min(t[-1], t_head)
            if t1 - t0 < 1.5:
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


def _run_steady_wing3d(
    backend: str,
    params: Wing3DParams,
    grid: tuple[int, int, int, float, float],
    u_inlet: float,
    reynolds: float,
    steps: int,
    sweep_deg: float,
) -> tuple[Any, ...]:
    nx, ny, nz, mean_chord, span = grid
    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        nu=(u_inlet * mean_chord) / reynolds,
        u_inlet=u_inlet,
        rho0=1.0,
        collision=CollisionModel.TRT,
        trt_magic=0.25,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    solver = create_solver(backend, cfg)
    mask, area = wing3d_mask(
        nx,
        ny,
        nz,
        mean_chord,
        span,
        0.26 * nx,
        0.5 * (ny - 1),
        params=params,
        sweep_deg=sweep_deg,
    )
    solver.set_obstacle_mask(mask)
    solver.reset()
    solver.step(steps)
    if solver.is_diverged():
        raise RuntimeError("3D showcase simulation diverged.")

    f = solver.compute_forces()
    q_inf = 0.5 * (u_inlet**2) * area
    cd = f.fx / q_inf
    cl = f.fy / q_inf
    cs = f.fz / q_inf
    metrics = {"cd": cd, "cl": cl, "cs": cs, "lift_to_drag": cl / max(cd, 1e-6)}
    return (
        solver.velocity_x().copy(),
        solver.velocity_y().copy(),
        solver.velocity_z().copy(),
        mask,
        metrics,
    )


def _add_static_scene(
    pv: Any,
    ux: NDArray[np.float32],
    uy: NDArray[np.float32],
    uz: NDArray[np.float32],
    mask: NDArray[np.uint8],
    params: Wing3DParams,
    grid: tuple[int, int, int, float, float],
    u_inlet: float,
    sweep_deg: float,
    window_size: tuple[int, int],
    subtitle: str,
) -> tuple[Any, list[Track]]:
    nx, ny, nz, mean_chord, _ = grid
    omega_x = compute_clean_omega_x(uy, uz, mask, grid)
    speed_norm = np.sqrt(ux * ux + uy * uy + uz * uz, dtype=np.float32) / np.float32(u_inlet)

    vol = pv.ImageData(dimensions=(nx, ny, nz), origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0))
    vol["velocity"] = np.column_stack([ux.ravel(), uy.ravel(), uz.ravel()])
    vol["speed"] = speed_norm.ravel()
    vol["omega_x"] = omega_x.ravel()
    stream, tracks = extract_streamline_tracks(pv, vol, omega_x, grid)

    pl = pv.Plotter(off_screen=True, window_size=window_size)
    pl.set_background("#080d1a", top="#182740")
    pl.enable_anti_aliasing("msaa")
    wing = build_cad_wing_mesh(pv, params, grid, sweep_deg)
    pl.add_mesh(wing, color="#e3eaf2", smooth_shading=True, specular=0.72, specular_power=32)

    x_wake = int(round(0.26 * nx + 0.55 * mean_chord))
    peak_wx = max(float(np.percentile(np.abs(omega_x[:, :, x_wake:]), 99.8)), 1e-4)
    vortex_layers = (
        (+0.30 * peak_wx, "#ff4d5a", 0.20),
        (-0.30 * peak_wx, "#3898ff", 0.20),
        (+0.58 * peak_wx, "#ff2a3c", 0.80),
        (-0.58 * peak_wx, "#1f7aff", 0.80),
    )
    for level, color, opacity in vortex_layers:
        surf = vol.contour(isosurfaces=[level], scalars="omega_x")
        if surf.n_points > 0:
            surf = surf.smooth_taubin(n_iter=18, pass_band=0.12)
            pl.add_mesh(surf, color=color, opacity=opacity, smooth_shading=True, specular=0.45)

    # Ultra-faint static guide rails reveal full 3D helical trajectories beneath moving comets.
    pl.add_mesh(stream.tube(radius=0.065, n_sides=6), color="#7cc6fe", opacity=0.14)
    floor = pv.Plane(
        center=(64.0, 4.0, 31.5),
        direction=(0, 1, 0),
        i_size=118.0,
        j_size=56.0,
        i_resolution=18,
        j_resolution=8,
    )
    pl.add_mesh(floor, style="wireframe", color="#2d4366", line_width=0.8, opacity=0.35)
    pl.add_axes(color="#dce5ef", line_width=2.0)
    pl.add_text(subtitle, position="upper_left", font_size=9.2, color="#e8eef6")
    return pl, tracks


def _capture_tracer_frames(
    pv: Any,
    pl: Any,
    tracks: list[Track],
    n_frames: int,
) -> list[NDArray[np.uint8]]:
    # Fixed classic 45-deg front-upper-right CAD/ParaView isometric camera (zero camera motion).
    focus = (62.0, 31.0, 31.5)
    az = np.deg2rad(46.0)
    el = np.deg2rad(28.0)
    rad = 126.0
    pl.camera.position = (
        float(focus[0] - rad * np.cos(el) * np.cos(az)),
        float(focus[1] + rad * np.sin(el)),
        float(focus[2] + rad * np.cos(el) * np.sin(az)),
    )
    pl.camera.focal_point = focus
    pl.camera.up = (0.0, 1.0, 0.0)

    frames: list[NDArray[np.uint8]] = []
    a_streaks = None
    a_heads = None
    for k in range(n_frames):
        if a_streaks is not None:
            pl.remove_actor(a_streaks, render=False)
            pl.remove_actor(a_heads, render=False)
        streaks, heads = build_tracer_frame(pv, tracks, phase=k / n_frames)
        a_streaks = pl.add_mesh(
            streaks,
            scalars="speed",
            cmap="plasma",
            clim=(0.05, 1.18),
            smooth_shading=True,
            opacity=0.95,
            show_scalar_bar=False,
            render=False,
        )
        a_heads = pl.add_mesh(
            heads,
            color="#fff3c4",
            render_points_as_spheres=True,
            point_size=4.8,
            opacity=0.95,
            render=False,
        )
        pl.render()
        img = pl.screenshot(return_img=True)[:, :, :3]
        frames.append(np.ascontiguousarray(img, dtype=np.uint8))
    return frames


def render_showcase(
    backend: str = "auto",
    out_path: str | Path = "docs/assets/wing3d_showcase_3d.gif",
    n_frames: int = 36,
    steps: int = 2400,
    reynolds: float = 100.0,
    sweep_deg: float = 0.0,
    params: Wing3DParams | None = None,
    debug_keyframes_dir: Path | None = None,
) -> Path:
    """Simulate a 128x64x64 3D wing and export a fixed-camera animated tracer GIF."""
    import pyvista as pv
    from PIL import Image

    pv.OFF_SCREEN = True
    t0 = time.perf_counter()
    if backend == "auto":
        resolved = "cuda" if "cuda" in available_backends() else "cpu"
    else:
        resolved = backend

    wing_p = (
        Wing3DParams(m=0.044, alpha_deg=14.6, twist_deg=6.1, taper_ratio=0.80)
        if params is None
        else params
    )
    grid = (128, 64, 64, 22.0, 34.0)
    ux, uy, uz, mask, m = _run_steady_wing3d(
        resolved, wing_p, grid, 0.06, reynolds, steps, sweep_deg
    )
    subtitle = (
        f"aero-rl  -  3D D3Q19 LBM (128x64x64, Re={reynolds:.0f}, Cl/Cd={m['lift_to_drag']:+.2f})\n"
        "Wingtip Vortices (Wx red/blue) & Animated Flow Tracers (U/U_inf)"
    )
    pl, tracks = _add_static_scene(
        pv, ux, uy, uz, mask, wing_p, grid, 0.06, sweep_deg, (760, 460), subtitle
    )
    frames = _capture_tracer_frames(pv, pl, tracks, n_frames)
    pl.close()

    if debug_keyframes_dir is not None:
        debug_keyframes_dir.mkdir(parents=True, exist_ok=True)
        for idx in (0, n_frames // 3, (2 * n_frames) // 3):
            Image.fromarray(frames[idx]).save(debug_keyframes_dir / f"flow_frame_{idx:02d}.png")

    gif_path = Path(out_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(f, mode="RGB").quantize(colors=224, method=Image.Quantize.MEDIANCUT)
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
    mb = gif_path.stat().st_size / (1024 * 1024)
    print(f"Saved {gif_path} ({mb:.2f} MB, {n_frames} frames) in {time.perf_counter() - t0:.1f}s")
    return gif_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render ParaView-style 3D wing tracer GIF.")
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=Path("docs/assets/wing3d_showcase_3d.gif"))
    parser.add_argument("--frames", type=int, default=36)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--reynolds", type=float, default=100.0)
    parser.add_argument("--sweep", type=float, default=0.0)
    parser.add_argument("--debug-keyframes-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    a = parse_args()
    render_showcase(
        backend=a.backend,
        out_path=a.out,
        n_frames=a.frames,
        steps=a.steps,
        reynolds=a.reynolds,
        sweep_deg=a.sweep,
        debug_keyframes_dir=a.debug_keyframes_dir,
    )
