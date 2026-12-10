"""ParaView-style 3D perspective showcase of a finite-span wing and its wingtip vortices.

Requires the optional `[viz3d]` extra (`pip install -e ".[viz3d]"`). Runs a 128x64x64 3D D3Q19
simulation (CUDA recommended) and exports a fixed 45-deg isometric animated flow-tracer GIF.
"""

import argparse
import sys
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _showcase_mesh import (  # noqa: E402
    Track,
    build_cad_wing_mesh,
    build_tracer_frame,
    compute_clean_omega_x,
    extract_streamline_tracks,
)


def _run_steady_wing3d(
    backend: str, params: Wing3DParams, grid: tuple[int, int, int, float, float],
    u_inlet: float, reynolds: float, steps: int, sweep_deg: float,
) -> tuple[Any, ...]:
    nx, ny, nz, mean_chord, span = grid
    cfg = SolverConfig(
        nx=nx, ny=ny, nz=nz, nu=(u_inlet * mean_chord) / reynolds, u_inlet=u_inlet, rho0=1.0,
        collision=CollisionModel.TRT, trt_magic=0.25, boundary=BoundaryCondition.ChannelFreeSlip,
    )
    solver = create_solver(backend, cfg)
    mask, area = wing3d_mask(
        nx, ny, nz, mean_chord, span, 0.26 * nx, 0.5 * (ny - 1), params=params, sweep_deg=sweep_deg,
    )
    solver.set_obstacle_mask(mask)
    solver.reset()
    solver.step(steps)
    if solver.is_diverged():
        raise RuntimeError("3D showcase simulation diverged.")
    f = solver.compute_forces()
    q_inf = 0.5 * (u_inlet**2) * area
    cd, cl, cs = f.fx / q_inf, f.fy / q_inf, f.fz / q_inf
    metrics = {"cd": cd, "cl": cl, "cs": cs, "lift_to_drag": cl / max(cd, 1e-6)}
    s = solver
    return s.velocity_x().copy(), s.velocity_y().copy(), s.velocity_z().copy(), mask, metrics


def _add_static_scene(
    pv: Any, ux: NDArray[np.float32], uy: NDArray[np.float32], uz: NDArray[np.float32],
    mask: NDArray[np.uint8], params: Wing3DParams, grid: tuple[int, int, int, float, float],
    u_inlet: float, sweep_deg: float, window_size: tuple[int, int], subtitle: str,
) -> tuple[Any, list[Track]]:
    nx, ny, nz, mean_chord, _ = grid
    omega_x = compute_clean_omega_x(uy, uz, mask, grid)
    speed_norm = np.sqrt(ux * ux + uy * uy + uz * uz, dtype=np.float32) / np.float32(u_inlet)

    vol = pv.ImageData(dimensions=(nx, ny, nz), origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0))
    vol["velocity"] = np.column_stack([ux.ravel(), uy.ravel(), uz.ravel()])
    vol["speed"], vol["omega_x"] = speed_norm.ravel(), omega_x.ravel()
    stream, tracks = extract_streamline_tracks(pv, vol, omega_x, grid)

    pl = pv.Plotter(off_screen=True, window_size=window_size)
    pl.set_background("#080d1a", top="#182740")
    pl.enable_anti_aliasing("msaa")
    wing = build_cad_wing_mesh(pv, params, grid, sweep_deg)
    pl.add_mesh(wing, color="#e3eaf2", smooth_shading=True, specular=0.72, specular_power=32)

    x_wake = int(round(0.26 * nx + 0.55 * mean_chord))
    peak_wx = max(float(np.percentile(np.abs(omega_x[:, :, x_wake:]), 99.8)), 1e-4)
    for level, color, opacity in (
        (+0.30 * peak_wx, "#ff4d5a", 0.20), (-0.30 * peak_wx, "#3898ff", 0.20),
        (+0.58 * peak_wx, "#ff2a3c", 0.80), (-0.58 * peak_wx, "#1f7aff", 0.80),
    ):
        surf = vol.contour(isosurfaces=[level], scalars="omega_x")
        if surf.n_points > 0:
            surf = surf.smooth_taubin(n_iter=18, pass_band=0.12)
            pl.add_mesh(surf, color=color, opacity=opacity, smooth_shading=True, specular=0.45)

    # Ultra-faint static guide rails reveal full 3D helical trajectories beneath moving comets.
    pl.add_mesh(stream.tube(radius=0.065, n_sides=6), color="#7cc6fe", opacity=0.14)
    floor = pv.Plane(center=(64.0, 4.0, 31.5), direction=(0, 1, 0),
                     i_size=118.0, j_size=56.0, i_resolution=18, j_resolution=8)
    pl.add_mesh(floor, style="wireframe", color="#2d4366", line_width=0.8, opacity=0.35)
    pl.add_axes(color="#dce5ef", line_width=2.0)
    pl.add_text(subtitle, position="upper_left", font_size=9.2, color="#e8eef6")
    return pl, tracks


def _capture_tracer_frames(
    pv: Any, pl: Any, tracks: list[Track], n_frames: int
) -> list[NDArray[np.uint8]]:
    # Fixed classic 45-deg front-upper-right CAD/ParaView isometric camera (zero camera motion).
    focus, az, el, rad = (62.0, 31.0, 31.5), np.deg2rad(46.0), np.deg2rad(28.0), 126.0
    pl.camera.position = (
        float(focus[0] - rad * np.cos(el) * np.cos(az)),
        float(focus[1] + rad * np.sin(el)),
        float(focus[2] + rad * np.cos(el) * np.sin(az)),
    )
    pl.camera.focal_point, pl.camera.up = focus, (0.0, 1.0, 0.0)

    frames: list[NDArray[np.uint8]] = []
    a_streaks, a_heads = None, None
    for k in range(n_frames):
        if a_streaks is not None:
            pl.remove_actor(a_streaks, render=False)
            pl.remove_actor(a_heads, render=False)
        streaks, heads = build_tracer_frame(pv, tracks, phase=k / n_frames)
        a_streaks = pl.add_mesh(
            streaks, scalars="speed", cmap="plasma", clim=(0.05, 1.18),
            smooth_shading=True, opacity=0.95, show_scalar_bar=False, render=False,
        )
        a_heads = pl.add_mesh(
            heads, color="#fff3c4", render_points_as_spheres=True,
            point_size=4.8, opacity=0.95, render=False,
        )
        pl.render()
        img = pl.screenshot(return_img=True)[:, :, :3]
        frames.append(np.ascontiguousarray(img, dtype=np.uint8))
    return frames


def render_showcase(
    backend: str = "auto", out_path: str | Path = "docs/assets/wing3d_showcase_3d.gif",
    n_frames: int = 36, steps: int = 2400, reynolds: float = 100.0, sweep_deg: float = 0.0,
    params: Wing3DParams | None = None, debug_keyframes_dir: Path | None = None,
) -> Path:
    """Simulate a 128x64x64 3D wing and export a fixed-camera animated tracer GIF."""
    import pyvista as pv
    from PIL import Image

    pv.OFF_SCREEN = True
    t0 = time.perf_counter()
    resolved = (
        ("cuda" if "cuda" in available_backends() else "cpu") if backend == "auto" else backend
    )
    wing_p = (
        Wing3DParams(m=0.044, alpha_deg=14.6, twist_deg=6.1, taper_ratio=0.80)
        if params is None else params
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
        gif_path, save_all=True, append_images=pil_frames[1:],
        duration=max(1, int(round(1000.0 / 15))), loop=0, optimize=True,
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
        backend=a.backend, out_path=a.out, n_frames=a.frames, steps=a.steps,
        reynolds=a.reynolds, sweep_deg=a.sweep, debug_keyframes_dir=a.debug_keyframes_dir,
    )
