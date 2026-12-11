"""PyVista Q-criterion 3D comparison GIF exporter with render_3d fallback for Sphere3DAFCEnv."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import Sphere3DAFCEnv, render_3d_comparison_frame


def _moving_average(values: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    out = np.empty_like(values)
    for i in range(values.size):
        out[i] = float(np.mean(values[max(0, i - window + 1) : i + 1]))
    return out


def compute_q_and_omega_x(
    ux: NDArray[np.float32],
    uy: NDArray[np.float32],
    uz: NDArray[np.float32],
    center: tuple[float, float, float],
    radius: float,
    sponge_trim: int = 16,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute 3D Q-criterion and streamwise vorticity omega_x with a clean spherical halo."""
    # Array layout is (nz, ny, nx): axis 0 = z, axis 1 = y, axis 2 = x.
    dux_dz, dux_dy, dux_dx = np.gradient(ux)
    duy_dz, duy_dy, duy_dx = np.gradient(uy)
    duz_dz, duz_dy, duz_dx = np.gradient(uz)

    s_xy = 0.5 * (dux_dy + duy_dx)
    s_xz = 0.5 * (dux_dz + duz_dx)
    s_yz = 0.5 * (duy_dz + duz_dy)
    o_xy = 0.5 * (dux_dy - duy_dx)
    o_xz = 0.5 * (dux_dz - duz_dx)
    o_yz = 0.5 * (duy_dz - duz_dy)

    s_sq = dux_dx * dux_dx + duy_dy * duy_dy + duz_dz * duz_dz + 2.0 * (
        s_xy * s_xy + s_xz * s_xz + s_yz * s_yz
    )
    o_sq = 2.0 * (o_xy * o_xy + o_xz * o_xz + o_yz * o_yz)
    q_crit = (0.5 * (o_sq - s_sq)).astype(np.float32)
    omega_x = (duz_dy - duy_dz).astype(np.float32)

    # Smooth spherical halo + upstream cutoff keep the metallic CAD sphere spotless.
    nz, ny, nx = ux.shape
    cx, cy, cz = center
    zz = np.arange(nz, dtype=np.float32)[:, None, None] - np.float32(cz)
    yy = np.arange(ny, dtype=np.float32)[None, :, None] - np.float32(cy)
    xx = np.arange(nx, dtype=np.float32)[None, None, :] - np.float32(cx)
    r_clear = np.float32(radius + 3.8)
    halo = (xx * xx + yy * yy + zz * zz) <= (r_clear * r_clear)
    q_crit[halo] = 0.0
    x_cut = max(4, int(round(cx + 0.85 * radius)))
    q_crit[:, :, :x_cut] = 0.0
    q_crit[:2, :, :] = q_crit[-2:, :, :] = 0.0
    q_crit[:, :2, :] = q_crit[:, -2:, :] = 0.0
    if sponge_trim > 0 and sponge_trim < nx - x_cut:
        q_crit[:, :, -sponge_trim:] = 0.0
    return q_crit, omega_x


def _add_4nozzle_cones(
    pl: Any,
    pv: Any,
    center: tuple[float, float, float],
    radius: float,
    ay: float,
    az: float,
) -> None:
    cx, cy, cz = center
    blow_col, suck_col, idle_col = "#ff4d6d", "#00bbf9", "#94a3b8"
    nozzles = (
        ((cx, cy + radius + 1.2, cz), (0.0, 1.0, 0.0), ay),
        ((cx, cy - radius - 1.2, cz), (0.0, -1.0, 0.0), -ay),
        ((cx, cy, cz + radius + 1.2), (0.0, 0.0, 1.0), az),
        ((cx, cy, cz - radius - 1.2), (0.0, 0.0, -1.0), -az),
    )
    for pos, out_dir, val in nozzles:
        mag = min(abs(val), 1.0)
        if mag < 0.04:
            dot = pv.Sphere(radius=1.1, center=pos, theta_resolution=14, phi_resolution=14)
            pl.add_mesh(dot, color=idle_col, smooth_shading=True)
            continue
        blowing = val > 0.0
        col = blow_col if blowing else suck_col
        direction = out_dir if blowing else (-out_dir[0], -out_dir[1], -out_dir[2])
        height = 3.2 + 5.8 * mag
        shift = 0.5 * height
        cone_center = (
            pos[0] + out_dir[0] * shift,
            pos[1] + out_dir[1] * shift,
            pos[2] + out_dir[2] * shift,
        )
        cone = pv.Cone(
            center=cone_center, direction=direction, height=height, radius=1.9, resolution=18
        )
        pl.add_mesh(cone, color=col, smooth_shading=True, specular=0.5)


def _render_pyvista_viewport(
    pv: Any,
    q_crit: NDArray[np.float32],
    omega_x: NDArray[np.float32],
    dims: tuple[int, int, int],
    center: tuple[float, float, float],
    radius: float,
    q_level: float,
    wx_lim: float,
    window_size: tuple[int, int],
    title: str,
    jet_action: tuple[float, float] | None,
) -> NDArray[np.uint8]:
    nx, ny, nz = dims
    cx, cy, cz = center
    vol = pv.ImageData(dimensions=(nx, ny, nz), origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0))
    vol["Q"] = q_crit.ravel()
    vol["omega_x"] = omega_x.ravel()

    pl = pv.Plotter(off_screen=True, window_size=window_size)
    pl.set_background("#08101e", top="#162640")
    pl.enable_anti_aliasing("msaa")

    # Smooth metallic CAD sphere + subtle studio reference floor.
    sphere = pv.Sphere(radius=radius, center=center, theta_resolution=40, phi_resolution=40)
    pl.add_mesh(sphere, color="#dde6f0", smooth_shading=True, specular=0.78, specular_power=36)
    floor = pv.Plane(
        center=(0.52 * nx, 3.5, cz), direction=(0, 1, 0),
        i_size=0.88 * nx, j_size=0.82 * nz, i_resolution=16, j_resolution=10,
    )
    pl.add_mesh(floor, style="wireframe", color="#2d486e", opacity=0.22, line_width=0.7)

    # Outer translucent + inner crisp Q-criterion isosurfaces colored by streamwise omega_x.
    for mult, opacity in ((0.48, 0.24), (1.0, 0.84)):
        surf = vol.contour(isosurfaces=[q_level * mult], scalars="Q")
        if surf.n_points > 0:
            surf = surf.smooth_taubin(n_iter=14, pass_band=0.14)
            pl.add_mesh(
                surf, scalars="omega_x", cmap="RdBu_r", clim=[-wx_lim, wx_lim],
                opacity=opacity, smooth_shading=True, specular=0.42, show_scalar_bar=False,
            )

    if jet_action is not None:
        _add_4nozzle_cones(pl, pv, center, radius, jet_action[0], jet_action[1])

    # Fixed classic 45-degree isometric camera (never rotates) framing sphere + 5D hairpin wake.
    focus = (cx + 2.75 * (2.0 * radius), cy - 1.5, cz)
    pl.camera_position = [
        (focus[0] + 0.58 * nx, cy + 0.66 * ny, cz + 1.42 * nz),
        focus,
        (0.0, 1.0, 0.0),
    ]
    pl.camera.zoom(1.18)
    pl.add_text(title, position="upper_left", font_size=9, color="#f1f5f9", shadow=False)
    img = np.asarray(pl.screenshot(return_img=True), dtype=np.uint8)
    pl.close()
    return np.ascontiguousarray(img[:, :, :3])


def _render_telemetry_strip(
    width_px: int,
    height_px: int,
    step_i: int,
    cds_u_sm: NDArray[np.float64],
    cds_c_sm: NDArray[np.float64],
    ft_u: NDArray[np.float64],
    ft_c: NDArray[np.float64],
    act_mag: NDArray[np.float64],
) -> NDArray[np.uint8]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    dpi = 100
    fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#0b1324")
    canvas = FigureCanvasAgg(fig)
    ax_cd, ax_ft = fig.subplots(1, 2, gridspec_kw={"wspace": 0.28})
    steps_x = np.arange(1, cds_u_sm.size + 1)

    for ax in (ax_cd, ax_ft):
        ax.set_facecolor("#0f1a30")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=7.5)
        ax.grid(color="#334155", alpha=0.45, linewidth=0.6)

    cd_min = min(float(cds_u_sm.min()), float(cds_c_sm.min()))
    cd_max = max(float(cds_u_sm.max()), float(cds_c_sm.max()))
    cd_span = max(cd_max - cd_min, 0.06)
    ax_cd.plot(steps_x, cds_u_sm, "--", color="#94a3b8", lw=1.3, label="Uncontrolled")
    ax_cd.plot(steps_x[:step_i], cds_c_sm[:step_i], "-", color="#00d4ff", lw=1.9, label="3D AFC")
    ax_cd.fill_between(
        steps_x[:step_i], cds_c_sm[:step_i], cds_u_sm[:step_i],
        where=cds_c_sm[:step_i] < cds_u_sm[:step_i], color="#00d4ff", alpha=0.20,
    )
    ax_cd.scatter([step_i], [cds_c_sm[step_i - 1]], color="#00d4ff", s=24, zorder=5)
    ax_cd.set_xlim(1, cds_u_sm.size)
    ax_cd.set_ylim(cd_min - 0.30 * cd_span, cd_max + 0.16 * cd_span)
    ax_cd.set_xlabel("Control step", color="#e2e8f0", fontsize=8.0)
    ax_cd.set_ylabel("Cd (1-cycle avg)", color="#e2e8f0", fontsize=8.0)
    leg1 = ax_cd.legend(loc="lower left", fontsize=7.0, facecolor="#0b1324", edgecolor="#334155")
    for txt in leg1.get_texts():
        txt.set_color("#f1f5f9")

    ft_hi = max(float(ft_u.max()), float(ft_c.max()), 0.05) * 1.32
    ax_ft.plot(steps_x, ft_u, "--", color="#94a3b8", lw=1.2, label="|Cperp| unctrl")
    ax_ft.plot(steps_x[:step_i], ft_c[:step_i], "-", color="#ff4d6d", lw=1.8, label="|Cperp| AFC")
    ax_ft.plot(
        steps_x[:step_i], 0.32 * ft_hi * act_mag[:step_i], ":", color="#ffd166",
        lw=1.2, label="|a| (scaled)",
    )
    ax_ft.scatter([step_i], [ft_c[step_i - 1]], color="#ff4d6d", s=24, zorder=5)
    ax_ft.set_xlim(1, ft_u.size)
    ax_ft.set_ylim(0.0, ft_hi)
    ax_ft.set_xlabel("Control step", color="#e2e8f0", fontsize=8.0)
    ax_ft.set_ylabel("sqrt(Cl^2 + Cs^2)", color="#e2e8f0", fontsize=8.0)
    leg2 = ax_ft.legend(
        loc="upper right", fontsize=6.6, ncol=2, facecolor="#0b1324", edgecolor="#334155"
    )
    for txt in leg2.get_texts():
        txt.set_color("#f1f5f9")

    fig.subplots_adjust(left=0.10, right=0.97, top=0.92, bottom=0.25)
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)


def export_sphere3d_comparison_gif(
    env: Sphere3DAFCEnv,
    unc_roll: dict[str, Any],
    ctl_roll: dict[str, Any],
    gif_path: Path,
    *,
    fps: int = 8,
    use_pyvista: bool = True,
    colors: int = 96,
) -> Path:
    """Export ParaView-style PyVista 3D Q-criterion comparison GIF (fallback: render_3d slices)."""
    from PIL import Image

    unc_snaps, ctl_snaps = unc_roll["snaps"], ctl_roll["snaps"]
    n_frames = min(len(unc_snaps), len(ctl_snaps))
    pv = None
    if use_pyvista:
        try:
            import pyvista as _pv

            pv = _pv
        except ImportError:
            pv = None

    cds_u, cds_c = unc_roll["cds"], ctl_roll["cds"]
    ft_u = np.hypot(unc_roll["cls"], unc_roll["css"])
    ft_c = np.hypot(ctl_roll["cls"], ctl_roll["css"])
    act_mag = np.hypot(ctl_roll["ays"], ctl_roll["azs"])
    smooth_win = min(15, max(1, cds_u.size // 3))
    cds_u_sm = _moving_average(cds_u, smooth_win)
    cds_c_sm = _moving_average(cds_c, smooth_win)

    pil_frames: list[Image.Image] = []
    if pv is None:
        # Graceful slice fallback when PyVista is unavailable or disabled in smoke tests.
        for idx in range(n_frames):
            step_i, ux_u, uy_u, uz_u, _, _, _, _ = unc_snaps[idx]
            _, ux_c, uy_c, uz_c, _, _, _, _ = ctl_snaps[idx]
            frame = render_3d_comparison_frame(
                (ux_u, uy_u, uz_u, env.mask),
                (ux_c, uy_c, uz_c, env.mask),
                z_index=env._z_mid,
                y_index=env._y_mid,
                x_wake=env._x_wake,
                top_label=f"Uncontrolled 3D Sphere (Cd={cds_u_sm[step_i - 1]:.3f})",
                bottom_label=f"3D AFC (Cd={cds_c_sm[step_i - 1]:.3f})",
                dpi=85,
            )
            pil_frames.append(Image.fromarray(frame, mode="RGB").quantize(colors=colors))
    else:
        dims = (env._nx, env._ny, env._nz)
        center = (env._cx, env._cy, env._cz)
        radius = 0.5 * env._diameter
        q_unc_all, wx_unc_all = [], []
        q_ctl_all, wx_ctl_all = [], []
        for idx in range(n_frames):
            q_u, wx_u = compute_q_and_omega_x(*unc_snaps[idx][1:4], center, radius)
            q_c, wx_c = compute_q_and_omega_x(*ctl_snaps[idx][1:4], center, radius)
            q_unc_all.append(q_u)
            wx_unc_all.append(wx_u)
            q_ctl_all.append(q_c)
            wx_ctl_all.append(wx_c)

        pos_q = np.concatenate([q[q > 0.0] for q in q_unc_all[: min(5, n_frames)]])
        q_level = max(float(np.percentile(pos_q, 96.5)), 1e-6) if pos_q.size else 1e-5
        wx_lim = max(
            float(np.percentile(np.abs(wx_unc_all[0]), 99.5)), 1e-4
        )
        vp_w, vp_h = 640, 210

        for idx in range(n_frames):
            step_i = int(unc_snaps[idx][0])
            ay_c, az_c = float(ctl_snaps[idx][7][0]), float(ctl_snaps[idx][7][1])
            cd_ub, cd_cb = float(cds_u_sm[step_i - 1]), float(cds_c_sm[step_i - 1])
            top_img = _render_pyvista_viewport(
                pv, q_unc_all[idx], wx_unc_all[idx], dims, center, radius, q_level, wx_lim,
                (vp_w, vp_h),
                f"Uncontrolled 3D Sphere (Re=500, LES)  --  "
                f"Cd={cd_ub:.3f}, Cperp={ft_u[step_i - 1]:.3f}",
                None,
            )
            mid_img = _render_pyvista_viewport(
                pv, q_ctl_all[idx], wx_ctl_all[idx], dims, center, radius, q_level, wx_lim,
                (vp_w, vp_h),
                f"Closed-Loop 4-Jet 3D AFC  --  Cd={cd_cb:.3f}, Cperp={ft_c[step_i - 1]:.3f}, "
                f"a=({ay_c:+.2f},{az_c:+.2f})",
                (ay_c, az_c),
            )
            bot_img = _render_telemetry_strip(
                vp_w, 165, step_i, cds_u_sm, cds_c_sm, ft_u, ft_c, act_mag
            )
            stacked = np.vstack([top_img, mid_img, bot_img])
            pil_frames.append(Image.fromarray(stacked, mode="RGB").quantize(colors=128))

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(round(1000.0 / fps)))
    pil_frames[0].save(
        gif_path, save_all=True, append_images=pil_frames[1:],
        duration=duration_ms, loop=0, optimize=True,
    )
    return gif_path
