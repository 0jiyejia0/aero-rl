"""Pure geometry, vortex-masking, and animated comet-tracer helpers for 3D showcase rendering."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import Wing3DParams
from aero_rl.geometry_3d import DEFAULT_WING_THICKNESS, WING_CAMBER_POS

Track = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]


def build_cad_wing_mesh(
    pv: Any, params: Wing3DParams, grid: tuple[int, int, int, float, float], sweep_deg: float,
) -> Any:
    """Build a smooth closed CAD-style NACA 3D wing surface aligned with lattice coordinates."""
    nx, ny, nz, mean_chord, span = grid
    x_pivot, y_pivot, z_center = 0.26 * nx, 0.5 * (ny - 1), 0.5 * (nz - 1)
    xc = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 36)))
    yt = 5.0 * DEFAULT_WING_THICKNESS * (
        0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1036 * xc**4
    )
    p = WING_CAMBER_POS
    yc = np.zeros_like(xc) if params.m == 0.0 else np.where(
        xc < p,
        (params.m / (p * p)) * (2.0 * p * xc - xc * xc),
        (params.m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc * xc),
    )
    x_loop = np.concatenate([xc[::-1], xc[1:]])
    y_loop = np.concatenate([(yc + yt)[::-1], (yc - yt)[1:]])

    z_vals = np.linspace(z_center - 0.5 * span, z_center + 0.5 * span, 49)
    abs_dz = np.abs(z_vals - z_center)
    s = abs_dz / (0.5 * span)
    c_root = (2.0 * mean_chord) / (1.0 + params.taper_ratio)
    chord_z = c_root * (1.0 - (1.0 - params.taper_ratio) * s)
    x_qc_z = x_pivot + abs_dz * float(np.tan(np.deg2rad(sweep_deg)))
    alpha_z = np.deg2rad(params.alpha_deg + params.twist_deg * s)

    lx, ly = (x_loop[None, :] - 0.25) * chord_z[:, None], y_loop[None, :] * chord_z[:, None]
    cos_a, sin_a = np.cos(alpha_z)[:, None], np.sin(alpha_z)[:, None]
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
    uy: NDArray[np.float32], uz: NDArray[np.float32],
    mask: NDArray[np.uint8], grid: tuple[int, int, int, float, float],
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
    pv: Any, omega_x: NDArray[np.float32], grid: tuple[int, int, int, float, float]
) -> Any:
    nx, ny, nz, mean_chord, span = grid
    x_seed = int(round(0.26 * nx + 0.95 * mean_chord))
    y_pivot, z_center = 0.5 * (ny - 1), 0.5 * (nz - 1)
    seeds: list[tuple[float, float, float]] = []

    sl, half_z = omega_x[:, :, x_seed], nz // 2
    z_l, y_l = np.unravel_index(int(np.argmax(sl[:half_z])), sl[:half_z].shape)
    z_r, y_r = np.unravel_index(int(np.argmin(sl[half_z:])), sl[half_z:].shape)
    for y_c, z_c in ((float(y_l), float(z_l)), (float(y_r), float(z_r + half_z))):
        for rad, n_pts in ((2.0, 5), (4.5, 6)):
            for ang in np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False):
                seeds.append((
                    float(x_seed), y_c + rad * float(np.sin(ang)), z_c + rad * float(np.cos(ang)),
                ))
    for z_pos in np.linspace(z_center - 0.30 * span, z_center + 0.30 * span, 7):
        seeds.append((0.26 * nx + 0.05 * mean_chord, y_pivot + 5.2, float(z_pos)))
    return pv.PolyData(np.asarray(seeds, dtype=np.float32))


def extract_streamline_tracks(
    pv: Any, vol: Any, omega_x: NDArray[np.float32], grid: tuple[int, int, int, float, float],
) -> tuple[Any, list[Track]]:
    """Integrate bidirectional 3D streamlines and compute physical travel-time tracks."""
    stream = vol.streamlines_from_source(
        _seed_streamlines(pv, omega_x, grid), vectors="velocity",
        integration_direction="both", max_length=128.0, initial_step_length=0.45, step_unit="cl",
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
        pts, spd = pts_all[ids], spd_all[ids]
        if pts[0, 0] > pts[-1, 0]:
            pts, spd = pts[::-1], spd[::-1]
        ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        t = np.concatenate([[0.0], np.cumsum(ds / np.maximum(0.5 * (spd[:-1] + spd[1:]), 0.25))])
        if t[-1] > 14.0:
            tracks.append((t, pts, spd))
    return stream, tracks


def build_tracer_frame(
    pv: Any, tracks: list[Track], phase: float,
    period: float = 38.0, tail_len: float = 13.5, n_seg: int = 12,
) -> tuple[Any, Any]:
    """Build tapered comet-tail streaks and glowing head beads at seamless loop phase in [0, 1)."""
    pts_list, spd_list, rad_list, cells, heads = [], [], [], [], []
    offset = 0
    taper_r = np.linspace(0.05, 0.32, n_seg)

    for idx, (t, pts, spd) in enumerate(tracks):
        t_first = ((phase + (idx * 0.37) % 1.0) % 1.0) * period
        for t_head in np.arange(t_first, t[-1] + tail_len, period):
            t0, t1 = max(0.0, t_head - tail_len), min(t[-1], t_head)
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
    return poly.tube(scalars="radius", absolute=True, n_sides=8), pv.PolyData(
        np.asarray(heads, dtype=np.float32)
    )
