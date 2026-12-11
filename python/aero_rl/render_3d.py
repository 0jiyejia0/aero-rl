"""3D slice vorticity diagnostics and lazy-imported orthogonal tri-view rendering."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl.render import compute_vorticity


def _validate_3d_fields(
    fields: tuple[NDArray[np.floating], ...], mask: NDArray[np.uint8] | None
) -> tuple[int, int, int]:
    shape = fields[0].shape
    if len(shape) != 3 or any(f.shape != shape for f in fields[1:]):
        shapes = [f.shape for f in fields]
        raise ValueError(f"Expected matching 3D (nz, ny, nx) fields, got {shapes}.")
    if min(shape) < 2:
        raise ValueError(f"3D field dimensions must all be >= 2, got {shape}.")
    if mask is not None and mask.shape != shape:
        raise ValueError(f"Mask shape {mask.shape} does not match 3D field shape {shape}.")
    return int(shape[0]), int(shape[1]), int(shape[2])


def _resolve_index(idx: int | None, limit: int, axis_name: str) -> int:
    resolved = limit // 2 if idx is None else int(idx)
    if not (0 <= resolved < limit):
        raise ValueError(f"{axis_name} index {resolved} out of bounds for size {limit}.")
    return resolved


def compute_slice_vorticity_xy(
    ux: NDArray[np.floating],
    uy: NDArray[np.floating],
    mask: NDArray[np.uint8] | None = None,
    z_index: int | None = None,
) -> NDArray[np.float32]:
    """Compute spanwise vorticity omega_z = du_y/dx - du_x/dy on an XY slice (shape (ny, nx))."""
    nz, _, _ = _validate_3d_fields((ux, uy), mask)
    zi = _resolve_index(z_index, nz, "z")
    mask_xy = None if mask is None else mask[zi]
    return compute_vorticity(ux[zi], uy[zi], mask_xy)


def compute_slice_vorticity_yz(
    uy: NDArray[np.floating],
    uz: NDArray[np.floating],
    mask: NDArray[np.uint8] | None = None,
    x_index: int | None = None,
) -> NDArray[np.float32]:
    """Compute streamwise vorticity omega_x = du_z/dy - du_y/dz on a YZ slice (shape (nz, ny)).

    Operates directly on zero-copy 2D slices of (nz, ny, nx) views without copying the 3D volume.
    """
    nz, ny, nx = _validate_3d_fields((uy, uz), mask)
    xi = _resolve_index(x_index, nx, "x")
    uy_yz = uy[:, :, xi]
    uz_yz = uz[:, :, xi]

    duz_dy = np.empty((nz, ny), dtype=np.float32)
    duz_dy[:, 1:-1] = 0.5 * (uz_yz[:, 2:] - uz_yz[:, :-2])
    duz_dy[:, 0] = uz_yz[:, 1] - uz_yz[:, 0]
    duz_dy[:, -1] = uz_yz[:, -1] - uz_yz[:, -2]

    duy_dz = np.empty((nz, ny), dtype=np.float32)
    duy_dz[1:-1, :] = 0.5 * (uy_yz[2:, :] - uy_yz[:-2, :])
    duy_dz[0, :] = uy_yz[1, :] - uy_yz[0, :]
    duy_dz[-1, :] = uy_yz[-1, :] - uy_yz[-2, :]

    omega_x = duz_dy - duy_dz
    if mask is not None:
        omega_x[mask[:, :, xi] != 0] = 0.0
    return omega_x


def compute_slice_speed_xz(
    ux: NDArray[np.floating],
    uy: NDArray[np.floating],
    uz: NDArray[np.floating],
    mask: NDArray[np.uint8] | None = None,
    y_index: int | None = None,
) -> NDArray[np.float32]:
    """Compute 3D velocity magnitude |u| on an XZ top-down slice (shape (nz, nx))."""
    _, ny, _ = _validate_3d_fields((ux, uy, uz), mask)
    yi = _resolve_index(y_index, ny, "y")
    ux_xz = ux[:, yi, :]
    uy_xz = uy[:, yi, :]
    uz_xz = uz[:, yi, :]
    speed = np.sqrt(ux_xz * ux_xz + uy_xz * uy_xz + uz_xz * uz_xz, dtype=np.float32)
    if mask is not None:
        speed[mask[:, yi, :] != 0] = 0.0
    return speed


def _overlay_solid(ax: Any, mask_2d: NDArray[np.uint8]) -> None:
    if not mask_2d.any():
        return
    overlay = np.zeros((*mask_2d.shape, 4), dtype=np.float32)
    solid = mask_2d != 0
    overlay[solid] = (0.14, 0.14, 0.18, 1.0)
    ax.imshow(overlay, origin="lower", aspect="auto")
    if not solid.all():
        ax.contour(mask_2d, levels=[0.5], colors="#f2f2f2", linewidths=0.8, origin="lower")


def _compute_scales(
    ux: NDArray[np.floating],
    uy: NDArray[np.floating],
    uz: NDArray[np.floating],
    mask: NDArray[np.uint8] | None,
    z_idx: int,
    y_idx: int,
    x_wake: int,
) -> tuple[float, float, float, float]:
    wz = compute_slice_vorticity_xy(ux, uy, mask, z_idx)
    spd = compute_slice_speed_xz(ux, uy, uz, mask, y_idx)
    wx = compute_slice_vorticity_yz(uy, uz, mask, x_wake)
    cross_spd = np.hypot(uy[:, :, x_wake], uz[:, :, x_wake], dtype=np.float32)
    vmax_wz = max(float(np.percentile(np.abs(wz[:, :-2]), 99.0)), 1e-4)
    vmax_spd = max(float(np.percentile(spd[:, :-2], 99.5)), 1e-4)
    vmax_wx = max(float(np.percentile(np.abs(wx), 99.2)), 1e-4)
    quiver_scale = max(float(np.percentile(cross_spd, 99.0)), 1e-3) * 14.0
    return vmax_wz, vmax_spd, vmax_wx, quiver_scale


def _plot_triview_row(
    fig: Any,
    gs: Any,
    row: int,
    ux: NDArray[np.floating],
    uy: NDArray[np.floating],
    uz: NDArray[np.floating],
    mask: NDArray[np.uint8] | None,
    indices: tuple[int, int, int],
    scales: tuple[float, float, float, float],
    titles: tuple[str, str, str],
) -> None:
    z_idx, y_idx, x_wake = indices
    vmax_wz, vmax_spd, vmax_wx, quiver_scale = scales
    # Trim 2 outlet columns in XY/XZ to hide the 1-pixel Zou-He one-sided derivative stripe.
    x_trim = ux.shape[2] - 2 if ux.shape[2] > 6 else ux.shape[2]
    wz = compute_slice_vorticity_xy(ux, uy, mask, z_idx)[:, :x_trim]
    spd = compute_slice_speed_xz(ux, uy, uz, mask, y_idx)[:, :x_trim]
    wx = compute_slice_vorticity_yz(uy, uz, mask, x_wake)

    ax_xy = fig.add_subplot(gs[row, 0])
    ax_xy.imshow(wz, origin="lower", cmap="RdBu_r", vmin=-vmax_wz, vmax=vmax_wz, aspect="auto")
    if mask is not None:
        _overlay_solid(ax_xy, mask[z_idx, :, :x_trim])
    if x_wake < x_trim:
        ax_xy.axvline(x_wake, color="#ffe066", linestyle="--", linewidth=0.8, alpha=0.8)
    ax_xy.set_title(titles[0], fontsize=8.3, pad=3)
    ax_xy.set_axis_off()

    ax_xz = fig.add_subplot(gs[row, 1])
    ax_xz.imshow(spd, origin="lower", cmap="viridis", vmin=0.0, vmax=vmax_spd, aspect="auto")
    if mask is not None:
        _overlay_solid(ax_xz, mask[:, y_idx, :x_trim])
        proj = mask[:, :, :x_trim].any(axis=1).astype(np.uint8)
        if proj.any() and not proj.all():
            ax_xz.contour(proj, levels=[0.5], colors="#ffffff", linewidths=0.9, origin="lower")
    if x_wake < x_trim:
        ax_xz.axvline(x_wake, color="#ffe066", linestyle="--", linewidth=0.8, alpha=0.8)
    ax_xz.set_title(titles[1], fontsize=8.3, pad=3)
    ax_xz.set_axis_off()

    # Transpose YZ (nz, ny) -> (ny, nz) so horizontal = span z, vertical = lift +y.
    ax_yz = fig.add_subplot(gs[row, 2])
    ax_yz.imshow(wx.T, origin="lower", cmap="RdBu_r", vmin=-vmax_wx, vmax=vmax_wx, aspect="equal")
    stride = max(2, min(wx.shape) // 10)
    yy, zz = np.mgrid[stride // 2 : wx.shape[1] : stride, stride // 2 : wx.shape[0] : stride]
    uz_q = uz[stride // 2 :: stride, stride // 2 :: stride, x_wake].T
    uy_q = uy[stride // 2 :: stride, stride // 2 :: stride, x_wake].T
    ax_yz.quiver(
        zz,
        yy,
        uz_q,
        uy_q,
        color="#111111",
        alpha=0.7,
        scale=quiver_scale,
        scale_units="height",
        width=0.006,
        headwidth=3.5,
    )
    ax_yz.set_title(titles[2], fontsize=8.3, pad=3)
    ax_yz.set_axis_off()


def render_3d_triview_frame(
    ux: NDArray[np.floating],
    uy: NDArray[np.floating],
    uz: NDArray[np.floating],
    mask: NDArray[np.uint8] | None = None,
    *,
    z_index: int | None = None,
    y_index: int | None = None,
    x_wake: int | None = None,
    scales: tuple[float, float, float, float] | None = None,
    title: str | None = None,
    dpi: int = 90,
) -> NDArray[np.uint8]:
    """Render an orthogonal 1x3 tri-view (XY omega_z | XZ |u| | YZ wake omega_x) RGB frame."""
    nz, ny, nx = _validate_3d_fields((ux, uy, uz), mask)
    zi = _resolve_index(z_index, nz, "z")
    yi = _resolve_index(y_index, ny, "y")
    default_x_wake = min(nx - 3, int(round(0.58 * nx)))
    xi = _resolve_index(default_x_wake if x_wake is None else x_wake, nx, "x")
    use_scales = _compute_scales(ux, uy, uz, mask, zi, yi, xi) if scales is None else scales

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.6, 3.0), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.85, 1.85, 1.0],
        left=0.01,
        right=0.99,
        top=0.83 if title else 0.90,
        bottom=0.03,
        wspace=0.06,
    )
    if title:
        fig.suptitle(title, fontsize=9.5, fontweight="bold", y=0.98)
    titles = (
        f"XY Mid-Span (z={zi}) — ωz",
        f"XZ Planform (y={yi}) — |u|",
        f"YZ Wake (x={xi}) — ωx",
    )
    _plot_triview_row(fig, gs, 0, ux, uy, uz, mask, (zi, yi, xi), use_scales, titles)
    canvas.draw()
    return np.ascontiguousarray(np.asarray(canvas.buffer_rgba())[:, :, :3], dtype=np.uint8)


FieldBundle3D = tuple[
    NDArray[np.floating], NDArray[np.floating], NDArray[np.floating], NDArray[np.uint8]
]


def render_3d_comparison_frame(
    base_fields: FieldBundle3D,
    opt_fields: FieldBundle3D,
    *,
    z_index: int | None = None,
    y_index: int | None = None,
    x_wake: int | None = None,
    scales: tuple[float, float, float, float] | None = None,
    top_label: str = "Baseline Wing",
    bottom_label: str = "Optimized 3D Wing",
    dpi: int = 76,
) -> NDArray[np.uint8]:
    """Render a 2x3 orthogonal tri-view comparison frame (top=baseline, bottom=optimized)."""
    ux_b, uy_b, uz_b, m_b = base_fields
    ux_o, uy_o, uz_o, m_o = opt_fields
    nz, ny, nx = _validate_3d_fields((ux_b, uy_b, uz_b), m_b)
    _validate_3d_fields((ux_o, uy_o, uz_o), m_o)
    zi = _resolve_index(z_index, nz, "z")
    yi = _resolve_index(y_index, ny, "y")
    default_x_wake = min(nx - 3, int(round(0.58 * nx)))
    xi = _resolve_index(default_x_wake if x_wake is None else x_wake, nx, "x")
    use_scales = _compute_scales(ux_o, uy_o, uz_o, m_o, zi, yi, xi) if scales is None else scales

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.4, 5.5), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    # Full-width centered row banners prevent left/right text clipping above each 3-panel row.
    fig.text(0.5, 0.968, top_label, ha="center", va="top", fontsize=9.2, fontweight="bold")
    fig.text(0.5, 0.482, bottom_label, ha="center", va="top", fontsize=9.2, fontweight="bold")
    gs = fig.add_gridspec(
        2,
        3,
        width_ratios=[1.85, 1.85, 1.0],
        left=0.01,
        right=0.99,
        top=0.89,
        bottom=0.02,
        wspace=0.06,
        hspace=0.34,
    )
    col_titles = (
        f"XY Mid-Span (z={zi}) — ωz",
        f"XZ Planform (y={yi}) — |u|",
        f"YZ Wake (x={xi}) — ωx",
    )
    _plot_triview_row(fig, gs, 0, ux_b, uy_b, uz_b, m_b, (zi, yi, xi), use_scales, col_titles)
    _plot_triview_row(fig, gs, 1, ux_o, uy_o, uz_o, m_o, (zi, yi, xi), use_scales, col_titles)
    canvas.draw()
    return np.ascontiguousarray(np.asarray(canvas.buffer_rgba())[:, :, :3], dtype=np.uint8)
