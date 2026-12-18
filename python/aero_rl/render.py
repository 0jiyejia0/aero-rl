"""Derived 2D flow diagnostics (vorticity) and lazy-imported RGB/GIF rendering utilities."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

RenderField = Literal["vorticity", "speed"]


def compute_vorticity(
    ux: NDArray[np.floating],
    uy: NDArray[np.floating],
    mask: NDArray[np.uint8] | None = None,
) -> NDArray[np.float32]:
    """Compute 2D vorticity (du_y/dx - du_x/dy) directly on (ny, nx) velocity views.

    Uses 2nd-order central differences in the interior and 1st-order one-sided differences
    on domain borders without copying the input velocity arrays.
    """
    if ux.ndim != 2 or uy.ndim != 2 or ux.shape != uy.shape:
        raise ValueError(
            f"ux and uy must be 2D arrays with matching shape, got {ux.shape}, {uy.shape}."
        )
    ny, nx = ux.shape
    if ny < 2 or nx < 2:
        raise ValueError(f"Velocity fields must be at least 2x2, got {(ny, nx)}.")
    if mask is not None and mask.shape != ux.shape:
        raise ValueError(f"Mask shape {mask.shape} does not match velocity shape {ux.shape}.")

    duy_dx = np.empty((ny, nx), dtype=np.float32)
    duy_dx[:, 1:-1] = 0.5 * (uy[:, 2:] - uy[:, :-2])
    duy_dx[:, 0] = uy[:, 1] - uy[:, 0]
    duy_dx[:, -1] = uy[:, -1] - uy[:, -2]

    dux_dy = np.empty((ny, nx), dtype=np.float32)
    dux_dy[1:-1, :] = 0.5 * (ux[2:, :] - ux[:-2, :])
    dux_dy[0, :] = ux[1, :] - ux[0, :]
    dux_dy[-1, :] = ux[-1, :] - ux[-2, :]

    vorticity = duy_dx - dux_dy
    if mask is not None:
        vorticity[mask != 0] = 0.0
    return vorticity


def _prepare_scalar_field(
    ux: NDArray[np.floating],
    uy: NDArray[np.floating],
    mask: NDArray[np.uint8] | None,
    field: RenderField,
    vmax: float | None,
) -> tuple[NDArray[np.float32], str, float, float]:
    if field == "vorticity":
        data = compute_vorticity(ux, uy, mask)
        scale = float(np.percentile(np.abs(data), 99)) if vmax is None else float(vmax)
        bound = max(scale, 1e-4)
        return data, "RdBu_r", -bound, bound
    if field == "speed":
        data = np.hypot(ux, uy, dtype=np.float32)
        if mask is not None:
            data[mask != 0] = 0.0
        upper = float(np.percentile(data, 99.5)) if vmax is None else float(vmax)
        return data, "viridis", 0.0, max(upper, 1e-4)
    raise ValueError(f"Unknown render field {field!r}; expected 'vorticity' or 'speed'.")


def _draw_flow_axes(
    ax: object,
    data: NDArray[np.float32],
    mask: NDArray[np.uint8] | None,
    cmap: str,
    vmin: float,
    vmax: float,
) -> None:
    ny, nx = data.shape
    # origin="lower" aligns row y=0 at the bottom so +y (North / positive lift) points upward.
    ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")  # type: ignore[attr-defined]
    if mask is not None and mask.any():
        overlay = np.zeros((ny, nx, 4), dtype=np.float32)
        solid = mask != 0
        overlay[solid] = (0.14, 0.14, 0.18, 1.0)
        ax.imshow(overlay, origin="lower", aspect="auto")  # type: ignore[attr-defined]
        if not solid.all():
            ax.contour(mask, levels=[0.5], colors="#f2f2f2", linewidths=0.8, origin="lower")  # type: ignore[attr-defined]


def render_flow_frame(
    ux: NDArray[np.floating],
    uy: NDArray[np.floating],
    mask: NDArray[np.uint8] | None = None,
    field: RenderField = "vorticity",
    vmax: float | None = None,
    dpi: int = 100,
    figsize: tuple[float, float] | None = None,
) -> NDArray[np.uint8]:
    """Render a 2D flow field with optional solid obstacle overlay as an RGB uint8 frame.

    Lazily imports matplotlib Agg backend so importing `aero_rl` never pulls plotting libraries.
    """
    data, cmap, vmin, vmax_val = _prepare_scalar_field(ux, uy, mask, field, vmax)
    ny, nx = data.shape
    fig_size = (6.4, 6.4 * ny / nx) if figsize is None else figsize

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=fig_size, dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    _draw_flow_axes(ax, data, mask, cmap, vmin, vmax_val)

    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)


def _draw_jet_overlay(
    ax: object,
    top_jet_coords: NDArray[np.integer],
    bot_jet_coords: NDArray[np.integer],
    jet_action: float,
    arrow_scale: float,
    top_jet_normal: tuple[float, float] | None = None,
    bot_jet_normal: tuple[float, float] | None = None,
) -> None:
    blow_color = "#ff4d6d"
    suck_color = "#00bbf9"
    idle_color = "#cfd8dc"
    mag = min(abs(float(jet_action)), 1.0)

    top_color = idle_color if mag < 0.02 else (blow_color if jet_action > 0.0 else suck_color)
    bot_color = idle_color if mag < 0.02 else (suck_color if jet_action > 0.0 else blow_color)
    ax.scatter(top_jet_coords[:, 1], top_jet_coords[:, 0], s=8, c=top_color, zorder=5)  # type: ignore[attr-defined]
    ax.scatter(bot_jet_coords[:, 1], bot_jet_coords[:, 0], s=8, c=bot_color, zorder=5)  # type: ignore[attr-defined]

    if mag < 0.02:
        return

    length = arrow_scale * (0.35 + 0.65 * mag)
    if top_jet_normal is None and bot_jet_normal is None:
        tx = float(np.mean(top_jet_coords[:, 1]))
        ty = float(np.max(top_jet_coords[:, 0])) + 1.0
        bx = float(np.mean(bot_jet_coords[:, 1]))
        by = float(np.min(bot_jet_coords[:, 0])) - 1.0
        t_y0, t_y1 = (ty, ty + length) if jet_action > 0.0 else (ty + length, ty)
        b_y0, b_y1 = (by - length, by) if jet_action > 0.0 else (by, by - length)
        arrows = [
            ((tx, t_y0), (tx, t_y1), top_color),
            ((bx, b_y0), (bx, b_y1), bot_color),
        ]
    else:
        n1 = (0.0, 1.0) if top_jet_normal is None else top_jet_normal
        n2 = (0.0, -1.0) if bot_jet_normal is None else bot_jet_normal
        arrows = []
        for coords, normal, is_blowing, color in (
            (top_jet_coords, n1, jet_action > 0.0, top_color),
            (bot_jet_coords, n2, jet_action < 0.0, bot_color),
        ):
            cx = float(np.mean(coords[:, 1])) + 1.2 * normal[0]
            cy = float(np.mean(coords[:, 0])) + 1.2 * normal[1]
            tip = (cx + length * normal[0], cy + length * normal[1])
            start, end = ((cx, cy), tip) if is_blowing else (tip, (cx, cy))
            arrows.append((start, end, color))

    for start, end, color in arrows:
        ax.annotate(  # type: ignore[attr-defined]
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.0, "mutation_scale": 10},
            zorder=6,
        )


def render_afc_frame(
    ux: NDArray[np.floating],
    uy: NDArray[np.floating],
    mask: NDArray[np.uint8] | None = None,
    *,
    field: RenderField = "vorticity",
    vmax: float | None = None,
    probe_coords: NDArray[np.integer] | None = None,
    top_jet_coords: NDArray[np.integer] | None = None,
    bot_jet_coords: NDArray[np.integer] | None = None,
    top_jet_normal: tuple[float, float] | None = None,
    bot_jet_normal: tuple[float, float] | None = None,
    jet_action: float = 0.0,
    arrow_scale: float = 12.0,
    dpi: int = 100,
    figsize: tuple[float, float] | None = None,
) -> NDArray[np.uint8]:
    """Render a 2D AFC flow frame with optional probe markers and paired jet indicators."""
    data, cmap, vmin, vmax_val = _prepare_scalar_field(ux, uy, mask, field, vmax)
    ny, nx = data.shape
    fig_size = (6.4, 6.4 * ny / nx) if figsize is None else figsize

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=fig_size, dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    _draw_flow_axes(ax, data, mask, cmap, vmin, vmax_val)

    if probe_coords is not None and len(probe_coords) > 0:
        ax.scatter(
            probe_coords[:, 1],
            probe_coords[:, 0],
            s=10,
            facecolors="#ffd166",
            edgecolors="#1a1a1a",
            linewidths=0.45,
            alpha=0.85,
            zorder=4,
        )
    if top_jet_coords is not None and bot_jet_coords is not None:
        _draw_jet_overlay(
            ax,
            top_jet_coords,
            bot_jet_coords,
            jet_action,
            arrow_scale,
            top_jet_normal=top_jet_normal,
            bot_jet_normal=bot_jet_normal,
        )

    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)


def save_gif(
    frames: Sequence[NDArray[np.uint8]],
    path: str | Path,
    fps: int = 15,
) -> Path:
    """Export a sequence of RGB (H, W, 3) uint8 frames to a looping GIF file."""
    if not frames:
        raise ValueError("frames must be a non-empty sequence.")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}.")

    from PIL import Image

    pil_frames: list[Image.Image] = []
    for idx, frame in enumerate(frames):
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError(
                f"Frame {idx} must be RGB (H, W, 3) uint8, "
                f"got shape={frame.shape}, dtype={frame.dtype}."
            )
        pil_frames.append(Image.fromarray(frame, mode="RGB"))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(round(1000.0 / fps)))
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return out_path
