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
    # origin="lower" aligns row y=0 at the bottom so +y (North / positive lift) points upward.
    ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax_val, aspect="auto")

    if mask is not None and mask.any():
        overlay = np.zeros((ny, nx, 4), dtype=np.float32)
        solid = mask != 0
        overlay[solid] = (0.14, 0.14, 0.18, 1.0)
        ax.imshow(overlay, origin="lower", aspect="auto")
        if not solid.all():
            ax.contour(mask, levels=[0.5], colors="#f2f2f2", linewidths=0.8, origin="lower")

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
