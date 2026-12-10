"""Unit tests for vorticity diagnostics and lazy-imported RGB/GIF rendering."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aero_rl import (
    AirfoilParams,
    SolverConfig,
    compute_vorticity,
    create_solver,
    naca4_mask,
    render_flow_frame,
    save_gif,
)


def test_lazy_import_does_not_pull_matplotlib_or_pil() -> None:
    code = (
        "import sys, aero_rl; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib eagerly imported'; "
        "assert 'PIL' not in sys.modules, 'PIL eagerly imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_compute_vorticity_rigid_body_rotation() -> None:
    ny, nx = 32, 48
    omega = 0.25
    yy, xx = np.meshgrid(
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    # Rigid-body rotation: u_x = -omega * y, u_y = +omega * x => vorticity = 2 * omega everywhere.
    ux = (-omega * (yy - 15.5)).astype(np.float32)
    uy = (omega * (xx - 23.5)).astype(np.float32)
    ux.setflags(write=False)
    uy.setflags(write=False)

    vort = compute_vorticity(ux, uy)
    assert vort.shape == (ny, nx)
    assert vort.dtype == np.float32
    assert np.allclose(vort, 2.0 * omega, atol=1e-5)

    mask = np.zeros((ny, nx), dtype=np.uint8)
    mask[10:15, 20:26] = 1
    vort_masked = compute_vorticity(ux, uy, mask=mask)
    assert np.all(vort_masked[mask == 1] == 0.0)
    assert np.allclose(vort_masked[mask == 0], 2.0 * omega, atol=1e-5)


def test_render_flow_frame_and_save_gif(tmp_path: Path) -> None:
    cfg = SolverConfig(nx=64, ny=32, nu=0.02, u_inlet=0.05)
    solver = create_solver("cpu", cfg)
    mask = naca4_mask(64, 32, chord=14.0, x_pivot=20.0, y_pivot=15.5, params=AirfoilParams(t=0.14))
    solver.set_obstacle_mask(mask)
    solver.reset()

    frames = []
    for field in ("vorticity", "speed", "vorticity"):
        solver.step(15)
        frame = render_flow_frame(
            solver.velocity_x(), solver.velocity_y(), mask=mask, field=field, dpi=50
        )
        assert frame.ndim == 3 and frame.shape[2] == 3
        assert frame.dtype == np.uint8
        assert frame.flags.c_contiguous
        assert frame.std() > 1.0
        frames.append(frame)

    gif_path = save_gif(frames, tmp_path / "airfoil.gif", fps=10)
    assert gif_path.exists() and gif_path.stat().st_size > 0

    from PIL import Image

    with Image.open(gif_path) as img:
        assert img.format == "GIF"
        assert getattr(img, "n_frames", 1) == 3

    with pytest.raises(ValueError):
        save_gif([], tmp_path / "empty.gif")
