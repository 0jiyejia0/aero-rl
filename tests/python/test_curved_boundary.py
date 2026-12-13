"""Unit and sub-grid drag smoothness tests for 2D/3D Bouzidi curved boundaries."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    TriangleMesh,
    available_backends,
    box_channel_curved_links,
    create_solver,
    cylinder_curved_links,
    cylinder_mask,
    mesh_curved_links,
    sphere_curved_links,
    sphere_mask,
    voxelize_mesh,
)


def _uv_sphere_mesh(
    cx: float, cy: float, cz: float, radius: float, n_lat: int = 28, n_lon: int = 56
) -> TriangleMesh:
    """Build a watertight outward-wound UV sphere TriangleMesh for STL q-extraction tests."""
    thetas = np.linspace(0.0, np.pi, n_lat + 1)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon + 1)
    tris: list[list[list[float]]] = []

    def pt(th: float, ph: float) -> list[float]:
        st = float(np.sin(th))
        return [
            cx + radius * st * float(np.cos(ph)),
            cy + radius * float(np.cos(th)),
            cz + radius * st * float(np.sin(ph)),
        ]

    for i in range(n_lat):
        th0, th1 = float(thetas[i]), float(thetas[i + 1])
        for j in range(n_lon):
            ph0, ph1 = float(phis[j]), float(phis[j + 1])
            p00, p10 = pt(th0, ph0), pt(th1, ph0)
            p11, p01 = pt(th1, ph1), pt(th0, ph1)
            if i > 0:
                tris.append([p00, p01, p11])
            if i + 1 < n_lat:
                tris.append([p00, p11, p10])
    return TriangleMesh.from_triangles(np.asarray(tris, dtype=np.float64))


def test_import_aero_rl_zero_heavy_deps() -> None:
    """Importing aero_rl + curved_boundary must not pull optional visualization/ML libraries."""
    code = (
        "import sys, aero_rl; "
        "banned = {'trimesh', 'vtk', 'pyvista', 'matplotlib', 'PIL', 'torch'}; "
        "leaked = sorted(m for m in banned if m in sys.modules); "
        "assert not leaked, f'Leaked heavy deps: {leaked}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_cylinder_sphere_and_box_channel_curved_links() -> None:
    # 2D cylinder analytical check.
    nx, ny = 48, 32
    cx, cy, r = 18.3, 15.7, 5.25
    mask2 = cylinder_mask(nx, ny, cx, cy, r)
    coords2, dirs2, q2 = cylinder_curved_links(mask2, cx, cy, r)
    assert coords2.ndim == 2 and coords2.shape[1] == 2 and coords2.shape[0] > 40
    assert dirs2.dtype == np.uint8 and q2.dtype == np.float32
    assert np.all((q2 >= 1e-3) & (q2 <= 1.0))

    cx2 = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
    cy2 = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
    wx = coords2[:, 1] + q2 * cx2[dirs2]
    wy = coords2[:, 0] + q2 * cy2[dirs2]
    radial_err2 = np.abs(np.hypot(wx - cx, wy - cy) - r)
    assert float(radial_err2.max()) < 2e-3

    # 3D sphere analytical check.
    nx3, ny3, nz3 = 28, 24, 24
    sx, sy, sz, sr = 12.3, 11.7, 11.4, 4.35
    mask3 = sphere_mask(nx3, ny3, nz3, sx, sy, sz, sr)
    coords3, dirs3, q3 = sphere_curved_links(mask3, sx, sy, sz, sr)
    assert coords3.ndim == 2 and coords3.shape[1] == 3 and coords3.shape[0] > 200
    assert np.all((q3 >= 1e-3) & (q3 <= 1.0))

    cx3 = np.array([0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0])
    cy3 = np.array([0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1])
    cz3 = np.array([0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1])
    wx3 = coords3[:, 2] + q3 * cx3[dirs3]
    wy3 = coords3[:, 1] + q3 * cy3[dirs3]
    wz3 = coords3[:, 0] + q3 * cz3[dirs3]
    radial_err3 = np.abs(np.sqrt((wx3 - sx) ** 2 + (wy3 - sy) ** 2 + (wz3 - sz) ** 2) - sr)
    assert float(radial_err3.max()) < 2e-3

    # 2D & 3D planar box channel walls check.
    ch2 = np.zeros((12, 16), dtype=np.uint8)
    ch2[0, :] = 1
    ch2[-1, :] = 1
    c_ch2, d_ch2, q_ch2 = box_channel_curved_links(ch2, y_bot=0.75, y_top=10.65)
    assert c_ch2.shape[0] > 0
    np.testing.assert_allclose(q_ch2[cy2[d_ch2] < 0], 0.25, atol=1e-6)
    np.testing.assert_allclose(q_ch2[cy2[d_ch2] > 0], 0.65, atol=1e-6)


def test_mesh_curved_links_matches_analytical_sphere() -> None:
    nx, ny, nz = 32, 26, 26
    cx, cy, cz, r = 15.3, 12.7, 12.4, 5.35
    mesh = _uv_sphere_mesh(cx, cy, cz, r, n_lat=64, n_lon=128)
    mask = voxelize_mesh(mesh, nx, ny, nz, margin=1)

    c_mesh, d_mesh, q_mesh = mesh_curved_links(mesh, mask)
    c_ref, d_ref, q_ref = sphere_curved_links(mask, cx, cy, cz, r)
    assert c_mesh.shape == c_ref.shape
    np.testing.assert_array_equal(c_mesh, c_ref)
    np.testing.assert_array_equal(d_mesh, d_ref)

    diff = np.abs(q_mesh - q_ref)
    assert float(diff.mean()) < 0.005
    assert float(diff.max()) < 0.05

    # Stray solid voxel outside mesh must cleanly fall back to default_q = 0.5.
    mask_extra = mask.copy()
    mask_extra[2, 2, 2] = 1
    c_ex, _, q_ex = mesh_curved_links(mesh, mask_extra, default_q=0.5)
    near_stray = (c_ex[:, 0] <= 3) & (c_ex[:, 1] <= 3) & (c_ex[:, 2] <= 3)
    assert np.any(near_stray)
    np.testing.assert_allclose(q_ex[near_stray], 0.5, atol=1e-6)


@pytest.mark.parametrize("backend", available_backends())
def test_binding_curved_links_formats_and_validation(backend: str) -> None:
    cfg = SolverConfig(
        nx=32, ny=20, nu=0.03, u_inlet=0.04, boundary=BoundaryCondition.ChannelFreeSlip
    )
    mask = cylinder_mask(cfg.nx, cfg.ny, 12.3, 9.7, 3.25)
    coords, dirs, q_vals = cylinder_curved_links(mask, 12.3, 9.7, 3.25)
    flat_idx = coords[:, 0] * cfg.nx + coords[:, 1]

    s_coord = create_solver(backend, cfg)
    s_flat = create_solver(backend, cfg)
    for s in (s_coord, s_flat):
        s.set_obstacle_mask(mask)
    s_coord.set_curved_boundary_links(coords, dirs, q_vals)
    s_flat.set_curved_boundary_links(flat_idx, dirs, q_vals)
    s_coord.reset()
    s_flat.reset()
    s_coord.step(25)
    s_flat.step(25)

    f_coord = s_coord.compute_forces()
    f_flat = s_flat.compute_forces()
    assert abs(f_coord.fx - f_flat.fx) < 1e-10
    assert abs(f_coord.fy - f_flat.fy) < 1e-10

    # Empty arrays or clear_curved_boundaries restore half-way bounce-back.
    s_coord.clear_curved_boundaries()
    s_coord.reset()
    s_coord.step(25)
    assert abs(s_coord.compute_forces().fx - f_flat.fx) > 1e-4

    # Input validation errors.
    with pytest.raises(TypeError):
        s_flat.set_curved_boundary_links(coords.astype(np.float32), dirs, q_vals)
    with pytest.raises(TypeError):
        s_flat.set_curved_boundary_links(coords, dirs.astype(np.float32), q_vals)
    with pytest.raises(TypeError):
        s_flat.set_curved_boundary_links(coords, dirs, q_vals.astype(np.int32))
    with pytest.raises(ValueError):
        s_flat.set_curved_boundary_links(coords, dirs[:-1], q_vals)
    with pytest.raises(ValueError):
        s_flat.set_curved_boundary_links(coords, dirs, q_vals[:-1])
    with pytest.raises(ValueError):
        s_flat.set_curved_boundary_links(coords[:1], np.array([0], dtype=np.uint8), q_vals[:1])
    with pytest.raises(ValueError):
        s_flat.set_curved_boundary_links(coords[:1], dirs[:1], np.array([0.0], dtype=np.float32))
    with pytest.raises(ValueError):
        s_flat.set_curved_boundary_links(coords[:1], dirs[:1], np.array([1.2], dtype=np.float32))
    # Empty call clears cleanly.
    s_flat.set_curved_boundary_links(
        np.empty((0, 2), dtype=np.intp), np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.float32)
    )


def test_subgrid_translation_drag_smoothness_2d() -> None:
    """Shifting a 2D cylinder by sub-grid offsets [0, 0.8] must yield smooth Bouzidi drag."""
    backend = "cuda" if "cuda" in available_backends() else "cpu"
    cfg = SolverConfig(
        nx=128,
        ny=52,
        nu=0.05,
        u_inlet=0.03,
        collision=CollisionModel.TRT,
        trt_magic=0.1875,
        boundary=BoundaryCondition.ChannelFreeSlip,
        sponge_width=20,
        sponge_strength=0.4,
    )
    radius = 5.2
    cy = 25.5
    shifts = (0.0, 0.2, 0.4, 0.6, 0.8)
    fx_stair: list[float] = []
    fx_bouz: list[float] = []

    solver = create_solver(backend, cfg)
    for dx in shifts:
        cx = 40.0 + dx
        mask = cylinder_mask(cfg.nx, cfg.ny, cx, cy, radius)

        solver.set_obstacle_mask(mask)
        solver.reset()
        solver.step(6000)
        fx_stair.append(solver.compute_forces().fx)

        coords, dirs, q_vals = cylinder_curved_links(mask, cx, cy, radius)
        solver.set_curved_boundary_links(coords, dirs, q_vals)
        solver.reset()
        solver.step(6000)
        fx_bouz.append(solver.compute_forces().fx)

    std_stair = float(np.std(fx_stair))
    std_bouz = float(np.std(fx_bouz))
    ptp_stair = float(np.ptp(fx_stair))
    ptp_bouz = float(np.ptp(fx_bouz))
    assert std_bouz < 0.25 * std_stair, f"2D std: stair={std_stair:.6f}, bouz={std_bouz:.6f}"
    assert ptp_bouz < 0.25 * ptp_stair, f"2D ptp: stair={ptp_stair:.6f}, bouz={ptp_bouz:.6f}"


def test_subgrid_translation_drag_smoothness_3d() -> None:
    """Shifting a 3D sphere by sub-grid offsets [0, 0.8] must yield smooth Bouzidi drag."""
    backend = "cuda" if "cuda" in available_backends() else "cpu"
    cfg = SolverConfig(
        nx=72,
        ny=34,
        nz=34,
        nu=0.05,
        u_inlet=0.04,
        collision=CollisionModel.TRT,
        trt_magic=0.1875,
        boundary=BoundaryCondition.ChannelFreeSlip,
        sponge_width=14,
        sponge_strength=0.4,
    )
    radius = 5.2
    cy = 16.5
    cz = 16.5
    shifts = (0.0, 0.2, 0.4, 0.6, 0.8)
    fx_stair: list[float] = []
    fx_bouz: list[float] = []

    solver = create_solver(backend, cfg)
    for dx in shifts:
        cx = 24.0 + dx
        mask = sphere_mask(cfg.nx, cfg.ny, cfg.nz, cx, cy, cz, radius)

        solver.set_obstacle_mask(mask)
        solver.reset()
        solver.step(2000)
        fx_stair.append(solver.compute_forces().fx)

        coords, dirs, q_vals = sphere_curved_links(mask, cx, cy, cz, radius)
        solver.set_curved_boundary_links(coords, dirs, q_vals)
        solver.reset()
        solver.step(2000)
        fx_bouz.append(solver.compute_forces().fx)

    std_stair = float(np.std(fx_stair))
    std_bouz = float(np.std(fx_bouz))
    ptp_stair = float(np.ptp(fx_stair))
    ptp_bouz = float(np.ptp(fx_bouz))
    assert std_bouz < 0.25 * std_stair, f"3D std: stair={std_stair:.6f}, bouz={std_bouz:.6f}"
    assert ptp_bouz < 0.30 * ptp_stair, f"3D ptp: stair={ptp_stair:.6f}, bouz={ptp_bouz:.6f}"
