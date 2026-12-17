"""Unit and sub-grid drag smoothness tests for 2D/3D Bouzidi curved boundaries."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from aero_rl import (
    AirfoilParams,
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
    naca4_curved_links,
    naca4_mask,
    sphere_curved_links,
    sphere_mask,
    voxelize_mesh,
)
from aero_rl.geometry import _naca4_camber_line, _naca4_half_thickness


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


def test_naca4_curved_links_accuracy_symmetry_and_speed() -> None:
    """Verify exact NACA 4-digit contour accuracy, mirror symmetry, fallbacks, and speed."""
    cx2 = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.float64)
    cy2 = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.float64)
    flip_y = (0, 1, 4, 3, 2, 8, 7, 6, 5)

    nx, ny = 240, 120
    chord = 48.0
    x_pivot = 80.35
    y_pivot = 0.5 * (ny - 1)

    cases = [
        ("NACA0012_a0", AirfoilParams(m=0.0, p=0.4, t=0.12, alpha_deg=0.0)),
        ("NACA4415_a0", AirfoilParams(m=0.04, p=0.4, t=0.15, alpha_deg=0.0)),
        ("NACA0012_a+20", AirfoilParams(m=0.0, p=0.4, t=0.12, alpha_deg=20.0)),
        ("NACA4415_a-18", AirfoilParams(m=0.04, p=0.4, t=0.15, alpha_deg=-18.0)),
    ]

    def _to_airfoil_local(
        wx: np.ndarray, wy: np.ndarray, alpha_deg: float
    ) -> tuple[np.ndarray, np.ndarray]:
        a = np.deg2rad(alpha_deg)
        ca, sa = float(np.cos(a)), float(np.sin(a))
        dx = wx - x_pivot
        dy = wy - y_pivot
        return (0.25 * chord + dx * ca - dy * sa) / chord, (dx * sa + dy * ca) / chord

    def _inside(xb: np.ndarray, yb: np.ndarray, prm: AirfoilParams) -> np.ndarray:
        xc = np.clip(xb, 0.0, 1.0)
        yc = _naca4_camber_line(xc, prm.m, prm.p)
        yt = _naca4_half_thickness(xc, prm.t)
        return (xb >= 0.0) & (xb <= 1.0) & (np.abs(yb - yc) <= yt)

    for label, params in cases:
        mask = naca4_mask(nx, ny, chord, x_pivot, y_pivot, params)
        coords, dirs, q_vals = naca4_curved_links(mask, chord, x_pivot, y_pivot, params)
        assert coords.ndim == 2 and coords.shape[1] == 2 and coords.shape[0] > 200
        assert dirs.dtype == np.uint8 and q_vals.dtype == np.float32
        assert np.all((q_vals >= 1e-3) & (q_vals <= 1.0))

        # Every non-clamped link must bracket the exact contour within +-1e-6 in q.
        q64 = q_vals.astype(np.float64)
        non_clamped = (q64 > 1e-3 + 1e-5) & (q64 < 1.0 - 1e-5)
        assert int(non_clamped.sum()) > 100, f"{label}: too few non-clamped links"

        xf = coords[non_clamped, 1].astype(np.float64)
        yf = coords[non_clamped, 0].astype(np.float64)
        dx = cx2[dirs[non_clamped]]
        dy = cy2[dirs[non_clamped]]
        qc = q64[non_clamped]

        xb_lo, yb_lo = _to_airfoil_local(
            xf + (qc - 1e-6) * dx, yf + (qc - 1e-6) * dy, params.alpha_deg
        )
        xb_hi, yb_hi = _to_airfoil_local(
            xf + (qc + 1e-6) * dx, yf + (qc + 1e-6) * dy, params.alpha_deg
        )
        assert np.all(~_inside(xb_lo, yb_lo, params)), f"{label}: q - 1e-6 not outside contour"
        assert np.all(_inside(xb_hi, yb_hi, params)), f"{label}: q + 1e-6 not inside contour"

        # Explicit implicit-surface residual on interior chord points (away from LE sqrt cusp).
        xb, yb = _to_airfoil_local(xf + qc * dx, yf + qc * dy, params.alpha_deg)
        interior = (xb >= 0.01) & (xb <= 0.99)
        assert np.any(interior)
        xc = xb[interior]
        yc = _naca4_camber_line(xc, params.m, params.p)
        yt = _naca4_half_thickness(xc, params.t)
        surf_res = np.abs(np.abs(yb[interior] - yc) - yt)
        assert float(surf_res.max()) < 1e-6, f"{label}: max surf residual={surf_res.max():.3e}"

        # Bit-exact vertical mirror symmetry for symmetric NACA 0012 at alpha=0.
        if label == "NACA0012_a0":
            q_map = {
                (int(coords[k, 0]), int(coords[k, 1]), int(dirs[k])): float(q_vals[k])
                for k in range(coords.shape[0])
            }
            for (y_i, x_i, d_i), q_v in q_map.items():
                mirror_key = (ny - 1 - y_i, x_i, flip_y[d_i])
                assert mirror_key in q_map
                assert q_map[mirror_key] == q_v

    # Stray solid pixel outside airfoil must fall back cleanly to default_q.
    p_ref = AirfoilParams(m=0.0, p=0.4, t=0.12, alpha_deg=15.0)
    mask_stray = naca4_mask(nx, ny, chord, x_pivot, y_pivot, p_ref)
    mask_stray[4, 4] = 1
    c_s, _, q_s = naca4_curved_links(mask_stray, chord, x_pivot, y_pivot, p_ref, default_q=0.5)
    near_stray = (c_s[:, 0] <= 5) & (c_s[:, 1] <= 5)
    assert np.any(near_stray)
    np.testing.assert_allclose(q_s[near_stray], 0.5, atol=1e-6)

    # Speed check on 320x128 AFC grid (typical < 1-2 ms).
    p_afc = AirfoilParams(m=0.02, p=0.4, t=0.12, alpha_deg=20.0)
    mask_afc = naca4_mask(320, 128, 50.0, 96.0, 63.5, p_afc)
    _ = naca4_curved_links(mask_afc, 50.0, 96.0, 63.5, p_afc)
    t0 = time.perf_counter()
    for _ in range(10):
        naca4_curved_links(mask_afc, 50.0, 96.0, 63.5, p_afc)
    avg_ms = (time.perf_counter() - t0) / 10.0 * 1e3
    assert avg_ms < 50.0, f"naca4_curved_links unexpectedly slow: {avg_ms:.2f} ms"

    # Parameter validation errors.
    with pytest.raises(ValueError, match="Chord"):
        naca4_curved_links(mask_afc, -10.0, 96.0, 63.5)
    with pytest.raises(ValueError, match="Pivot"):
        naca4_curved_links(mask_afc, 50.0, float("nan"), 63.5)
    with pytest.raises(ValueError, match="q_min"):
        naca4_curved_links(mask_afc, 50.0, 96.0, 63.5, q_min=0.0)


def test_naca4_subdegree_aoa_and_shift_smoothness() -> None:
    """Bouzidi NACA airfoil reduces staircase Cd/Cl jitter under tiny shift and high-AoA sweeps."""
    backend = "cuda" if "cuda" in available_backends() else "cpu"
    cfg = SolverConfig(
        nx=200,
        ny=96,
        nu=0.08,
        u_inlet=0.03,
        collision=CollisionModel.TRT,
        trt_magic=0.1875,
        boundary=BoundaryCondition.ChannelFreeSlip,
        sponge_width=28,
        sponge_strength=0.4,
    )
    chord = 56.0
    x_pivot = 64.0
    y_pivot = 47.5
    q_dyn = 0.5 * cfg.rho0 * cfg.u_inlet * cfg.u_inlet * chord
    # Full longitudinal acoustic cycle (~4*sqrt(3)*nx = 1386 steps) avoids standing-wave aliasing.
    total_steps, avg_window, stride = 3000, 1400, 10

    # 1. Sub-grid horizontal translation at alpha = 12 deg (steady Re = 21).
    shifts = (0.0, 0.2, 0.4, 0.6, 0.8)
    cd_stair: list[float] = []
    cd_bouz: list[float] = []

    solver = create_solver(backend, cfg)
    p12 = AirfoilParams(m=0.0, p=0.4, t=0.24, alpha_deg=12.0)
    for dx in shifts:
        xp = x_pivot + dx
        mask = naca4_mask(cfg.nx, cfg.ny, chord, xp, y_pivot, p12)

        solver.set_obstacle_mask(mask)
        solver.reset()
        st = solver.step_and_sample_forces(total_steps, avg_window, stride)
        cd_stair.append(st.fx_mean / q_dyn)

        coords, dirs, q_vals = naca4_curved_links(mask, chord, xp, y_pivot, p12)
        solver.set_curved_boundary_links(coords, dirs, q_vals)
        solver.reset()
        bz = solver.step_and_sample_forces(total_steps, avg_window, stride)
        cd_bouz.append(bz.fx_mean / q_dyn)

    assert float(np.std(cd_bouz)) < 0.50 * float(np.std(cd_stair)), (
        f"NACA shift Cd std: stair={np.std(cd_stair):.6f}, bouz={np.std(cd_bouz):.6f}"
    )

    # 2. High-AoA sub-degree sweep (14.0 .. 15.25 deg, step 0.25 deg): lower Cd & Cl roughness.
    alphas = (14.0, 14.25, 14.5, 14.75, 15.0, 15.25)
    cd_aoa_stair: list[float] = []
    cl_aoa_stair: list[float] = []
    cd_aoa_bouz: list[float] = []
    cl_aoa_bouz: list[float] = []
    for alpha in alphas:
        prm = AirfoilParams(m=0.0, p=0.4, t=0.20, alpha_deg=alpha)
        mask = naca4_mask(cfg.nx, cfg.ny, chord, x_pivot, y_pivot, prm)

        solver.set_obstacle_mask(mask)
        solver.reset()
        st = solver.step_and_sample_forces(total_steps, avg_window, stride)
        cd_aoa_stair.append(st.fx_mean / q_dyn)
        cl_aoa_stair.append(st.fy_mean / q_dyn)

        coords, dirs, q_vals = naca4_curved_links(mask, chord, x_pivot, y_pivot, prm)
        solver.set_curved_boundary_links(coords, dirs, q_vals)
        solver.reset()
        bz = solver.step_and_sample_forces(total_steps, avg_window, stride)
        cd_aoa_bouz.append(bz.fx_mean / q_dyn)
        cl_aoa_bouz.append(bz.fy_mean / q_dyn)

    cd_rough_stair = float(np.sqrt(np.mean(np.diff(cd_aoa_stair, n=2) ** 2)))
    cd_rough_bouz = float(np.sqrt(np.mean(np.diff(cd_aoa_bouz, n=2) ** 2)))
    cl_rough_stair = float(np.sqrt(np.mean(np.diff(cl_aoa_stair, n=2) ** 2)))
    cl_rough_bouz = float(np.sqrt(np.mean(np.diff(cl_aoa_bouz, n=2) ** 2)))
    assert cd_rough_bouz < cd_rough_stair, (
        f"NACA high-AoA Cd roughness: stair={cd_rough_stair:.6f}, bouz={cd_rough_bouz:.6f}"
    )
    assert cl_rough_bouz < 0.85 * cl_rough_stair, (
        f"NACA high-AoA Cl roughness: stair={cl_rough_stair:.6f}, bouz={cl_rough_bouz:.6f}"
    )
