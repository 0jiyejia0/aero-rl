"""Unit tests for pure-NumPy 3D Bernstein FFD and watertight fastback CAD preset."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aero_rl import (
    FFDLattice3D,
    FFDParameterization,
    TriangleMesh,
    make_fastback_body_meshes,
)
from aero_rl.ffd_3d import _bernstein_basis_1d, make_default_rear_ffd


def _make_subdivided_box(
    x0: float = 0.0,
    x1: float = 2.0,
    y0: float = -0.5,
    y1: float = 0.5,
    z0: float = -0.5,
    z1: float = 0.5,
    nx: int = 8,
    ny: int = 4,
    nz: int = 4,
) -> TriangleMesh:
    """Build a watertight outward-wound, z-symmetric subdivided box TriangleMesh."""
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    zs = np.linspace(z0, z1, nz + 1)
    tris: list[list[list[float]]] = []

    def add_quad(
        p00: list[float], p10: list[float], p11: list[float], p01: list[float]
    ) -> None:
        tris.append([p00, p10, p11])
        tris.append([p00, p11, p01])

    # +y and -y faces
    for i in range(nx):
        for k in range(nz):
            add_quad(
                [xs[i], y1, zs[k]],
                [xs[i], y1, zs[k + 1]],
                [xs[i + 1], y1, zs[k + 1]],
                [xs[i + 1], y1, zs[k]],
            )
            add_quad(
                [xs[i], y0, zs[k]],
                [xs[i + 1], y0, zs[k]],
                [xs[i + 1], y0, zs[k + 1]],
                [xs[i], y0, zs[k + 1]],
            )
    # +z and -z faces
    for i in range(nx):
        for j in range(ny):
            add_quad(
                [xs[i], ys[j], z1],
                [xs[i + 1], ys[j], z1],
                [xs[i + 1], ys[j + 1], z1],
                [xs[i], ys[j + 1], z1],
            )
            add_quad(
                [xs[i], ys[j], z0],
                [xs[i], ys[j + 1], z0],
                [xs[i + 1], ys[j + 1], z0],
                [xs[i + 1], ys[j], z0],
            )
    # +x and -x faces
    for j in range(ny):
        for k in range(nz):
            add_quad(
                [x1, ys[j], zs[k]],
                [x1, ys[j + 1], zs[k]],
                [x1, ys[j + 1], zs[k + 1]],
                [x1, ys[j], zs[k + 1]],
            )
            add_quad(
                [x0, ys[j], zs[k]],
                [x0, ys[j], zs[k + 1]],
                [x0, ys[j + 1], zs[k + 1]],
                [x0, ys[j + 1], zs[k]],
            )
    return TriangleMesh.from_triangles(np.asarray(tris, dtype=np.float64))


def _naive_bernstein_deform(
    points: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    disp: np.ndarray,
) -> np.ndarray:
    """Reference triple-loop Sederberg & Parry (1986) formula for cross-checking."""
    nx_c, ny_c, nz_c, _ = disp.shape
    span = box_max - box_min
    out = points.copy()
    for p_idx in range(points.shape[0]):
        s, t, u = (points[p_idx] - box_min) / span
        if not (
            -1e-12 <= s <= 1.0 + 1e-12
            and -1e-12 <= t <= 1.0 + 1e-12
            and -1e-12 <= u <= 1.0 + 1e-12
        ):
            continue
        s = float(np.clip(s, 0.0, 1.0))
        t = float(np.clip(t, 0.0, 1.0))
        u = float(np.clip(u, 0.0, 1.0))
        acc = np.zeros(3, dtype=np.float64)
        for i in range(nx_c):
            bi = math.comb(nx_c - 1, i) * (s**i) * ((1.0 - s) ** (nx_c - 1 - i))
            for j in range(ny_c):
                bj = math.comb(ny_c - 1, j) * (t**j) * ((1.0 - t) ** (ny_c - 1 - j))
                for k in range(nz_c):
                    bk = math.comb(nz_c - 1, k) * (u**k) * ((1.0 - u) ** (nz_c - 1 - k))
                    acc += (bi * bj * bk) * disp[i, j, k]
        out[p_idx] += acc
    return out


def test_partition_of_unity_and_zero_displacement_identity() -> None:
    ts = np.linspace(0.0, 1.0, 37)
    for n in (2, 3, 4, 5, 6):
        b = _bernstein_basis_1d(ts, n)
        assert np.max(np.abs(b.sum(axis=1) - 1.0)) < 1e-14
        assert b[0, 0] == 1.0 and np.all(b[0, 1:] == 0.0)
        assert b[-1, -1] == 1.0 and np.all(b[-1, :-1] == 0.0)

    box = _make_subdivided_box()
    lattice = FFDLattice3D((1.0, -0.6, -0.6), (2.1, 0.6, 0.6), n_cp=(4, 3, 3))
    zero_disp = np.zeros((4, 3, 3, 3), dtype=np.float64)
    deformed = lattice.deform_mesh(box, zero_disp)
    assert np.array_equal(deformed.vertices, box.vertices)


def test_rigid_translation_invariance_and_outside_box_bit_exact() -> None:
    rng = np.random.default_rng(7)
    lattice = FFDLattice3D((1.0, -0.6, -0.6), (2.1, 0.6, 0.6), n_cp=(4, 3, 3))
    pts_in = np.column_stack(
        [rng.uniform(1.01, 2.09, 80), rng.uniform(-0.55, 0.55, 80), rng.uniform(-0.55, 0.55, 80)]
    )
    pts_out = np.column_stack(
        [rng.uniform(-0.5, 0.99, 60), rng.uniform(-0.55, 0.55, 60), rng.uniform(-0.55, 0.55, 60)]
    )
    shift = np.array([0.13, -0.07, 0.05], dtype=np.float64)
    disp = np.broadcast_to(shift, (4, 3, 3, 3)).copy()

    moved_in = lattice.deform_points(pts_in, disp)
    moved_out = lattice.deform_points(pts_out, disp)
    assert np.max(np.abs((moved_in - pts_in) - shift[None, :])) < 1e-13
    assert np.array_equal(moved_out, pts_out)


def test_c0_and_c1_boundary_continuity() -> None:
    box = _make_subdivided_box(x0=0.0, x1=2.0, nx=20, ny=4, nz=4)
    lattice = FFDLattice3D((1.0, -0.6, -0.6), (2.0, 0.6, 0.6), n_cp=(4, 2, 2))

    # C0: fixing i=0 guarantees zero displacement at s=0 (x=1.0), non-zero slope allowed.
    param_c0 = FFDParameterization(
        lattice, box, max_disp=(0.0, 0.15, 0.10), fixed_i=(0,), active_axes=("y",), z_symmetric=True
    )
    z_c0 = np.ones(param_c0.n_params, dtype=np.float64)
    disp_c0 = param_c0.params_to_displacements(z_c0)
    seam_pts = np.array([[1.0, 0.5, 0.0], [1.0, -0.5, 0.3], [1.0, 0.2, -0.4]])
    assert np.max(np.abs(lattice.deform_points(seam_pts, disp_c0) - seam_pts)) == 0.0

    # C1: fixing i=(0, 1) guarantees both zero displacement AND zero d(dy)/dx at s=0+.
    param_c1 = FFDParameterization(
        lattice,
        box,
        max_disp=(0.0, 0.15, 0.10),
        fixed_i=(0, 1),
        active_axes=("y", "z"),
        z_symmetric=True,
    )
    z_c1 = np.linspace(-0.8, 0.9, param_c1.n_params)
    disp_c1 = param_c1.params_to_displacements(z_c1)
    eps = 1e-5
    p0 = np.array([[1.0, 0.5, 0.25], [1.0, -0.5, -0.25]])
    p_eps = p0 + np.array([eps, 0.0, 0.0])
    d0 = lattice.deform_points(p0, disp_c1) - p0
    d_eps = lattice.deform_points(p_eps, disp_c1) - p_eps
    slope = (d_eps - d0) / eps
    assert np.max(np.abs(d0)) == 0.0
    assert np.max(np.abs(slope)) < 1e-5

    # Vertices strictly upstream of x=1.0 stay bit-level untouched on deformed mesh.
    deformed, _ = param_c1.deform(z_c1)
    front_mask = box.vertices[:, :, 0] < 1.0 - 1e-12
    assert np.array_equal(deformed.vertices[front_mask], box.vertices[front_mask])


def test_z_symmetry_even_and_odd_control_grids() -> None:
    box = _make_subdivided_box(x0=0.0, x1=2.0, z0=-0.5, z1=0.5)
    for nz_cp in (2, 3, 4):
        lattice = FFDLattice3D((1.0, -0.6, -0.6), (2.0, 0.6, 0.6), n_cp=(4, 2, nz_cp))
        param = FFDParameterization(
            lattice, box, max_disp=(0.08, 0.12, 0.10), fixed_i=(0, 1), z_symmetric=True
        )
        rng = np.random.default_rng(100 + nz_cp)
        z = rng.uniform(-1.0, 1.0, size=param.n_params)
        disp = param.params_to_displacements(z)
        for k in range(nz_cp):
            km = nz_cp - 1 - k
            assert np.array_equal(disp[:, :, k, :2], disp[:, :, km, :2])
            assert np.array_equal(disp[:, :, k, 2], -disp[:, :, km, 2])
        if nz_cp % 2 == 1:
            mid = nz_cp // 2
            assert np.all(disp[:, :, mid, 2] == 0.0)

        # Verify exact z-mirror symmetry of the FFD mapping on arbitrary points & mesh vertices.
        pts = np.column_stack(
            [rng.uniform(1.0, 2.0, 50), rng.uniform(-0.5, 0.5, 50), rng.uniform(0.01, 0.5, 50)]
        )
        pts_mir = pts * np.array([1.0, 1.0, -1.0])
        out_pos = lattice.deform_points(pts, disp)
        out_neg = lattice.deform_points(pts_mir, disp)
        assert np.max(np.abs(out_neg - out_pos * np.array([1.0, 1.0, -1.0]))) < 1e-14

        deformed, face_disp = param.deform(z)
        uniq = np.unique(np.round(deformed.vertices.reshape(-1, 3), 12), axis=0)
        assert abs(float(uniq[:, 2].mean())) < 1e-12
        assert face_disp.shape == (box.n_triangles,)
        assert np.all(face_disp >= 0.0)


def test_precomputed_matches_naive_bernstein_and_large_lattice_fallback() -> None:
    rng = np.random.default_rng(42)
    box = _make_subdivided_box(x0=0.0, x1=2.0, nx=6, ny=3, nz=3)
    bmin = np.array([0.8, -0.6, -0.6])
    bmax = np.array([2.1, 0.6, 0.6])

    # Small lattice (uses flattened BLAS basis matrix path).
    lat_small = FFDLattice3D(bmin, bmax, n_cp=(4, 3, 3))
    disp_small = rng.uniform(-0.04, 0.04, size=(4, 3, 3, 3))
    deformed = lat_small.deform_mesh(box, disp_small)
    ref_verts = _naive_bernstein_deform(box.vertices.reshape(-1, 3), bmin, bmax, disp_small)
    assert np.max(np.abs(deformed.vertices.reshape(-1, 3) - ref_verts)) < 1e-13

    # Large lattice (>256 control points, uses 3-step factored einsum fallback).
    lat_large = FFDLattice3D(bmin, bmax, n_cp=(7, 7, 6))
    disp_large = rng.uniform(-0.01, 0.01, size=(7, 7, 6, 3))
    bound_large = lat_large.bind(box)
    assert bound_large.basis_matrix is None
    deformed_l, _ = bound_large.deform(disp_large)
    direct_l = lat_large.deform_points(box.vertices, disp_large)
    assert np.max(np.abs(deformed_l.vertices - direct_l)) < 1e-13


def test_mesh_folding_and_negative_volume_rejection() -> None:
    box = _make_subdivided_box(x0=0.0, x1=2.0, y0=-0.5, y1=0.5, z0=-0.5, z1=0.5, nx=6, ny=3, nz=3)
    lattice = FFDLattice3D((0.0, -0.5, -0.5), (2.0, 0.5, 0.5), n_cp=(2, 2, 2))
    # Swap top (j=1) and bottom (j=0) control planes to turn the box inside out.
    disp_invert = np.zeros((2, 2, 2, 3), dtype=np.float64)
    disp_invert[:, 0, :, 1] = +1.5
    disp_invert[:, 1, :, 1] = -1.5
    with pytest.raises(ValueError, match="volume|folded"):
        lattice.deform_mesh(box, disp_invert, check_valid=True)

    # Collapse a face into zero-area degenerate triangles.
    disp_collapse = np.zeros((2, 2, 2, 3), dtype=np.float64)
    disp_collapse[:, 0, :, 1] = +0.5
    disp_collapse[:, 1, :, 1] = -0.5
    with pytest.raises(ValueError):
        lattice.deform_mesh(box, disp_collapse, check_valid=True)


def test_fastback_preset_and_default_rear_ffd() -> None:
    body, stilts = make_fastback_body_meshes(slant_deg=25.0)
    assert body.volume > 0.0 and stilts.volume > 0.0
    assert abs(float(body.centroids[:, 2].mean())) < 1e-12
    assert abs(float(stilts.centroids[:, 2].mean())) < 1e-12

    ffd = make_default_rear_ffd(body)
    assert ffd.n_params == 8
    assert ffd.z_symmetric is True
    assert ffd.control_points().shape == (4, 2, 2, 3)

    z = np.array([-0.4, 0.3, -0.3, -0.3, 0.6, -0.4, 0.4, -0.5], dtype=np.float64)
    deformed, face_disp = ffd.deform(z)
    assert deformed.n_triangles == body.n_triangles
    assert deformed.volume > 0.0
    assert abs(float(deformed.centroids[:, 2].mean())) < 1e-12
    assert face_disp.max() > 0.0
    # Front half of body (upstream of FFD box) stays bit-exact unchanged.
    front = body.vertices[:, :, 0] < ffd.lattice.box_min[0] - 1e-12
    assert np.any(front)
    assert np.array_equal(deformed.vertices[front], body.vertices[front])
