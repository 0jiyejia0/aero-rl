"""Unit tests for zero-dependency STL I/O, vectorized 3D voxelization, and surface Cp sampling."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    TriangleMesh,
    create_solver,
    load_stl,
    place_mesh_in_tunnel,
    sample_surface_cp,
    save_stl_binary,
    voxelize_assembly,
    voxelize_mesh,
)


def _make_box_mesh(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> TriangleMesh:
    c = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    # 12 outward-wound right-hand triangles covering all 6 faces of the box.
    faces = [
        (0, 2, 1),
        (0, 3, 2),  # z = z0 (-z)
        (4, 5, 6),
        (4, 6, 7),  # z = z1 (+z)
        (0, 1, 5),
        (0, 5, 4),  # y = y0 (-y)
        (3, 7, 6),
        (3, 6, 2),  # y = y1 (+y)
        (0, 4, 7),
        (0, 7, 3),  # x = x0 (-x)
        (1, 2, 6),
        (1, 6, 5),  # x = x1 (+x)
    ]
    tris = np.array([[c[a], c[b], c[d]] for a, b, d in faces], dtype=np.float64)
    return TriangleMesh.from_triangles(tris)


def _make_uv_sphere_mesh(
    cx: float, cy: float, cz: float, radius: float, n_lat: int = 20, n_lon: int = 36
) -> TriangleMesh:
    thetas = np.linspace(0.0, np.pi, n_lat + 1)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon + 1)
    tris: list[list[list[float]]] = []

    def pt(th: float, ph: float) -> list[float]:
        # z-axis is the symmetry pole so triangulation is strictly z-mirror symmetric.
        st = math.sin(th)
        return [
            cx + radius * st * math.cos(ph),
            cy + radius * st * math.sin(ph),
            cz + radius * math.cos(th),
        ]

    for i in range(n_lat):
        th0, th1 = float(thetas[i]), float(thetas[i + 1])
        for j in range(n_lon):
            ph0, ph1 = float(phis[j]), float(phis[j + 1])
            p00, p01, p10, p11 = pt(th0, ph0), pt(th0, ph1), pt(th1, ph0), pt(th1, ph1)
            if i > 0:
                tris.append([p00, p10, p01])
            if i < n_lat - 1:
                tris.append([p01, p10, p11])
    return TriangleMesh.from_triangles(np.asarray(tris, dtype=np.float64))


def test_stl_binary_ascii_and_solid_header_disambiguation(tmp_path: Path) -> None:
    box = _make_box_mesh(0.0, 2.0, 0.0, 3.0, 0.0, 4.0)
    assert math.isclose(box.volume, 24.0, rel_tol=1e-12)

    # Critical regression test: Binary STL whose 80-byte header starts with "solid ".
    bin_path = tmp_path / "binary_with_solid_header.stl"
    save_stl_binary(box, bin_path, header="solid deceptive_binary_header")
    loaded_bin = load_stl(bin_path)
    assert loaded_bin.n_triangles == box.n_triangles
    np.testing.assert_allclose(loaded_bin.vertices, box.vertices, atol=1e-6)
    np.testing.assert_allclose(loaded_bin.normals, box.normals, atol=1e-6)

    # ASCII STL containing a zero-normal facet and a degenerate zero-area facet.
    ascii_lines = ["solid unit_box"]
    for i in range(box.n_triangles):
        n = (0.0, 0.0, 0.0) if i == 0 else tuple(box.normals[i])
        ascii_lines.append(f"  facet normal {n[0]:.8g} {n[1]:.8g} {n[2]:.8g}")
        ascii_lines.append("    outer loop")
        for v in box.vertices[i]:
            ascii_lines.append(f"      vertex {v[0]:.8g} {v[1]:.8g} {v[2]:.8g}")
        ascii_lines.append("    endloop")
        ascii_lines.append("  endfacet")
    # Append one degenerate zero-area triangle that must be dropped silently.
    ascii_lines.extend(
        [
            "  facet normal 0 0 1",
            "    outer loop",
            "      vertex 0 0 0",
            "      vertex 1 0 0",
            "      vertex 0 0 0",
            "    endloop",
            "  endfacet",
            "endsolid unit_box",
        ]
    )
    ascii_path = tmp_path / "ascii_box.stl"
    ascii_path.write_text("\n".join(ascii_lines) + "\n", encoding="utf-8")
    loaded_ascii = load_stl(ascii_path)
    assert loaded_ascii.n_triangles == box.n_triangles
    # Zero normal on facet 0 was recomputed via right-hand rule.
    np.testing.assert_allclose(loaded_ascii.normals[0], box.normals[0], atol=1e-12)
    np.testing.assert_allclose(loaded_ascii.vertices, box.vertices, atol=1e-7)


def test_transform_and_projected_area_nonconvex_union() -> None:
    box = _make_box_mesh(0.0, 2.0, 0.0, 3.0, 0.0, 4.0)
    assert math.isclose(box.projected_area("x"), 12.0, rel_tol=1e-6)
    assert math.isclose(box.projected_area("y"), 8.0, rel_tol=1e-6)
    assert math.isclose(box.projected_area("z"), 6.0, rel_tol=1e-6)

    # Two identical boxes aligned along +x: rear box is fully occluded, so union == 12.0 (not 24).
    rear_box = box.transform(translate=(5.0, 0.0, 0.0))
    merged = TriangleMesh.merge([box, rear_box])
    assert math.isclose(merged.projected_area("x"), 12.0, rel_tol=1e-6)
    assert math.isclose(merged.projected_area("y"), 16.0, rel_tol=5e-3)

    # Anisotropic scale + rotation preserves unit normals and scales volume accurately.
    xformed = box.transform(scale=(1.5, 2.0, 0.5), rotate_deg=(15.0, -20.0, 30.0))
    assert math.isclose(xformed.volume, box.volume * 1.5, rel_tol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(xformed.normals, axis=1), 1.0, atol=1e-12)


def test_voxelization_box_prism_sphere_holes_and_symmetry() -> None:
    # 1. Axis-aligned box on voxel cell faces [i - 0.5, i + 0.5]: exact volume and zero cavities.
    box = _make_box_mesh(5.5, 13.5, 3.5, 9.5, 4.5, 12.5)
    mask_box = voxelize_mesh(box, 24, 18, 20, body_id=3, margin=2)
    assert mask_box.dtype == np.uint8 and mask_box.flags["C_CONTIGUOUS"]
    assert set(np.unique(mask_box)) == {0, 3}
    assert int(np.count_nonzero(mask_box)) == 8 * 6 * 8
    assert np.all(mask_box[5:13, 4:10, 6:14] == 3)

    # 2. Tilted prism: watertight volume accuracy and zero interior fluid holes.
    prism = _make_box_mesh(-5.0, 5.0, -3.0, 3.0, -4.0, 4.0).transform(
        rotate_deg=(18.0, 22.0, -15.0), translate=(16.0, 14.0, 14.0)
    )
    mask_prism = voxelize_mesh(prism, 32, 28, 28, body_id=1, margin=1)
    assert abs(float(np.count_nonzero(mask_prism)) - prism.volume) / prism.volume < 0.03
    # Verify no single-voxel air pockets trapped inside the rotated solid.
    solid = mask_prism != 0
    enclosed_fluid = (
        (~solid[1:-1, 1:-1, 1:-1])
        & solid[:-2, 1:-1, 1:-1]
        & solid[2:, 1:-1, 1:-1]
        & solid[1:-1, :-2, 1:-1]
        & solid[1:-1, 2:, 1:-1]
        & solid[1:-1, 1:-1, :-2]
        & solid[1:-1, 1:-1, 2:]
    )
    assert not np.any(enclosed_fluid)

    # 3. Centered sphere: bit-exact z-mirror symmetry and accurate volume.
    nz, ny, nx = 28, 28, 32
    r = 7.0
    sphere = _make_uv_sphere_mesh(15.5, 13.5, 0.5 * (nz - 1), r, n_lat=28, n_lon=48)
    mask_sph = voxelize_mesh(sphere, nx, ny, nz, body_id=1, margin=2)
    assert np.array_equal(mask_sph, mask_sph[::-1, :, :])
    exact_vol = (4.0 / 3.0) * math.pi * (r**3)
    assert abs(float(np.count_nonzero(mask_sph)) - sphere.volume) / sphere.volume < 0.02
    assert abs(float(np.count_nonzero(mask_sph)) - exact_vol) / exact_vol < 0.025

    # 4. allow_ground_touch enforces 5 non-ground faces while allowing y = 0 contact.
    ground_box = _make_box_mesh(6.0, 12.0, 0.0, 5.0, 6.0, 12.0)
    with pytest.raises(ValueError, match="all 6 faces"):
        voxelize_mesh(ground_box, 20, 16, 18, margin=1, allow_ground_touch=False)
    mask_ground = voxelize_mesh(ground_box, 20, 16, 18, margin=1, allow_ground_touch=True)
    assert mask_ground[:, 0, :].any()
    top_touch = _make_box_mesh(6.0, 12.0, 11.0, 16.0, 6.0, 12.0)
    with pytest.raises(ValueError, match="5 non-ground faces"):
        voxelize_mesh(top_touch, 20, 16, 18, margin=1, allow_ground_touch=True)


def test_assembly_placement_and_body_wrenches_integration() -> None:
    # Build two-part assembly: main body (id=1) resting on two ground-touching stilts (id=2).
    raw_body = _make_box_mesh(0.0, 1.0, 0.2, 0.6, -0.25, 0.25)
    leg_l = _make_box_mesh(0.2, 0.4, 0.0, 0.24, -0.20, -0.08)
    leg_r = _make_box_mesh(0.2, 0.4, 0.0, 0.24, 0.08, 0.20)
    raw_stilts = TriangleMesh.merge([leg_l, leg_r])
    raw_full = TriangleMesh.merge([raw_body, raw_stilts])

    nx, ny, nz = 32, 16, 16
    placement = place_mesh_in_tunnel(
        raw_full, nx, ny, nz, target_length=10.0, x_front=8.0, ground_clearance=0.0
    )
    placed_body = placement.apply(raw_body)
    placed_stilts = placement.apply(raw_stilts)
    # Painter's order: stilts first (id=2), body second (id=1) cleanly claims the overlap.
    mask = voxelize_assembly(
        [(placed_stilts, 2), (placed_body, 1)], nx, ny, nz, margin=1, allow_ground_touch=True
    )
    assert set(np.unique(mask)) == {0, 1, 2}
    assert mask[:, 0, :].any()
    assert np.array_equal(mask, mask[::-1, :, :])

    cfg = SolverConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        nu=0.025,
        u_inlet=0.05,
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelMovingGround,
    )
    solver = create_solver("cpu", cfg)
    solver.set_obstacle_mask(mask)
    solver.reset()
    solver.step(30)
    assert not solver.is_diverged()

    w_tot = solver.compute_wrench(*placement.ref_point)
    parts = solver.compute_body_wrenches(*placement.ref_point)
    assert [p.body_id for p in parts] == [1, 2]
    assert math.isclose(parts[0].wrench.fx + parts[1].wrench.fx, w_tot.fx, abs_tol=1e-11)
    assert math.isclose(parts[0].wrench.mz + parts[1].wrench.mz, w_tot.mz, abs_tol=1e-11)
    # Symmetric assembly on centered z has ~0 side force, roll, and yaw (float32 rounding scale).
    assert abs(w_tot.fz) < 1e-5 and abs(w_tot.mx) < 1e-5 and abs(w_tot.my) < 1e-5


def test_sample_surface_cp_analytical_linear_pressure() -> None:
    nx, ny, nz = 24, 20, 20
    box = _make_box_mesh(8.0, 15.0, 6.0, 13.0, 6.0, 13.0)
    mask = voxelize_mesh(box, nx, ny, nz, body_id=1, margin=2)

    rho0, u_inlet, offset = 1.0, 0.08, 1.35
    ax, ay, az = 1.2e-4, -8.0e-5, 5.0e-5
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    rho = (rho0 + ax * xx + ay * yy + az * zz).astype(np.float32)
    # Poison solid voxels to verify zero solid-cell contamination during fluid-only sampling.
    rho[mask != 0] = np.float32(999.0)

    cp = sample_surface_cp(box, rho, mask, rho0=rho0, u_inlet=u_inlet, offset_cells=offset)
    assert cp.dtype == np.float32 and cp.shape == (box.n_triangles,)
    assert np.all(np.isfinite(cp))

    probe_pts = box.centroids + offset * box.normals
    expected_rho = rho0 + ax * probe_pts[:, 0] + ay * probe_pts[:, 1] + az * probe_pts[:, 2]
    expected_cp = ((expected_rho - rho0) / 3.0) / (0.5 * rho0 * u_inlet * u_inlet)
    np.testing.assert_allclose(cp, expected_cp, atol=2e-4)


def test_include_surface_captures_thin_wings_and_rejects_open_shell_streaks() -> None:
    nx, ny, nz = 32, 20, 24

    # 1. Sub-voxel thin wing (0.2 cells thick, y in [9.15, 9.35]) would vanish under pure parity.
    thin_wing = _make_box_mesh(8.0, 20.0, 9.15, 9.35, 5.0, 18.0)
    with pytest.raises(ValueError, match="empty"):
        voxelize_mesh(thin_wing, nx, ny, nz, body_id=2, margin=1, include_surface=False)

    mask_wing = voxelize_mesh(thin_wing, nx, ny, nz, body_id=2, margin=1, include_surface=True)
    assert set(np.unique(mask_wing)) == {0, 2}
    # Every integer (z, x) inside the wing planform must be solid at y = 9 with zero gaps.
    assert np.all(mask_wing[5:19, 9, 8:21] == 2)
    assert int(np.count_nonzero(mask_wing)) == 14 * 13

    # 2. Tilted 2-triangle zero-thickness plate (e.g., F1 endplate/flap) captured seamlessly.
    p0, p1, p2, p3 = [10.0, 5.2, 6.0], [18.0, 12.2, 6.0], [18.0, 12.2, 16.0], [10.0, 5.2, 16.0]
    sheet = TriangleMesh.from_triangles(np.array([[p0, p1, p2], [p0, p2, p3]], dtype=np.float64))
    mask_sheet = voxelize_mesh(sheet, nx, ny, nz, body_id=1, margin=1, include_surface=True)
    # Continuous across all 11 spanwise slices and all 9 streamwise columns along the diagonal.
    for iz in range(6, 17):
        assert np.count_nonzero(mask_sheet[iz, :, 10:19]) >= 9

    # 3. Open-shell box (missing +x face): 3-axis majority prevents external +x ray streaks.
    full_box = _make_box_mesh(6.5, 14.5, 4.5, 12.5, 5.5, 15.5)
    open_box = TriangleMesh.from_triangles(full_box.vertices[:-2], full_box.normals[:-2])
    mask_open = voxelize_mesh(open_box, nx, ny, nz, body_id=1, margin=1, include_surface=True)
    assert not mask_open[:, :, 16:].any(), "Open-shell mesh leaked +x ray-parity streak."
    assert np.all(mask_open[6:16, 5:13, 7:15] == 1)

    # 4. Multi-part assembly combining solid chassis (id=1) + sub-voxel rear wing (id=2).
    chassis = _make_box_mesh(6.0, 16.0, 4.0, 9.0, 8.0, 15.0)
    rear_wing = _make_box_mesh(17.0, 22.0, 12.1, 12.3, 6.0, 17.0)
    asm = voxelize_assembly(
        [(chassis, 1), (rear_wing, 2)], nx, ny, nz, margin=1, include_surface=True
    )
    assert set(np.unique(asm)) == {0, 1, 2}
    assert np.all(asm[6:18, 12, 17:23] == 2)
