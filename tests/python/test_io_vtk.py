"""Unit tests for zero-dependency VTK XML (.vti/.vtp) exporters with PyVista read-back."""

from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    TriangleMesh,
    create_solver,
    cylinder_mask,
    export_solver_vti,
    export_vti,
    export_vtp,
    sphere_mask,
)


def _unit_tetrahedron() -> TriangleMesh:
    v = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        dtype=np.float64,
    )
    tris = np.array(
        [[v[0], v[2], v[1]], [v[0], v[1], v[3]], [v[1], v[2], v[3]], [v[2], v[0], v[3]]],
        dtype=np.float64,
    )
    return TriangleMesh.from_triangles(tris)


def test_import_aero_rl_has_no_heavy_deps() -> None:
    code = (
        "import sys, aero_rl; "
        "banned = {'pyvista', 'vtk', 'trimesh', 'matplotlib', 'PIL', 'torch'}; "
        "loaded = banned & set(sys.modules); "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_export_vti_2d_and_3d_xml_and_pyvista_readback(tmp_path: Path) -> None:
    # 1. 2D scalar + 2-component vector auto-promoted to nz=1, 3-component VTK vector.
    ny2, nx2 = 8, 12
    rho2 = np.linspace(0.98, 1.02, ny2 * nx2, dtype=np.float32).reshape(ny2, nx2)
    ux2 = np.linspace(0.01, 0.08, ny2 * nx2, dtype=np.float32).reshape(ny2, nx2)
    uy2 = np.linspace(-0.02, 0.02, ny2 * nx2, dtype=np.float32).reshape(ny2, nx2)
    vti2 = export_vti(
        tmp_path / "field_2d.vti",
        scalars={"rho": rho2},
        vectors={"velocity": (ux2, uy2)},
        spacing=(0.5, 0.5, 1.0),
        origin=(-1.0, 0.0, 0.0),
    )
    root2 = ET.parse(vti2).getroot()
    assert root2.tag == "VTKFile"
    assert root2.attrib["type"] == "ImageData"
    assert root2.attrib["header_type"] == "UInt32"

    # 2. 3D scalars (float32 + uint8) + 3-component vector.
    nz, ny, nx = 6, 7, 10
    rng = np.random.default_rng(42)
    rho3 = rng.uniform(0.95, 1.05, size=(nz, ny, nx)).astype(np.float32)
    mask3 = (rng.random(size=(nz, ny, nx)) > 0.85).astype(np.uint8) * np.uint8(2)
    ux3 = rng.uniform(-0.05, 0.10, size=(nz, ny, nx)).astype(np.float32)
    uy3 = rng.uniform(-0.03, 0.03, size=(nz, ny, nx)).astype(np.float32)
    uz3 = rng.uniform(-0.02, 0.02, size=(nz, ny, nx)).astype(np.float32)
    vti3 = export_vti(
        tmp_path / "field_3d.vti",
        scalars={"rho": rho3, "mask": mask3},
        vectors={"velocity": (ux3, uy3, uz3)},
        spacing=(1.0, 2.0, 0.5),
        origin=(1.0, -2.0, 3.0),
    )

    pv = pytest.importorskip("pyvista")
    img2 = pv.read(vti2)
    assert img2.dimensions == (nx2, ny2, 1)
    np.testing.assert_allclose(img2.spacing, (0.5, 0.5, 1.0), atol=1e-6)
    np.testing.assert_allclose(img2.origin, (-1.0, 0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(img2.point_data["rho"], rho2.ravel(order="C"), atol=1e-6)
    expected_v2 = np.column_stack([ux2.ravel(), uy2.ravel(), np.zeros(ny2 * nx2, dtype=np.float32)])
    np.testing.assert_allclose(img2.point_data["velocity"], expected_v2, atol=1e-6)

    img3 = pv.read(vti3)
    assert img3.dimensions == (nx, ny, nz)
    np.testing.assert_allclose(img3.spacing, (1.0, 2.0, 0.5), atol=1e-6)
    np.testing.assert_allclose(img3.origin, (1.0, -2.0, 3.0), atol=1e-6)
    np.testing.assert_allclose(img3.point_data["rho"], rho3.ravel(order="C"), atol=1e-6)
    np.testing.assert_array_equal(img3.point_data["mask"], mask3.ravel(order="C"))
    expected_v3 = np.column_stack([ux3.ravel(), uy3.ravel(), uz3.ravel()])
    np.testing.assert_allclose(img3.point_data["velocity"], expected_v3, atol=1e-6)


def test_export_solver_vti_2d_and_3d(tmp_path: Path) -> None:
    # 2D solver export
    cfg2 = SolverConfig(nx=24, ny=12, nu=0.02, u_inlet=0.05)
    s2 = create_solver("cpu", cfg2)
    m2 = cylinder_mask(24, 12, cx=8.0, cy=5.5, radius=2.0)
    s2.set_obstacle_mask(m2)
    s2.reset()
    s2.step(10)
    p2 = export_solver_vti(tmp_path / "solver_2d.vti", s2, mask=m2, include_vorticity=True)

    # 3D solver export
    cfg3 = SolverConfig(
        nx=16,
        ny=10,
        nz=10,
        nu=0.025,
        u_inlet=0.05,
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelMovingGround,
    )
    s3 = create_solver("cpu", cfg3)
    m3 = sphere_mask(16, 10, 10, cx=6.0, cy=4.5, cz=4.5, radius=2.0, margin=1)
    s3.set_obstacle_mask(m3)
    s3.reset()
    s3.step(10)
    p3 = export_solver_vti(tmp_path / "solver_3d.vti", s3, mask=m3, include_vorticity=True)

    pv = pytest.importorskip("pyvista")
    d2 = pv.read(p2)
    assert d2.dimensions == (24, 12, 1)
    assert {"rho", "cp", "mask", "omega_z", "velocity"} <= set(d2.point_data.keys())
    np.testing.assert_allclose(d2.point_data["rho"], s2.density().ravel(), atol=1e-6)

    d3 = pv.read(p3)
    assert d3.dimensions == (16, 10, 10)
    expected_keys = {
        "rho",
        "cp",
        "mask",
        "omega_x",
        "omega_y",
        "omega_z",
        "q_criterion",
        "velocity",
    }
    assert expected_keys <= set(d3.point_data.keys())
    np.testing.assert_allclose(d3.point_data["rho"], s3.density().ravel(), atol=1e-6)
    assert np.all(np.isfinite(d3.point_data["q_criterion"]))


def test_export_vtp_mesh_and_scalars_pyvista_readback(tmp_path: Path) -> None:
    mesh = _unit_tetrahedron()
    cp = np.array([1.0, -0.45, -0.25, 0.15], dtype=np.float32)
    body_id = np.array([1, 1, 2, 2], dtype=np.uint8)
    elev = mesh.vertices[:, :, 1].astype(np.float32)

    vtp_path = export_vtp(
        tmp_path / "surface.vtp",
        mesh,
        cell_scalars={"Cp": cp, "body_id": body_id},
        point_scalars={"elevation": elev},
    )
    root = ET.parse(vtp_path).getroot()
    assert root.tag == "VTKFile"
    assert root.attrib["type"] == "PolyData"
    assert root.attrib["header_type"] == "UInt32"

    pv = pytest.importorskip("pyvista")
    poly = pv.read(vtp_path)
    assert poly.n_points == 3 * mesh.n_triangles
    assert poly.n_cells == mesh.n_triangles
    np.testing.assert_allclose(poly.points, mesh.vertices.reshape(-1, 3), atol=1e-6)
    np.testing.assert_allclose(poly.cell_data["Cp"], cp, atol=1e-6)
    np.testing.assert_array_equal(poly.cell_data["body_id"], body_id)
    np.testing.assert_allclose(poly.point_data["elevation"], elev.ravel(), atol=1e-6)
