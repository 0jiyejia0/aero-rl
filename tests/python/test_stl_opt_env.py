"""Unit tests for STLShapeOptEnv: CPU/CUDA check_env, Bouzidi, custom STL, DLPack, and VTK."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from aero_rl import (
    BoundaryCondition,
    FFDLattice3D,
    FFDParameterization,
    STLShapeOptEnv,
    TriangleMesh,
    available_backends,
)


def _tiny_env(
    *,
    backend: str = "cpu",
    use_curved_boundary: bool = True,
    action_mode: str = "delta",
    objective: str = "aero_balance",
    randomize_init: bool = False,
    render_mode: str | None = None,
) -> STLShapeOptEnv:
    return STLShapeOptEnv(
        nx=48,
        ny=20,
        nz=22,
        target_length=18.0,
        stilt_diameter=0.10,
        u_inlet=0.05,
        reynolds=80.0,
        smagorinsky_cs=0.14,
        sponge_width=6,
        sponge_strength=0.4,
        use_curved_boundary=use_curved_boundary,
        action_mode=action_mode,  # type: ignore[arg-type]
        objective=objective,  # type: ignore[arg-type]
        warmup_steps=10,
        n_substeps=6,
        force_avg_window=4,
        force_sample_stride=2,
        max_steps=3,
        margin=2,
        backend=backend,
        randomize_init=randomize_init,
        render_mode=render_mode,  # type: ignore[arg-type]
    )


def _make_ellipsoid_mesh(rx: float = 7.0, ry: float = 3.0, rz: float = 3.0) -> TriangleMesh:
    """Watertight z-symmetric ellipsoid centered at origin for non-ground-effect STL testing."""
    n_lat, n_lon = 10, 16
    thetas = np.linspace(0.0, np.pi, n_lat + 1)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    tris: list[list[list[float]]] = []

    def pt(th: float, ph: float) -> list[float]:
        return [
            rx * float(np.cos(th)),
            ry * float(np.sin(th) * np.cos(ph)),
            rz * float(np.sin(th) * np.sin(ph)),
        ]

    for i in range(n_lat):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            p00, p10 = pt(thetas[i], phis[j]), pt(thetas[i + 1], phis[j])
            p11, p01 = pt(thetas[i + 1], phis[jn]), pt(thetas[i], phis[jn])
            if i > 0:
                tris.append([p00, p10, p01])
            if i < n_lat - 1:
                tris.append([p10, p11, p01])
    return TriangleMesh.from_triangles(np.asarray(tris, dtype=np.float64))


@pytest.mark.parametrize("backend", available_backends())
@pytest.mark.parametrize("use_curved", [True, False])
def test_check_env_cpu_and_cuda_curved_and_staircase(backend: str, use_curved: bool) -> None:
    env = _tiny_env(backend=backend, use_curved_boundary=use_curved, action_mode="delta")
    check_env(env, skip_render_check=True)

    obs, info = env.reset(seed=11)
    assert info["use_curved_boundary"] is use_curved
    assert (info["curved_links"] > 0) is use_curved
    assert info["cd"] > 0.0
    assert np.isfinite(info["cl"]) and np.isfinite(info["cmz"])
    assert abs(info["cs"]) < 1e-4

    # Snapshot reset determinism after a non-zero topology-changing FFD step.
    act = np.full(env.action_space.shape, 0.3, dtype=np.float32)
    obs_s1, rew_s1, term, trunc, info_s1 = env.step(act)
    assert not term and not trunc
    assert np.isfinite(rew_s1) and info_s1["geometry_valid"] is True
    assert not np.array_equal(obs_s1["ffd_params"], obs["ffd_params"])

    obs_r2, info_r2 = env.reset(seed=11)
    for key in obs:
        assert np.array_equal(obs[key], obs_r2[key])
    assert info_r2["step_count"] == info["step_count"]
    assert info_r2["cd"] == info["cd"]


def test_absolute_action_mode_and_render() -> None:
    env = _tiny_env(
        backend="cpu", action_mode="absolute", objective="drag", render_mode="rgb_array"
    )
    check_env(env, skip_render_check=True)
    _, _ = env.reset(seed=3)
    target_z = np.array([0.0, 0.0, 0.2, -0.2, 0.2, -0.2, 0.2, -0.2], dtype=np.float32)
    obs, _, _, _, info = env.step(target_z)
    assert np.allclose(obs["ffd_params"], target_z, atol=1e-6)
    assert info["geometry_valid"] is True

    frame = env.render()
    assert frame is not None and frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8


def test_custom_free_slip_stl_and_custom_ffd() -> None:
    # Build a free-stream ellipsoid placed at tunnel center with ChannelFreeSlip + custom FFD.
    nx, ny, nz = 48, 22, 22
    raw = _make_ellipsoid_mesh(rx=7.0, ry=3.0, rz=3.0)
    placed = raw.transform(translate=(16.0, 0.5 * (ny - 1), 0.5 * (nz - 1)))
    lattice = FFDLattice3D(
        (placed.bounds_min[0] + 6.0, placed.bounds_min[1] - 0.1, placed.bounds_min[2] - 0.1),
        (placed.bounds_max[0] + 0.1, placed.bounds_max[1] + 0.1, placed.bounds_max[2] + 0.1),
        n_cp=(3, 2, 2),
    )
    ffd = FFDParameterization(
        lattice, placed, max_disp=(0.0, 0.8, 0.8), fixed_i=(0,), active_axes=("y", "z")
    )
    env = STLShapeOptEnv(
        nx=nx,
        ny=ny,
        nz=nz,
        u_inlet=0.05,
        reynolds=60.0,
        smagorinsky_cs=0.12,
        sponge_width=6,
        sponge_strength=0.4,
        boundary=BoundaryCondition.ChannelFreeSlip,
        ffd=ffd,
        objective="lift_to_drag",
        warmup_steps=10,
        n_substeps=6,
        force_avg_window=4,
        force_sample_stride=2,
        max_steps=3,
        margin=2,
        backend="cpu",
    )
    check_env(env, skip_render_check=True)
    _, info0 = env.reset(seed=5)
    assert info0["cd"] > 0.0
    assert abs(info0["cl"]) < 1e-3 and abs(info0["cs"]) < 1e-3


def test_volume_penalty_and_invalid_geometry_safe_rollback() -> None:
    common = dict(
        nx=48,
        ny=20,
        nz=22,
        target_length=18.0,
        stilt_diameter=0.10,
        u_inlet=0.05,
        reynolds=80.0,
        smagorinsky_cs=0.14,
        sponge_width=6,
        sponge_strength=0.4,
        action_mode="absolute",
        warmup_steps=40,
        n_substeps=10,
        force_avg_window=6,
        force_sample_stride=2,
        max_steps=4,
        margin=2,
        backend="cpu",
    )
    env_pen = STLShapeOptEnv(min_volume_ratio=0.99, volume_penalty_weight=50.0, **common)
    env_free = STLShapeOptEnv(min_volume_ratio=0.50, volume_penalty_weight=50.0, **common)
    env_pen.reset(seed=0)
    env_free.reset(seed=0)

    # 1. Push diffuser below road clearance (min_body_y=0.5) -> safe rollback, no crash.
    bad_act = np.array([-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    obs_bad, rew_bad, term, _, info_bad = env_pen.step(bad_act)
    assert not term
    assert info_bad["geometry_valid"] is False
    assert "geometry_error" in info_bad
    assert rew_bad == pytest.approx(-5.0)
    assert np.allclose(obs_bad["ffd_params"], 0.0)

    # 2. Shrink rear volume smoothly -> volume penalty strictly lowers reward vs unconstrained env.
    shrink_act = np.array([+0.5, -0.5, -0.5, -0.5, +0.6, -0.6, -0.6, -0.6], dtype=np.float32)
    _, rew_sh, term_sh, _, info_sh = env_pen.step(shrink_act)
    _, rew_free, _, _, info_free = env_free.step(shrink_act)
    assert not term_sh
    assert info_sh["geometry_valid"] is True
    assert info_sh["volume_ratio"] < 0.99
    assert info_sh["cd"] == pytest.approx(info_free["cd"], abs=1e-6)
    expected_pen = 50.0 * (0.99 - info_sh["volume_ratio"])
    assert rew_free - rew_sh == pytest.approx(expected_pen, abs=1e-5)


@pytest.mark.parametrize("backend", available_backends())
def test_dlpack_flow_gpu_tensor(backend: str) -> None:
    torch = pytest.importorskip("torch")
    env = _tiny_env(backend=backend, use_curved_boundary=True)
    env.reset(seed=2)
    tensor = env.flow_gpu_tensor()
    assert tuple(tensor.shape) == (4, 22, 20, 48)
    assert tensor.dtype == torch.float32
    assert torch.all(torch.isfinite(tensor))
    if backend == "cuda":
        assert tensor.is_cuda
    else:
        assert tensor.device.type == "cpu"


def test_export_vtk_readable_by_pyvista(tmp_path: Path) -> None:
    pv = pytest.importorskip("pyvista")
    env = _tiny_env(backend="cpu", use_curved_boundary=True, action_mode="absolute")
    env.reset(seed=9)
    env.step(np.array([0.3, -0.2, -0.2, -0.2, 0.4, -0.3, -0.3, -0.3], dtype=np.float32))
    vti_path, vtp_path = env.export_vtk(tmp_path, prefix="car_test")
    assert vti_path.exists() and vtp_path.exists()

    grid = pv.read(str(vti_path))
    assert "velocity" in grid.point_data and "q_criterion" in grid.point_data
    surf = pv.read(str(vtp_path))
    assert "Cp" in surf.cell_data
    assert "disp_mag" in surf.cell_data
    assert "body_id" in surf.cell_data
    assert float(np.max(surf.cell_data["disp_mag"])) > 0.0
    assert set(np.unique(surf.cell_data["body_id"]).tolist()) == {1, 2}


def test_import_aero_rl_has_zero_heavy_dependencies() -> None:
    code = (
        "import sys, aero_rl; "
        "heavy = {'scipy', 'trimesh', 'torch', 'matplotlib', 'PIL', 'pyvista', "
        "'stable_baselines3'}; "
        "loaded = sorted(heavy & set(sys.modules)); "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
