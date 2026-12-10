"""Unit tests for 3D D3Q19 solver bindings, NumPy views, mask validation, and 3D DLPack."""

import gc

import numpy as np
import pytest
from numpy.typing import NDArray

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    DeviceType,
    ForceResult,
    SolverConfig,
    available_backends,
    create_solver,
)

try:
    import torch
except ImportError:  # pragma: no cover - torch is an optional [rl] dependency
    torch = None

HAS_CUDA = "cuda" in available_backends()
HAS_TORCH = torch is not None
HAS_TORCH_CUDA = bool(HAS_TORCH and torch.cuda.is_available())
REQUIRES_CUDA_DLPACK = pytest.mark.skipif(
    not (HAS_CUDA and HAS_TORCH_CUDA),
    reason="Requires CUDA backend and CUDA PyTorch",
)


def _make_sphere_mask(
    nx: int, ny: int, nz: int, cx: float, cy: float, cz: float, radius: float
) -> NDArray[np.uint8]:
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) <= radius**2
    return np.ascontiguousarray(mask, dtype=np.uint8)


def test_3d_config_force_result_and_2d_velocity_z_error() -> None:
    # Backward-compatible positional construction for both SolverConfig and ForceResult.
    cfg_2d_pos = SolverConfig(32, 20, 0.03, 0.05)
    assert cfg_2d_pos.nx == 32 and cfg_2d_pos.ny == 20 and cfg_2d_pos.nz == 1
    assert cfg_2d_pos.nu == pytest.approx(0.03)

    cfg_3d = SolverConfig(nx=24, ny=16, nz=16, nu=0.03, u_inlet=0.05)
    assert cfg_3d.nz == 16 and "nz=16" in repr(cfg_3d)

    f2 = ForceResult(1.5, -0.25)
    assert f2.fx == pytest.approx(1.5) and f2.fy == pytest.approx(-0.25) and f2.fz == 0.0
    f3 = ForceResult(1.5, -0.25, 0.75)
    assert f3.fz == pytest.approx(0.75) and "fz=" in repr(f3)

    for backend in available_backends():
        for bad_nz in (0, 2, 3):
            with pytest.raises(ValueError, match="nz"):
                create_solver(backend, SolverConfig(nx=16, ny=16, nz=bad_nz))

        solver_2d = create_solver(backend, SolverConfig(nx=16, ny=12))
        with pytest.raises(ValueError, match="velocity_z"):
            solver_2d.velocity_z()
        with pytest.raises(ValueError, match="velocity_z_device"):
            solver_2d.velocity_z_device()


def test_3d_numpy_views_readonly_zero_copy_and_lifetime() -> None:
    cfg = SolverConfig(nx=24, ny=16, nz=12, nu=0.03, u_inlet=0.05)
    solver = create_solver("cpu", cfg)
    mask = _make_sphere_mask(cfg.nx, cfg.ny, cfg.nz, 8.0, 7.5, 5.5, 2.5)
    solver.set_obstacle_mask(mask)
    solver.reset()

    rho = solver.density()
    ux = solver.velocity_x()
    uy = solver.velocity_y()
    uz = solver.velocity_z()

    for view in (rho, ux, uy, uz):
        assert view.dtype == np.float32
        assert view.shape == (cfg.nz, cfg.ny, cfg.nx)
        assert view.flags.c_contiguous
        assert not view.flags.writeable
        assert view.base is solver

    with pytest.raises(ValueError, match="read-only"):
        uz[0, 0, 0] = 1.0

    ptrs = [v.__array_interface__["data"][0] for v in (rho, ux, uy, uz)]
    ux_before = ux.copy()
    solver.step(20)
    assert solver.step_count() == 20
    assert [
        v.__array_interface__["data"][0]
        for v in (solver.density(), solver.velocity_x(), solver.velocity_y(), solver.velocity_z())
    ] == ptrs
    assert not np.allclose(ux, ux_before)
    assert np.all(uz[mask == 1] == 0.0)

    uz_slice = uz[2:8, 3:10, 4:16]
    expected_uz = uz.copy()
    expected_slice = uz_slice.copy()
    del solver, rho, ux, uy, uz
    gc.collect()
    gc.collect()
    assert np.array_equal(uz_slice, expected_slice)
    assert np.array_equal(expected_uz[2:8, 3:10, 4:16], expected_slice)


def test_3d_obstacle_mask_validation() -> None:
    cfg = SolverConfig(nx=20, ny=16, nz=12, nu=0.03, u_inlet=0.05)
    solver = create_solver("cpu", cfg)
    valid = _make_sphere_mask(cfg.nx, cfg.ny, cfg.nz, 7.0, 7.5, 5.5, 2.5)
    solver.set_obstacle_mask(valid)

    for bad_dtype in (np.float32, np.int32, np.bool_):
        with pytest.raises(TypeError):
            solver.set_obstacle_mask(np.zeros((cfg.nz, cfg.ny, cfg.nx), dtype=bad_dtype))

    with pytest.raises(ValueError, match="3D"):
        solver.set_obstacle_mask(np.zeros((cfg.ny, cfg.nx), dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        solver.set_obstacle_mask(np.zeros((cfg.nx, cfg.ny, cfg.nz), dtype=np.uint8))
    with pytest.raises(ValueError, match="C-contiguous"):
        solver.set_obstacle_mask(np.asfortranarray(valid))

    strided = np.zeros((cfg.nz, cfg.ny, cfg.nx * 2), dtype=np.uint8)[:, :, ::2]
    assert strided.shape == (cfg.nz, cfg.ny, cfg.nx)
    with pytest.raises(ValueError, match="C-contiguous"):
        solver.set_obstacle_mask(strided)


def test_3d_sphere_drag_symmetry_and_cpu_cuda_agreement() -> None:
    cfg = SolverConfig(
        nx=40,
        ny=20,
        nz=20,
        nu=0.02,
        u_inlet=0.05,
        collision=CollisionModel.TRT,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    mask = _make_sphere_mask(cfg.nx, cfg.ny, cfg.nz, 12.0, 9.5, 9.5, 3.0)

    forces = {}
    for backend in available_backends():
        solver = create_solver(backend, cfg)
        solver.set_obstacle_mask(mask)
        solver.reset()
        solver.step(80)
        assert not solver.is_diverged()
        f = solver.compute_forces()
        assert f.fx > 0.0
        assert abs(f.fy) / f.fx < 1e-3
        assert abs(f.fz) / f.fx < 1e-3
        forces[backend] = f

    if HAS_CUDA:
        assert forces["cpu"].fx == pytest.approx(forces["cuda"].fx, rel=1e-3, abs=1e-4)
        assert forces["cpu"].fy == pytest.approx(forces["cuda"].fy, abs=1e-4)
        assert forces["cpu"].fz == pytest.approx(forces["cuda"].fz, abs=1e-4)


def test_3d_cpu_dlpack_zero_copy_and_lifetime() -> None:
    cfg = SolverConfig(nx=24, ny=16, nz=12, nu=0.03, u_inlet=0.05)
    solver = create_solver("cpu", cfg)
    solver.set_obstacle_mask(_make_sphere_mask(cfg.nx, cfg.ny, cfg.nz, 8.0, 7.5, 5.5, 2.5))
    solver.reset()
    solver.step(15)

    view = solver.velocity_z_device()
    host_np = solver.velocity_z()
    assert view.shape == (cfg.nz, cfg.ny, cfg.nx)
    assert view.device == DeviceType.CPU and view.__dlpack_device__() == (1, 0)
    assert view.data_ptr == host_np.__array_interface__["data"][0]

    arr = np.from_dlpack(view)
    assert arr.shape == (cfg.nz, cfg.ny, cfg.nx) and arr.dtype == np.float32
    assert arr.__array_interface__["data"][0] == view.data_ptr
    assert np.array_equal(arr, host_np)

    t_cpu = torch.from_dlpack(view) if HAS_TORCH else None
    if t_cpu is not None:
        assert tuple(t_cpu.shape) == (cfg.nz, cfg.ny, cfg.nx)
        assert t_cpu.data_ptr() == view.data_ptr
        assert np.array_equal(t_cpu.numpy(), host_np)

    before = arr.copy()
    solver.step(15)
    assert not np.allclose(arr, before)
    assert np.array_equal(arr, solver.velocity_z())

    expected = arr.copy()
    del solver, view
    gc.collect()
    gc.collect()
    assert np.array_equal(arr, expected)
    if t_cpu is not None:
        assert np.array_equal(t_cpu.numpy(), expected)


@REQUIRES_CUDA_DLPACK
def test_3d_cuda_dlpack_zero_copy_and_conv3d_stream_sync() -> None:
    cfg = SolverConfig(nx=32, ny=16, nz=16, nu=0.02, u_inlet=0.05)
    solver = create_solver("cuda", cfg)
    solver.set_obstacle_mask(_make_sphere_mask(cfg.nx, cfg.ny, cfg.nz, 10.0, 7.5, 7.5, 3.0))
    solver.reset()

    custom_stream = torch.cuda.Stream()
    torch.manual_seed(0)
    with torch.cuda.stream(custom_stream):
        conv3d = torch.nn.Conv3d(4, 8, kernel_size=3, padding=1).cuda()

    for _ in range(3):
        solver.step(15)
        with torch.cuda.stream(custom_stream):
            views = (
                solver.density_device(),
                solver.velocity_x_device(),
                solver.velocity_y_device(),
                solver.velocity_z_device(),
            )
            tensors = [torch.from_dlpack(v) for v in views]
            for tensor, view in zip(tensors, views, strict=True):
                assert tensor.is_cuda and tuple(tensor.shape) == (cfg.nz, cfg.ny, cfg.nx)
                assert tensor.data_ptr() == view.data_ptr
            obs = torch.stack(tensors, dim=0).unsqueeze(0)  # (1, 4, nz, ny, nx)
            conv3d.zero_grad(set_to_none=True)
            loss = conv3d(obs).pow(2).mean()
            loss.backward()
        torch.cuda.synchronize()
        assert torch.isfinite(loss).item()
        assert conv3d.weight.grad is not None and torch.isfinite(conv3d.weight.grad).all().item()
        assert np.array_equal(obs[0, 0].cpu().numpy(), solver.density())
        assert np.array_equal(obs[0, 1].cpu().numpy(), solver.velocity_x())
        assert np.array_equal(obs[0, 2].cpu().numpy(), solver.velocity_y())
        assert np.array_equal(obs[0, 3].cpu().numpy(), solver.velocity_z())

    uz_view = solver.velocity_z_device()
    t_uz = torch.from_dlpack(uz_view)
    expected_uz = t_uz.cpu().numpy().copy()
    del solver, uz_view
    gc.collect()
    gc.collect()
    transformed = (t_uz * 2.0 + 0.5).cpu().numpy()
    torch.cuda.synchronize()
    assert np.allclose(transformed, expected_uz * 2.0 + 0.5, atol=1e-6)
