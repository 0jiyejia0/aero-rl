"""Zero-copy DLPack export tests for CPU and CUDA backends (NumPy & PyTorch)."""

import gc

import numpy as np
import pytest

from aero_rl import (
    DeviceType,
    SolverConfig,
    available_backends,
    create_solver,
    cylinder_mask,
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


def test_cpu_dlpack_numpy_and_torch_zero_copy() -> None:
    cfg = SolverConfig(nx=48, ny=24, nu=0.03, u_inlet=0.05)
    solver = create_solver("cpu", cfg)
    solver.set_obstacle_mask(cylinder_mask(cfg.nx, cfg.ny, cx=14.0, cy=11.5, radius=3.5))
    solver.reset()
    solver.step(20)

    view = solver.velocity_x_device()
    host_np = solver.velocity_x()
    assert view.shape == (cfg.ny, cfg.nx)
    assert view.device == DeviceType.CPU
    assert view.device_id == 0
    assert view.__dlpack_device__() == (1, 0)
    assert view.data_ptr == host_np.__array_interface__["data"][0]

    arr = np.from_dlpack(view)
    assert arr.shape == (cfg.ny, cfg.nx) and arr.dtype == np.float32
    assert arr.__array_interface__["data"][0] == view.data_ptr
    assert np.array_equal(arr, host_np)

    t_cpu = torch.from_dlpack(view) if HAS_TORCH else None
    if t_cpu is not None:
        assert t_cpu.device.type == "cpu" and t_cpu.dtype == torch.float32
        assert tuple(t_cpu.shape) == (cfg.ny, cfg.nx)
        assert t_cpu.data_ptr() == view.data_ptr
        assert np.array_equal(t_cpu.numpy(), host_np)

    # Stepping mutates underlying solver buffer in-place; zero-copy views reflect updates.
    before = arr.copy()
    solver.step(20)
    assert not np.allclose(arr, before)
    assert np.array_equal(arr, solver.velocity_x())
    if t_cpu is not None:
        assert np.array_equal(t_cpu.numpy(), solver.velocity_x())


def test_cpu_dlpack_lifetime_and_option_validation() -> None:
    cfg = SolverConfig(nx=32, ny=16, nu=0.03, u_inlet=0.05)
    solver = create_solver("cpu", cfg)
    solver.step(15)

    rho_view = solver.density_device()
    with pytest.raises(ValueError, match="stream"):
        rho_view.__dlpack__(stream=1)
    with pytest.raises(BufferError):
        rho_view.__dlpack__(copy=True)
    with pytest.raises(BufferError):
        rho_view.__dlpack__(dl_device=(2, 0))

    # Unconsumed capsules must clean up safely via PyCapsule destructor on GC.
    for _ in range(32):
        _ = rho_view.__dlpack__()

    arr = np.from_dlpack(rho_view)
    expected_rho = arr.copy()
    t_ux = torch.from_dlpack(solver.velocity_x_device()) if HAS_TORCH else None
    expected_ux = t_ux.clone() if t_ux is not None else None

    del solver, rho_view
    gc.collect()
    gc.collect()

    assert np.array_equal(arr, expected_rho)
    if t_ux is not None and expected_ux is not None:
        assert torch.equal(t_ux, expected_ux)


@REQUIRES_CUDA_DLPACK
def test_cuda_dlpack_zero_copy_and_bit_exact_parity() -> None:
    cfg = SolverConfig(nx=64, ny=32, nu=0.02, u_inlet=0.05)
    solver = create_solver("cuda", cfg)
    solver.set_obstacle_mask(cylinder_mask(cfg.nx, cfg.ny, cx=16.0, cy=15.5, radius=4.0))
    solver.reset()
    solver.step(40)

    rho_v = solver.density_device()
    ux_v = solver.velocity_x_device()
    uy_v = solver.velocity_y_device()
    dev_id = solver.device_id()

    assert ux_v.device == DeviceType.CUDA
    assert ux_v.device_id == dev_id
    assert ux_v.__dlpack_device__() == (2, dev_id)
    assert ux_v.data_ptr != 0
    assert ux_v.data_ptr != solver.velocity_x().__array_interface__["data"][0]

    t_rho = torch.from_dlpack(rho_v)
    t_ux = torch.from_dlpack(ux_v)
    t_uy = torch.from_dlpack(uy_v)

    for tensor, view, host_arr in (
        (t_rho, rho_v, solver.density()),
        (t_ux, ux_v, solver.velocity_x()),
        (t_uy, uy_v, solver.velocity_y()),
    ):
        assert tensor.is_cuda and tensor.device.index == dev_id
        assert tensor.dtype == torch.float32 and tuple(tensor.shape) == (cfg.ny, cfg.nx)
        assert tensor.data_ptr() == view.data_ptr
        assert np.array_equal(tensor.cpu().numpy(), host_arr)

    with pytest.raises(ValueError, match="stream"):
        ux_v.__dlpack__(stream=0)
    with pytest.raises(ValueError, match="stream"):
        ux_v.__dlpack__(stream=-2)
    with pytest.raises(TypeError, match="stream"):
        ux_v.__dlpack__(stream=True)
    with pytest.raises(BufferError):
        ux_v.__dlpack__(copy=True)
    with pytest.raises(BufferError):
        ux_v.__dlpack__(dl_device=(1, 0))
    # DLPack stream=-1 skips synchronization and must still produce a valid capsule.
    _ = ux_v.__dlpack__(stream=-1)


@REQUIRES_CUDA_DLPACK
def test_cuda_dlpack_stream_sync_and_cnn_train_step() -> None:
    cfg = SolverConfig(nx=96, ny=48, nu=0.015, u_inlet=0.05)
    solver = create_solver("cuda", cfg)
    solver.set_obstacle_mask(cylinder_mask(cfg.nx, cfg.ny, cx=24.0, cy=23.5, radius=5.0))
    solver.reset()

    custom_stream = torch.cuda.Stream()

    for use_custom in (False, True):
        ctx = torch.cuda.stream(custom_stream) if use_custom else torch.cuda.stream(
            torch.cuda.default_stream()
        )
        torch.manual_seed(0)
        with ctx:
            conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1).cuda()
        for _ in range(4):
            solver.step(15)
            with ctx:
                rho_v = solver.density_device()
                ux_v = solver.velocity_x_device()
                uy_v = solver.velocity_y_device()
                t_rho = torch.from_dlpack(rho_v)
                t_ux = torch.from_dlpack(ux_v)
                t_uy = torch.from_dlpack(uy_v)
                assert t_ux.data_ptr() == ux_v.data_ptr

                # Stack into an owned GPU observation before CNN forward + backward.
                obs = torch.stack([t_rho, t_ux, t_uy], dim=0).unsqueeze(0)
                conv.zero_grad(set_to_none=True)
                loss = conv(obs).pow(2).mean()
                loss.backward()
            torch.cuda.synchronize()
            assert torch.isfinite(loss).item()
            assert conv.weight.grad is not None and torch.isfinite(conv.weight.grad).all().item()
            assert np.array_equal(obs[0, 1].cpu().numpy(), solver.velocity_x())


@REQUIRES_CUDA_DLPACK
def test_cuda_dlpack_lifetime_and_unconsumed_capsule_gc() -> None:
    cfg = SolverConfig(nx=64, ny=32, nu=0.02, u_inlet=0.05)
    solver = create_solver("cuda", cfg)
    solver.set_obstacle_mask(cylinder_mask(cfg.nx, cfg.ny, cx=16.0, cy=15.5, radius=4.0))
    solver.reset()
    solver.step(30)

    ux_view = solver.velocity_x_device()
    for _ in range(40):
        _ = ux_view.__dlpack__()
        _ = ux_view.__dlpack__(stream=1)

    t_ux = torch.from_dlpack(ux_view)
    expected = t_ux.cpu().numpy().copy()

    del solver, ux_view
    gc.collect()
    gc.collect()

    # VRAM owned by ISolver must remain live and usable by PyTorch after `del solver`.
    transformed = (t_ux * 2.5 + 1.0).cpu().numpy()
    torch.cuda.synchronize()
    assert np.allclose(transformed, expected * 2.5 + 1.0, atol=1e-6)
