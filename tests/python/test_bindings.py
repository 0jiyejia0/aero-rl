"""Unit tests for pybind11 zero-copy C++23 LBM bindings (aero_rl._core)."""

import gc

import numpy as np
import pytest
from numpy.typing import NDArray

import aero_rl
from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    DeviceType,
    ForceResult,
    ForceStats,
    SolverConfig,
    available_backends,
    create_solver,
)


def _make_cylinder_mask(
    nx: int, ny: int, cx: float, cy: float, radius: float
) -> NDArray[np.uint8]:
    yy, xx = np.ogrid[:ny, :nx]
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius**2
    return np.ascontiguousarray(mask, dtype=np.uint8)


def test_config_enums_and_metadata() -> None:
    cfg = SolverConfig(
        nx=32,
        ny=20,
        nu=0.03,
        u_inlet=0.05,
        rho0=1.0,
        collision=CollisionModel.TRT,
        trt_magic=0.25,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    assert "SolverConfig" in repr(cfg)
    assert cfg.smagorinsky_cs == pytest.approx(0.0)
    assert aero_rl.__version__ == "0.3.1"

    solver = create_solver("cpu", cfg)
    assert solver.device() == DeviceType.CPU
    assert solver.step_count() == 0
    assert not solver.is_diverged()

    # config() returns a value copy; mutating it must not alter solver internal state.
    returned_cfg = solver.config()
    returned_cfg.nx = 999
    assert solver.config().nx == 32

    f = ForceResult(1.25, -0.5)
    assert f.fx == pytest.approx(1.25)
    assert f.fy == pytest.approx(-0.5)
    assert "ForceResult" in repr(f)

    fs = ForceStats(fx_mean=0.5, fy_rms=0.1, sample_count=10, diverged=False)
    assert fs.fx_mean == pytest.approx(0.5)
    assert fs.fy_rms == pytest.approx(0.1)
    assert fs.sample_count == 10
    assert not fs.diverged
    assert "ForceStats" in repr(fs)


def test_zero_copy_views_and_inplace_updates() -> None:
    cfg = SolverConfig(nx=40, ny=24, nu=0.03, u_inlet=0.05)
    solver = create_solver("cpu", cfg)
    mask = _make_cylinder_mask(cfg.nx, cfg.ny, cx=12.0, cy=11.5, radius=3.5)
    solver.set_obstacle_mask(mask)
    solver.reset()

    rho = solver.density()
    ux = solver.velocity_x()
    uy = solver.velocity_y()

    for view in (rho, ux, uy):
        assert view.dtype == np.float32
        assert view.shape == (cfg.ny, cfg.nx)
        assert view.flags.c_contiguous
        assert view.base is solver

    rho_ptr = rho.__array_interface__["data"][0]
    ux_ptr = ux.__array_interface__["data"][0]
    uy_ptr = uy.__array_interface__["data"][0]
    ux_before = ux.copy()

    solver.step(30)
    assert solver.step_count() == 30

    # Underlying C++ buffers keep fixed addresses and update views in-place.
    assert solver.density().__array_interface__["data"][0] == rho_ptr
    assert solver.velocity_x().__array_interface__["data"][0] == ux_ptr
    assert solver.velocity_y().__array_interface__["data"][0] == uy_ptr
    assert not np.allclose(ux, ux_before)
    assert np.all(ux[mask == 1] == 0.0)
    assert np.all(uy[mask == 1] == 0.0)


def test_readonly_views_reject_mutation() -> None:
    solver = create_solver("cpu", SolverConfig(nx=24, ny=16))
    rho = solver.density()
    ux = solver.velocity_x()
    uy = solver.velocity_y()

    for view in (rho, ux, uy):
        assert not view.flags.writeable

    with pytest.raises(ValueError, match="read-only"):
        rho[0, 0] = 2.0
    with pytest.raises(ValueError, match="read-only"):
        ux[:] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        uy += 1.0


def test_view_lifetime_after_solver_deleted() -> None:
    cfg = SolverConfig(nx=36, ny=20, nu=0.03, u_inlet=0.05)
    solver = create_solver("cpu", cfg)
    mask = _make_cylinder_mask(cfg.nx, cfg.ny, cx=12.0, cy=9.5, radius=3.0)
    solver.set_obstacle_mask(mask)
    solver.reset()
    solver.step(25)

    rho = solver.density()
    ux = solver.velocity_x()
    uy = solver.velocity_y()
    ux_slice = ux[4:14, 6:20]

    expected_rho = rho.copy()
    expected_ux = ux.copy()
    expected_uy = uy.copy()
    expected_slice = ux_slice.copy()

    # Drop the Python reference to solver and force GC; views must keep C++ memory alive.
    del solver
    gc.collect()
    gc.collect()

    assert rho.base is not None
    assert np.array_equal(rho, expected_rho)
    assert np.array_equal(ux, expected_ux)
    assert np.array_equal(uy, expected_uy)
    assert np.array_equal(ux_slice, expected_slice)

    # Slices alone must also keep the solver buffer alive after top-level views are dropped.
    del rho, ux, uy
    gc.collect()
    assert np.array_equal(ux_slice, expected_slice)


def test_obstacle_mask_validation() -> None:
    cfg = SolverConfig(nx=32, ny=20, nu=0.03, u_inlet=0.05)
    solver = create_solver("cpu", cfg)

    valid_mask = _make_cylinder_mask(cfg.nx, cfg.ny, cx=10.0, cy=9.5, radius=3.0)
    solver.set_obstacle_mask(valid_mask)
    solver.reset()
    solver.step(30)
    assert solver.compute_forces().fx > 0.0

    # Wrong dtype must raise TypeError (no silent cast).
    for bad_dtype in (np.float32, np.int32, np.bool_):
        with pytest.raises(TypeError):
            solver.set_obstacle_mask(np.zeros((cfg.ny, cfg.nx), dtype=bad_dtype))

    # Wrong ndim must raise ValueError.
    with pytest.raises(ValueError):
        solver.set_obstacle_mask(np.zeros(cfg.ny * cfg.nx, dtype=np.uint8))
    with pytest.raises(ValueError):
        solver.set_obstacle_mask(np.zeros((1, cfg.ny, cfg.nx), dtype=np.uint8))

    # Wrong shape (including transposed (nx, ny)) must raise ValueError.
    with pytest.raises(ValueError):
        solver.set_obstacle_mask(np.zeros((cfg.nx, cfg.ny), dtype=np.uint8))
    with pytest.raises(ValueError):
        solver.set_obstacle_mask(np.zeros((cfg.ny + 1, cfg.nx), dtype=np.uint8))

    # Non-C-contiguous arrays (Fortran-order or strided slices) must raise ValueError.
    fortran_mask = np.asfortranarray(valid_mask)
    with pytest.raises(ValueError):
        solver.set_obstacle_mask(fortran_mask)

    strided_mask = np.zeros((cfg.ny, cfg.nx * 2), dtype=np.uint8)[:, ::2]
    assert strided_mask.shape == (cfg.ny, cfg.nx)
    with pytest.raises(ValueError):
        solver.set_obstacle_mask(strided_mask)


def test_unavailable_backend_and_invalid_config_raise_value_error() -> None:
    cfg = SolverConfig(nx=16, ny=12)
    assert "cpu" in available_backends()

    if "cuda" not in available_backends():
        with pytest.raises(ValueError, match="CUDA"):
            create_solver("cuda", cfg)
    with pytest.raises(ValueError, match="Unknown"):
        create_solver("tpu", cfg)

    for bad_cfg in (
        SolverConfig(nx=2, ny=12),
        SolverConfig(nx=16, ny=12, nu=0.0),
        SolverConfig(nx=16, ny=12, rho0=-1.0),
        SolverConfig(nx=16, ny=12, u_inlet=1.0),
        SolverConfig(nx=16, ny=12, nu=float("nan")),
        SolverConfig(nx=16, ny=12, smagorinsky_cs=-0.1),
        SolverConfig(nx=16, ny=12, smagorinsky_cs=float("nan")),
        SolverConfig(nx=16, ny=12, smagorinsky_cs=float("inf")),
    ):
        with pytest.raises(ValueError):
            create_solver("cpu", bad_cfg)


def test_divergence_detection_and_reset() -> None:
    cfg = SolverConfig(
        nx=32,
        ny=24,
        nu=1e-4,
        u_inlet=0.85,
        collision=CollisionModel.BGK,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    solver = create_solver("cpu", cfg)
    mask = _make_cylinder_mask(cfg.nx, cfg.ny, cx=12.0, cy=11.5, radius=4.0)
    solver.set_obstacle_mask(mask)
    solver.reset()

    solver.step(200)
    assert solver.is_diverged()
    diverged_step = solver.step_count()
    assert diverged_step < 200

    # Further steps exit cleanly and forces return zero safely.
    solver.step(10)
    assert solver.step_count() == diverged_step
    force = solver.compute_forces()
    assert force.fx == 0.0 and force.fy == 0.0

    solver.reset()
    assert not solver.is_diverged()
    assert solver.step_count() == 0


def test_multi_instance_isolation_and_mass_conservation() -> None:
    cfg_channel = SolverConfig(nx=32, ny=20, nu=0.03, u_inlet=0.05)
    cfg_periodic = SolverConfig(
        nx=32,
        ny=20,
        nu=0.04,
        u_inlet=0.05,
        boundary=BoundaryCondition.Periodic,
    )

    s1 = create_solver("cpu", cfg_channel)
    s2 = create_solver("cpu", cfg_periodic)

    mask = _make_cylinder_mask(32, 20, cx=10.0, cy=9.5, radius=3.0)
    s1.set_obstacle_mask(mask)
    s1.reset()
    s2.set_obstacle_mask(mask)
    s2.reset()

    initial_mass_s2 = s2.total_mass()
    s1.step(40)
    s2.step(100)

    assert s1.velocity_x().__array_interface__["data"][0] != (
        s2.velocity_x().__array_interface__["data"][0]
    )
    assert s1.compute_forces().fx > 0.0
    rel_mass_err = abs(s2.total_mass() - initial_mass_s2) / initial_mass_s2
    assert rel_mass_err < 1e-5
