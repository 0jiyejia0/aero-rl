"""Tests for IBatchedSolver (CPU & CUDA), batched moving walls, snapshots, and batched DLPack."""

from __future__ import annotations

import gc

import numpy as np
import pytest

import aero_rl
from aero_rl import (
    AirfoilParams,
    BoundaryCondition,
    CollisionModel,
    DeviceType,
    SolverConfig,
    available_backends,
    create_batched_solver,
    create_solver,
    cylinder_mask,
    naca4_curved_links,
    naca4_mask,
)

try:
    import torch

    HAS_TORCH = True
    HAS_TORCH_CUDA = bool(torch.cuda.is_available())
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False
    HAS_TORCH_CUDA = False

BACKENDS = list(available_backends())


def _make_config(nx: int = 40, ny: int = 20, **overrides: object) -> SolverConfig:
    kwargs: dict[str, object] = {
        "nx": nx,
        "ny": ny,
        "nu": 0.025,
        "u_inlet": 0.04,
        "collision": CollisionModel.TRT,
        "boundary": BoundaryCondition.ChannelFreeSlip,
        "smagorinsky_cs": 0.14,
        "sponge_width": 8,
        "sponge_strength": 0.4,
    }
    kwargs.update(overrides)
    return SolverConfig(**kwargs)


def test_batched_factory_and_argument_validation() -> None:
    cfg = _make_config()
    with pytest.raises(ValueError, match="batch_size"):
        create_batched_solver("cpu", cfg, batch_size=0)

    cfg_3d = SolverConfig(nx=16, ny=12, nz=4)
    with pytest.raises(ValueError, match="3D batched"):
        create_batched_solver("cpu", cfg_3d, batch_size=2)

    with pytest.raises(ValueError, match="Unknown solver backend"):
        create_batched_solver("metal", cfg, batch_size=2)

    if "cuda" not in BACKENDS:
        with pytest.raises(ValueError, match="CUDA"):
            create_batched_solver("cuda", cfg, batch_size=2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_batched_views_readonly_zerocopy_and_lifetime(backend: str) -> None:
    cfg = _make_config(nx=32, ny=16)
    batch = 4
    solver = create_batched_solver(backend, cfg, batch_size=batch)
    assert solver.batch_size() == batch
    assert solver.device() == (DeviceType.CUDA if backend == "cuda" else DeviceType.CPU)
    assert np.array_equal(solver.step_counts(), np.zeros(batch, dtype=np.int64))
    assert np.array_equal(solver.diverged_flags(), np.zeros(batch, dtype=bool))
    assert not solver.any_diverged()

    solver.step(5)
    rho = solver.density()
    ux = solver.velocity_x()
    uy = solver.velocity_y()
    assert rho.shape == (batch, cfg.ny, cfg.nx)
    assert ux.shape == (batch, cfg.ny, cfg.nx)
    assert uy.shape == (batch, cfg.ny, cfg.nx)
    assert rho.dtype == np.float32
    assert not rho.flags.writeable
    with pytest.raises(ValueError):
        rho[0, 0, 0] = 0.0

    # Repeated calls expose the exact same backing address (zero copy).
    assert solver.density().ctypes.data == rho.ctypes.data

    expected = rho.copy()
    del solver
    gc.collect()
    np.testing.assert_array_equal(rho, expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_batched_heterogeneous_masks_jets_and_forces_parity(backend: str) -> None:
    cfg = _make_config(nx=44, ny=22)
    batch = 4
    masks = np.zeros((batch, cfg.ny, cfg.nx), dtype=np.uint8)
    for b in range(batch):
        masks[b] = cylinder_mask(cfg.nx, cfg.ny, cx=12.0 + 0.5 * b, cy=11.0, radius=3.2)

    # Shared solid core coordinates guaranteed solid across all 4 cylinders.
    shared_coords = np.array([[10, 12], [11, 12], [12, 12]], dtype=np.int64)
    k_cells = shared_coords.shape[0]
    wux = np.zeros((batch, k_cells), dtype=np.float32)
    wuy = np.zeros((batch, k_cells), dtype=np.float32)
    for b in range(batch):
        wux[b, :] = 0.01 * b
        wuy[b, :] = np.array([0.02, 0.0, -0.02], dtype=np.float32) * (b + 1)

    batched = create_batched_solver(backend, cfg, batch_size=batch)
    batched.set_obstacle_masks(masks)
    batched.set_wall_velocity_cells_batched(shared_coords, wux, wuy)

    singles = []
    for b in range(batch):
        s = create_solver(backend, cfg)
        s.set_obstacle_mask(masks[b])
        s.set_wall_velocity_cells(shared_coords, wux[b], wuy[b])
        singles.append(s)

    batched.step(20)
    for s in singles:
        s.step(20)

    tol = 2e-6 if backend == "cuda" else 1e-6
    b_rho = batched.density()
    b_ux = batched.velocity_x()
    b_uy = batched.velocity_y()
    b_forces = batched.compute_forces()
    b_masses = batched.total_masses()
    for b in range(batch):
        np.testing.assert_allclose(b_rho[b], singles[b].density(), atol=tol, rtol=0.0)
        np.testing.assert_allclose(b_ux[b], singles[b].velocity_x(), atol=tol, rtol=0.0)
        np.testing.assert_allclose(b_uy[b], singles[b].velocity_y(), atol=tol, rtol=0.0)
        sf = singles[b].compute_forces()
        assert b_forces[b].fx == pytest.approx(sf.fx, abs=1e-5)
        assert b_forces[b].fy == pytest.approx(sf.fy, abs=1e-5)
        assert b_masses[b] == pytest.approx(singles[b].total_mass(), abs=1e-4)

    b_stats = batched.step_and_sample_forces(20, 15, sample_stride=5)
    for b in range(batch):
        ss = singles[b].step_and_sample_forces(20, 15, sample_stride=5)
        assert not b_stats[b].diverged
        assert b_stats[b].sample_count == ss.sample_count == 3
        assert b_stats[b].fx_mean == pytest.approx(ss.fx_mean, abs=1e-5)
        assert b_stats[b].fy_mean == pytest.approx(ss.fy_mean, abs=1e-5)
        assert b_stats[b].fx_rms == pytest.approx(ss.fx_rms, abs=1e-5)
        assert b_stats[b].fy_rms == pytest.approx(ss.fy_rms, abs=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_batched_validation_errors(backend: str) -> None:
    cfg = _make_config(nx=24, ny=12)
    batch = 3
    solver = create_batched_solver(backend, cfg, batch_size=batch)

    mask = np.zeros((cfg.ny, cfg.nx), dtype=np.uint8)
    mask[5:7, 8:10] = 1
    solver.set_obstacle_mask_all(mask)

    with pytest.raises(TypeError):
        solver.set_obstacle_mask_all(mask.astype(np.float32))
    with pytest.raises(ValueError):
        solver.set_obstacle_mask_all(np.zeros((cfg.ny, cfg.nx + 1), dtype=np.uint8))
    with pytest.raises(ValueError):
        solver.set_obstacle_masks(np.zeros((batch + 1, cfg.ny, cfg.nx), dtype=np.uint8))
    with pytest.raises(ValueError):
        solver.set_obstacle_mask_all(np.asfortranarray(mask))
    with pytest.raises(ValueError):
        solver.reset_masked([1, 0])  # wrong length
    with pytest.raises(TypeError):
        solver.reset_masked(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    with pytest.raises(RuntimeError):
        solver.restore_snapshot_masked([1, 0, 0])

    # Out-of-bounds wall index
    bad_idx = np.array([cfg.nx * cfg.ny], dtype=np.int64)
    zeros = np.zeros((batch, 1), dtype=np.float32)
    with pytest.raises(ValueError):
        solver.set_wall_velocity_cells_batched(bad_idx, zeros, zeros)

    # Duplicate wall index
    dup_idx = np.array([5 * cfg.nx + 8, 5 * cfg.nx + 8], dtype=np.int64)
    zeros2 = np.zeros((batch, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        solver.set_wall_velocity_cells_batched(dup_idx, zeros2, zeros2)

    # Fluid cell in slot 1 (clear slot 1 mask only)
    solver.set_obstacle_mask_env(1, np.zeros((cfg.ny, cfg.nx), dtype=np.uint8))
    solid_idx = np.array([5 * cfg.nx + 8], dtype=np.int64)
    with pytest.raises(ValueError, match="solid"):
        solver.set_wall_velocity_cells_batched(solid_idx, zeros, zeros)

    # Restore solid across all slots, then verify speed >= 0.5 and non-zero uz rejected.
    solver.set_obstacle_mask_all(mask)
    fast_ux = np.full((batch, 1), 0.5, dtype=np.float32)
    with pytest.raises(ValueError, match=r"0\.5"):
        solver.set_wall_velocity_cells_batched(solid_idx, fast_ux, zeros)
    nonzero_uz = np.full((batch, 1), 0.01, dtype=np.float32)
    with pytest.raises(ValueError, match="uz"):
        solver.set_wall_velocity_cells_batched(solid_idx, zeros, zeros, nonzero_uz)


@pytest.mark.parametrize("backend", BACKENDS)
def test_batched_masked_snapshot_step_and_reset(backend: str) -> None:
    cfg = SolverConfig(
        nx=36,
        ny=20,
        nu=0.002,
        u_inlet=0.02,
        collision=CollisionModel.BGK,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    batch = 4
    mask = np.zeros((cfg.ny, cfg.nx), dtype=np.uint8)
    mask[9:12, 16] = 1
    mask[9:12, 18] = 1

    solver = create_batched_solver(backend, cfg, batch_size=batch)
    solver.set_obstacle_mask_all(mask)
    solver.step(8)
    solver.save_snapshot_from_env(0)
    assert solver.has_snapshot()

    # Step only slots 0 and 2 by an odd count (3), leaving 1 and 3 untouched.
    before_1 = solver.velocity_x()[1].copy()
    solver.step_masked(np.array([True, False, True, False]), n_steps=3)
    np.testing.assert_array_equal(solver.step_counts(), [11, 8, 11, 8])
    np.testing.assert_array_equal(solver.velocity_x()[1], before_1)

    # Force slot 1 to diverge using opposing extreme jets across the 1-cell gap.
    jet_idx = np.array([10 * cfg.nx + 16, 10 * cfg.nx + 18], dtype=np.int64)
    wux = np.zeros((batch, 2), dtype=np.float32)
    wuy = np.zeros((batch, 2), dtype=np.float32)
    wux[1] = [0.49, -0.49]
    solver.set_wall_velocity_cells_batched(jet_idx, wux, wuy)
    for _ in range(10):
        if solver.diverged_flags()[1]:
            break
        solver.step(25)

    assert solver.diverged_flags().tolist() == [False, True, False, False]
    assert solver.any_diverged()

    slot0_ux = solver.velocity_x()[0].copy()
    slot2_count = int(solver.step_counts()[2])

    # Heal slots 1 and 3 from snapshot (accepts Python list); slots 0 & 2 untouched.
    solver.restore_snapshot_masked([0, 1, 0, 1])
    assert not solver.any_diverged()
    assert solver.diverged_flags().tolist() == [False, False, False, False]
    assert int(solver.step_counts()[1]) == 8
    assert int(solver.step_counts()[3]) == 8
    assert int(solver.step_counts()[2]) == slot2_count
    np.testing.assert_array_equal(solver.velocity_x()[0], slot0_ux)
    np.testing.assert_array_equal(solver.velocity_x()[1], before_1)

    # reset_masked resets only slot 0.
    solver.reset_masked([True, False, False, False])
    assert int(solver.step_counts()[0]) == 0
    assert int(solver.step_counts()[1]) == 8


@pytest.mark.parametrize("backend", BACKENDS)
def test_batched_dlpack_cpu_and_cuda_conv2d_and_probes(backend: str) -> None:
    cfg = _make_config(nx=40, ny=20)
    batch = 4
    solver = create_batched_solver(backend, cfg, batch_size=batch)
    solver.set_obstacle_mask_all(cylinder_mask(cfg.nx, cfg.ny, cx=12.0, cy=10.0, radius=3.0))
    solver.step(15)

    rho_dev = solver.density_device()
    ux_dev = solver.velocity_x_device()
    uy_dev = solver.velocity_y_device()
    assert rho_dev.shape == (batch, cfg.ny, cfg.nx)
    assert rho_dev.device == solver.device()
    assert isinstance(aero_rl.IBatchedSolver, type)

    if backend == "cpu":
        arr = np.from_dlpack(rho_dev)
        assert arr.shape == (batch, cfg.ny, cfg.nx)
        assert arr.ctypes.data == rho_dev.data_ptr
        np.testing.assert_array_equal(arr, solver.density())

    if not HAS_TORCH:
        return
    if backend == "cuda" and not HAS_TORCH_CUDA:
        pytest.skip("PyTorch CUDA not available")

    expected_rho = solver.density().copy()
    expected_ux = solver.velocity_x().copy()
    expected_uy = solver.velocity_y().copy()

    if backend == "cuda":
        # Custom non-default CUDA stream must synchronize via GPU event with zero race.
        custom_stream = torch.cuda.Stream()
        with torch.cuda.stream(custom_stream):
            t_rho = torch.from_dlpack(rho_dev)
            t_ux = torch.from_dlpack(ux_dev)
            t_uy = torch.from_dlpack(uy_dev)
            assert t_rho.is_cuda
            assert t_rho.data_ptr() == rho_dev.data_ptr
            assert t_ux.data_ptr() == ux_dev.data_ptr
            assert t_uy.data_ptr() == uy_dev.data_ptr

            # Stack into (B, 3, ny, nx) and run Conv2d + GPU batched probe gather.
            fields = torch.stack([t_rho, t_ux, t_uy], dim=1)
            assert fields.shape == (batch, 3, cfg.ny, cfg.nx)
            conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1).cuda()
            out = conv(fields)
            assert out.shape == (batch, 8, cfg.ny, cfg.nx)
            assert torch.isfinite(out).all()

            ys = torch.tensor([5, 10, 14], device="cuda")
            xs = torch.tensor([18, 22, 28], device="cuda")
            probes = fields[:, :, ys, xs]
            assert probes.shape == (batch, 3, 3)
        custom_stream.synchronize()

        np.testing.assert_allclose(t_rho.cpu().numpy(), expected_rho, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(
            probes[:, 1, :].cpu().numpy(),
            expected_ux[:, [5, 10, 14], [18, 22, 28]],
            atol=0.0,
            rtol=0.0,
        )
    else:
        t_rho = torch.from_dlpack(rho_dev)
        t_ux = torch.from_dlpack(ux_dev)
        t_uy = torch.from_dlpack(uy_dev)
        assert t_rho.data_ptr() == rho_dev.data_ptr
        fields = torch.stack([t_rho, t_ux, t_uy], dim=1)
        conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1)
        out = conv(fields)
        assert out.shape == (batch, 8, cfg.ny, cfg.nx)
        assert torch.isfinite(out).all()

    # Lifetime safety: drop solver and DeviceFieldViews; DLPack tensors keep VRAM/RAM alive.
    del rho_dev, ux_dev, uy_dev, solver
    gc.collect()
    np.testing.assert_array_equal(t_rho.cpu().numpy(), expected_rho)
    np.testing.assert_array_equal(t_ux.cpu().numpy(), expected_ux)
    np.testing.assert_array_equal(t_uy.cpu().numpy(), expected_uy)


@pytest.mark.parametrize("backend", BACKENDS)
def test_batched_curved_boundaries_formats_parity_snapshot_and_dlpack(backend: str) -> None:
    cfg = _make_config(nx=64, ny=32, nu=0.025, u_inlet=0.04)
    batch = 4
    params = AirfoilParams(m=0.02, p=0.4, t=0.14, alpha_deg=12.0)
    mask = naca4_mask(cfg.nx, cfg.ny, chord=18.0, x_pivot=20.0, y_pivot=15.5, params=params)
    coords, dirs, q_vals = naca4_curved_links(
        mask, chord=18.0, x_pivot=20.0, y_pivot=15.5, params=params
    )
    flat_idx = coords[:, 0] * cfg.nx + coords[:, 1]

    # Pick 2 solid surface cells near the quarter-chord for heterogeneous synthetic-jet forcing.
    solid_yx = np.argwhere(mask != 0)
    near_qc = solid_yx[solid_yx[:, 1] == 20]
    jet_coords = np.array(
        [near_qc[near_qc[:, 0].argmax()], near_qc[near_qc[:, 0].argmin()]], dtype=np.int64
    )
    wux = np.zeros((batch, 2), dtype=np.float32)
    wuy = np.zeros((batch, 2), dtype=np.float32)
    for b in range(batch):
        amp = 0.008 * (b + 1)
        wuy[b] = [amp, -amp]

    b_coord = create_batched_solver(backend, cfg, batch_size=batch)
    b_flat = create_batched_solver(backend, cfg, batch_size=batch)
    for bs in (b_coord, b_flat):
        bs.set_obstacle_mask_all(mask)
    b_coord.set_curved_boundary_links_all(coords, dirs, q_vals)
    b_flat.set_curved_boundary_links_all(flat_idx, dirs, q_vals)
    b_coord.set_wall_velocity_cells_batched(jet_coords, wux, wuy)
    b_flat.set_wall_velocity_cells_batched(jet_coords, wux, wuy)

    singles = []
    for b in range(batch):
        s = create_solver(backend, cfg)
        s.set_obstacle_mask(mask)
        s.set_curved_boundary_links(coords, dirs, q_vals)
        s.set_wall_velocity_cells(jet_coords, wux[b], wuy[b])
        singles.append(s)

    b_coord.step(17)
    b_flat.step(17)
    for s in singles:
        s.step(17)

    # 2D (y, x) coords and 1D flat indices must match identically.
    np.testing.assert_array_equal(b_coord.velocity_x(), b_flat.velocity_x())
    f_coord = b_coord.compute_forces()
    f_flat = b_flat.compute_forces()
    for b in range(batch):
        assert f_coord[b].fx == pytest.approx(f_flat[b].fx, abs=1e-10)
        assert f_coord[b].fy == pytest.approx(f_flat[b].fy, abs=1e-10)

    # Exact parity with B independent single-instance ISolver instances.
    tol = 2e-6 if backend == "cuda" else 1e-6
    b_rho = b_coord.density()
    b_ux = b_coord.velocity_x()
    b_uy = b_coord.velocity_y()
    for b in range(batch):
        np.testing.assert_allclose(b_rho[b], singles[b].density(), atol=tol, rtol=0.0)
        np.testing.assert_allclose(b_ux[b], singles[b].velocity_x(), atol=tol, rtol=0.0)
        np.testing.assert_allclose(b_uy[b], singles[b].velocity_y(), atol=tol, rtol=0.0)
        sf = singles[b].compute_forces()
        assert f_coord[b].fx == pytest.approx(sf.fx, abs=1e-5)
        assert f_coord[b].fy == pytest.approx(sf.fy, abs=1e-5)

    b_stats = b_coord.step_and_sample_forces(15, 10, sample_stride=5)
    for b in range(batch):
        ss = singles[b].step_and_sample_forces(15, 10, sample_stride=5)
        assert not b_stats[b].diverged
        assert b_stats[b].sample_count == ss.sample_count == 2
        assert b_stats[b].fx_mean == pytest.approx(ss.fx_mean, abs=1e-5)
        assert b_stats[b].fy_mean == pytest.approx(ss.fy_mean, abs=1e-5)
        assert b_stats[b].fx_rms == pytest.approx(ss.fx_rms, abs=1e-5)
        assert b_stats[b].fy_rms == pytest.approx(ss.fy_rms, abs=1e-5)

    # Same-topology selective snapshot restore + immediate compute_forces().
    snap_f0 = b_coord.compute_forces()[0]
    b_coord.save_snapshot_from_env(0)
    b_coord.step(6)
    slot3_before = b_coord.compute_forces()[3]
    b_coord.restore_snapshot_masked([False, True, False, False])
    f_restored = b_coord.compute_forces()
    assert f_restored[1].fx == pytest.approx(snap_f0.fx, abs=1e-10)
    assert f_restored[1].fy == pytest.approx(snap_f0.fy, abs=1e-10)
    assert f_restored[3].fx == pytest.approx(slot3_before.fx, abs=1e-12)

    # Partial restore after clearing curved boundaries must raise RuntimeError; full restore works.
    b_coord.clear_curved_boundaries()
    with pytest.raises(RuntimeError):
        b_coord.restore_snapshot_masked([1, 0, 0, 0])
    b_coord.restore_snapshot_masked([1, 1, 1, 1])
    assert b_coord.compute_forces()[2].fx == pytest.approx(snap_f0.fx, abs=1e-10)

    # Validation errors on set_curved_boundary_links_all.
    with pytest.raises(TypeError):
        b_flat.set_curved_boundary_links_all(coords.astype(np.float32), dirs, q_vals)
    with pytest.raises(TypeError):
        b_flat.set_curved_boundary_links_all(coords, dirs.astype(np.float32), q_vals)
    with pytest.raises(TypeError):
        b_flat.set_curved_boundary_links_all(coords, dirs, q_vals.astype(np.int32))
    with pytest.raises(ValueError):
        b_flat.set_curved_boundary_links_all(coords, dirs[:-1], q_vals)
    with pytest.raises(ValueError):
        b_flat.set_curved_boundary_links_all(coords[:1], np.array([0], dtype=np.uint8), q_vals[:1])
    with pytest.raises(ValueError):
        b_flat.set_curved_boundary_links_all(
            coords[:1], dirs[:1], np.array([0.0], dtype=np.float32)
        )
    # Incompatible slot 1 mask rejected.
    b_flat.set_obstacle_mask_env(1, np.zeros((cfg.ny, cfg.nx), dtype=np.uint8))
    with pytest.raises(ValueError):
        b_flat.set_curved_boundary_links_all(coords, dirs, q_vals)

    # Batched DLPack (B, 3, ny, nx) export with curved boundaries active.
    if HAS_TORCH and (backend == "cpu" or HAS_TORCH_CUDA):
        b_coord.step(3)
        expected_fields = np.stack(
            [b_coord.density(), b_coord.velocity_x(), b_coord.velocity_y()], axis=1
        )
        t_fields = torch.stack(
            [
                torch.from_dlpack(b_coord.density_device()),
                torch.from_dlpack(b_coord.velocity_x_device()),
                torch.from_dlpack(b_coord.velocity_y_device()),
            ],
            dim=1,
        )
        assert t_fields.shape == (batch, 3, cfg.ny, cfg.nx)
        np.testing.assert_allclose(t_fields.cpu().numpy(), expected_fields, atol=0.0, rtol=0.0)
