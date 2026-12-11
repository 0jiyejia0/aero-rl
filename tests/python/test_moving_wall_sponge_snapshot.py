"""Tests for v0.3b Ladd moving walls/jets, sponge outlet, and opaque state snapshots."""

import numpy as np
import pytest

from aero_rl import (
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    available_backends,
    create_solver,
    cylinder_mask,
    sphere_mask,
)


@pytest.mark.parametrize("backend", list(available_backends()))
@pytest.mark.parametrize("nz", [1, 12])
def test_sponge_config_validation(backend: str, nz: int) -> None:
    for bad_cfg in (
        SolverConfig(nx=16, ny=12, nz=nz, sponge_width=16, sponge_strength=0.5),
        SolverConfig(nx=16, ny=12, nz=nz, sponge_width=4, sponge_strength=-0.1),
        SolverConfig(nx=16, ny=12, nz=nz, sponge_width=4, sponge_strength=float("nan")),
        SolverConfig(nx=16, ny=12, nz=nz, sponge_width=4, sponge_strength=float("inf")),
    ):
        with pytest.raises(ValueError):
            create_solver(backend, bad_cfg)


@pytest.mark.parametrize("backend", list(available_backends()))
@pytest.mark.parametrize("nz", [1, 12])
def test_wall_velocity_binding_validation(backend: str, nz: int) -> None:
    cfg = SolverConfig(nx=20, ny=14, nz=nz)
    solver = create_solver(backend, cfg)
    mask = (
        sphere_mask(20, 14, nz, cx=8.0, cy=6.5, cz=5.5, radius=2.5)
        if nz > 1
        else cylinder_mask(20, 14, cx=8.0, cy=6.5, radius=2.5)
    )
    solver.set_obstacle_mask(mask)
    solid_flat = np.flatnonzero(mask)[:2]
    fluid_flat = np.flatnonzero(mask == 0)[:1]
    zeros = np.zeros(2, dtype=np.float32)
    uz = zeros if nz > 1 else None

    # Wrong dtypes must raise TypeError.
    with pytest.raises(TypeError):
        solver.set_wall_velocity_cells(solid_flat.astype(np.float32), zeros, zeros, uz)
    with pytest.raises(TypeError):
        solver.set_wall_velocity_cells(np.array([True, False]), zeros, zeros, uz)
    with pytest.raises(TypeError):
        solver.set_wall_velocity_cells(solid_flat, np.array([1, 2], dtype=np.int32), zeros, uz)

    # Out-of-bounds, fluid cell, duplicate, non-finite, high-Mach, length mismatch raise ValueError.
    with pytest.raises(ValueError):
        solver.set_wall_velocity_cells(np.array([-1], dtype=np.int64), zeros[:1], zeros[:1],
                                       zeros[:1] if nz > 1 else None)
    with pytest.raises(ValueError):
        solver.set_wall_velocity_cells(fluid_flat, zeros[:1], zeros[:1],
                                       zeros[:1] if nz > 1 else None)
    with pytest.raises(ValueError):
        solver.set_wall_velocity_cells(
            np.array([solid_flat[0], solid_flat[0]], dtype=np.int64), zeros, zeros, uz
        )
    with pytest.raises(ValueError):
        solver.set_wall_velocity_cells(
            solid_flat[:1], np.array([0.6], dtype=np.float32), zeros[:1],
            zeros[:1] if nz > 1 else None,
        )
    with pytest.raises(ValueError):
        solver.set_wall_velocity_cells(
            solid_flat[:1], np.array([float("nan")], dtype=np.float32), zeros[:1],
            zeros[:1] if nz > 1 else None,
        )
    with pytest.raises(ValueError):
        solver.set_wall_velocity_cells(solid_flat, zeros[:1], zeros, uz)

    if nz == 1:
        with pytest.raises(ValueError):
            solver.set_wall_velocity_cells(
                solid_flat[:1], zeros[:1], zeros[:1], np.array([0.05], dtype=np.float32)
            )
    else:
        with pytest.raises(ValueError):
            solver.set_wall_velocity_cells(solid_flat, zeros, zeros, None)


@pytest.mark.parametrize("backend", list(available_backends()))
@pytest.mark.parametrize("nz", [1, 16])
def test_flat_indices_and_coord_indices_bit_exact(backend: str, nz: int) -> None:
    cfg = SolverConfig(nx=32, ny=18, nz=nz, nu=0.02, u_inlet=0.05)
    mask = (
        sphere_mask(32, 18, nz, cx=10.0, cy=8.5, cz=7.5, radius=3.0)
        if nz > 1
        else cylinder_mask(32, 18, cx=10.0, cy=8.5, radius=3.0)
    )
    coords = np.argwhere(mask != 0)
    flat = np.flatnonzero(mask)
    n = len(flat)
    ux = np.full(n, 0.015, dtype=np.float64)
    uy = np.full(n, -0.025, dtype=np.float32)
    uz = np.full(n, 0.01, dtype=np.float32) if nz > 1 else None

    s_flat = create_solver(backend, cfg)
    s_coord = create_solver(backend, cfg)
    for s in (s_flat, s_coord):
        s.set_obstacle_mask(mask)
        s.reset()

    s_flat.set_wall_velocity_cells(flat, ux, uy, uz)
    s_coord.set_wall_velocity_cells(coords, ux, uy, uz)
    st_f = s_flat.step_and_sample_forces(60, 20, 4)
    st_c = s_coord.step_and_sample_forces(60, 20, 4)

    assert np.array_equal(s_flat.density(), s_coord.density())
    assert np.array_equal(s_flat.velocity_x(), s_coord.velocity_x())
    assert np.array_equal(s_flat.velocity_y(), s_coord.velocity_y())
    assert st_f.fx_mean == pytest.approx(st_c.fx_mean, abs=1e-12)
    assert st_f.fy_mean == pytest.approx(st_c.fy_mean, abs=1e-12)

    # clear_wall_velocities reverts cleanly to stationary behavior.
    s_flat.clear_wall_velocities()
    s_coord.set_wall_velocity_cells(
        np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    )
    s_flat.step(20)
    s_coord.step(20)
    assert np.array_equal(s_flat.velocity_x(), s_coord.velocity_x())


@pytest.mark.parametrize("backend", list(available_backends()))
@pytest.mark.parametrize("nz", [1, 16])
def test_snapshot_lifecycle_and_divergence_recovery(backend: str, nz: int) -> None:
    cfg = SolverConfig(
        nx=36, ny=18, nz=nz, nu=0.02, u_inlet=0.05, sponge_width=8, sponge_strength=0.5
    )
    mask = (
        sphere_mask(36, 18, nz, cx=11.0, cy=8.5, cz=7.5, radius=3.0)
        if nz > 1
        else cylinder_mask(36, 18, cx=11.0, cy=8.5, radius=3.0)
    )
    solver = create_solver(backend, cfg)
    assert not solver.has_snapshot()
    with pytest.raises(RuntimeError):
        solver.restore_snapshot()

    solver.set_obstacle_mask(mask)
    solver.reset()
    solver.step(30)
    solver.save_snapshot()
    assert solver.has_snapshot()

    # Reference evolution without jets from warmup snapshot.
    ref_stats = solver.step_and_sample_forces(30, 15, 3)
    ref_ux = solver.velocity_x().copy()

    # Activate jets, mutate mask, step, then restore -> jets cleared and state restored bit-exact.
    coords = np.argwhere(mask != 0)[:4]
    ux = np.full(len(coords), 0.03, dtype=np.float32)
    uy = np.full(len(coords), 0.04, dtype=np.float32)
    uz = np.zeros(len(coords), dtype=np.float32) if nz > 1 else None
    solver.set_wall_velocity_cells(coords, ux, uy, uz)
    solver.step(25)
    solver.set_obstacle_mask(np.zeros_like(mask))
    solver.step(10)

    solver.restore_snapshot()
    assert solver.step_count() == 30
    assert not solver.is_diverged()
    got_stats = solver.step_and_sample_forces(30, 15, 3)
    assert np.array_equal(solver.velocity_x(), ref_ux)
    assert got_stats.fx_mean == pytest.approx(ref_stats.fx_mean, abs=1e-12)


@pytest.mark.skipif("cuda" not in available_backends(), reason="CUDA backend not built")
@pytest.mark.parametrize("model", [CollisionModel.TRT, CollisionModel.BGK])
def test_moving_wall_sponge_les_cpu_cuda_parity(model: CollisionModel) -> None:
    # 2D rotating cylinder + sponge + LES
    cfg2 = SolverConfig(
        nx=80,
        ny=40,
        nu=0.015,
        u_inlet=0.05,
        collision=model,
        boundary=BoundaryCondition.ChannelFreeSlip,
        smagorinsky_cs=0.14,
        sponge_width=14,
        sponge_strength=0.6,
    )
    mask2 = cylinder_mask(80, 40, cx=20.0, cy=19.5, radius=4.5)
    coords2 = np.argwhere(mask2 != 0)
    dy2 = coords2[:, 0].astype(np.float64) - 19.5
    dx2 = coords2[:, 1].astype(np.float64) - 20.0
    ux2 = (-0.008 * dy2).astype(np.float32)
    uy2 = (+0.008 * dx2).astype(np.float32)

    c2 = create_solver("cpu", cfg2)
    g2 = create_solver("cuda", cfg2)
    for s in (c2, g2):
        s.set_obstacle_mask(mask2)
        s.reset()
        s.set_wall_velocity_cells(coords2, ux2, uy2)
        s.step(40)
        s.save_snapshot()
        s.step(10)
        s.restore_snapshot()
    sc2 = c2.step_and_sample_forces(100, 40, 4)
    sg2 = g2.step_and_sample_forces(100, 40, 4)
    assert np.max(np.abs(c2.density() - g2.density())) < 2e-5
    assert np.max(np.abs(c2.velocity_x() - g2.velocity_x())) < 2e-5
    assert np.max(np.abs(c2.velocity_y() - g2.velocity_y())) < 2e-5
    assert sc2.fx_mean == pytest.approx(sg2.fx_mean, abs=1e-4)
    assert sc2.fy_mean == pytest.approx(sg2.fy_mean, abs=1e-4)

    # 3D sphere synthetic jets + sponge + LES
    cfg3 = SolverConfig(
        nx=40,
        ny=20,
        nz=20,
        nu=0.015,
        u_inlet=0.05,
        collision=model,
        boundary=BoundaryCondition.ChannelFreeSlip,
        smagorinsky_cs=0.14,
        sponge_width=10,
        sponge_strength=0.6,
    )
    mask3 = sphere_mask(40, 20, 20, cx=12.0, cy=9.5, cz=9.5, radius=3.5)
    coords3 = np.argwhere(mask3 != 0)
    jet_sel = np.abs(coords3[:, 1].astype(np.float64) - 9.5) > 2.2
    jet_coords3 = coords3[jet_sel]
    ux3 = np.zeros(len(jet_coords3), dtype=np.float32)
    uy3 = np.full(len(jet_coords3), 0.04, dtype=np.float32)
    uz3 = np.full(len(jet_coords3), 0.01, dtype=np.float32)

    c3 = create_solver("cpu", cfg3)
    g3 = create_solver("cuda", cfg3)
    for s in (c3, g3):
        s.set_obstacle_mask(mask3)
        s.reset()
        s.set_wall_velocity_cells(jet_coords3, ux3, uy3, uz3)
    sc3 = c3.step_and_sample_forces(80, 30, 5)
    sg3 = g3.step_and_sample_forces(80, 30, 5)
    assert np.max(np.abs(c3.density() - g3.density())) < 2e-5
    assert np.max(np.abs(c3.velocity_x() - g3.velocity_x())) < 2e-5
    assert np.max(np.abs(c3.velocity_y() - g3.velocity_y())) < 2e-5
    assert np.max(np.abs(c3.velocity_z() - g3.velocity_z())) < 2e-5
    assert sc3.fx_mean == pytest.approx(sg3.fx_mean, abs=1e-4)
    assert sc3.fy_mean == pytest.approx(sg3.fy_mean, abs=1e-4)
    assert sc3.fz_mean == pytest.approx(sg3.fz_mean, abs=1e-4)
