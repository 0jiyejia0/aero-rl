"""Python binding tests for v0.5a engineering physics upgrades:
6-DoF wrenches, multi-part uint8 mask labels, ChannelMovingGround, and CollisionModel.RR.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from aero_rl import (
    BodyWrenchResult,
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    WrenchResult,
    available_backends,
    create_batched_solver,
    create_solver,
    cylinder_mask,
    sphere_mask,
)

BACKENDS = list(available_backends())


@pytest.mark.parametrize("backend", BACKENDS)
def test_2d_wrench_and_multipart_body_wrenches(backend: str) -> None:
    cfg = SolverConfig(
        nx=56,
        ny=28,
        nu=0.02,
        u_inlet=0.05,
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelMovingGround,
    )
    solver = create_solver(backend, cfg)

    mask = np.zeros((cfg.ny, cfg.nx), dtype=np.uint8)
    mask[4:9, 14:19] = 1
    mask[4:9, 19:23] = 2  # directly touches body 1
    mask[14:19, 26:31] = 5
    solver.set_obstacle_mask(mask)
    solver.reset()

    with pytest.raises(ValueError, match="Reference point"):
        solver.compute_wrench(float("nan"), 0.0)

    # Zero-step call returns active mask IDs in ascending order with zero wrenches.
    zeros = solver.compute_body_wrenches(10.0, 10.0)
    assert [b.body_id for b in zeros] == [1, 2, 5]
    assert all(
        isinstance(b, BodyWrenchResult) and isinstance(b.wrench, WrenchResult) for b in zeros
    )
    assert all(b.wrench.fx == 0.0 and b.wrench.mz == 0.0 for b in zeros)

    solver.step(80)
    assert not solver.is_diverged()

    ref1 = (12.5, 11.25)
    total_w = solver.compute_wrench(*ref1)
    total_f = solver.compute_forces()
    parts = solver.compute_body_wrenches(*ref1)

    assert [p.body_id for p in parts] == [1, 2, 5]
    assert total_w.fz == 0.0 and total_w.mx == 0.0 and total_w.my == 0.0
    assert math.isclose(total_w.fx, total_f.fx, abs_tol=1e-11)
    assert math.isclose(total_w.fy, total_f.fy, abs_tol=1e-11)
    assert math.isclose(sum(p.wrench.fx for p in parts), total_w.fx, abs_tol=1e-11)
    assert math.isclose(sum(p.wrench.fy for p in parts), total_w.fy, abs_tol=1e-11)
    assert math.isclose(sum(p.wrench.mz for p in parts), total_w.mz, abs_tol=1e-11)

    # Reference-point translation identity: Mz(x2) = Mz(x1) - ((x2-x1)*Fy - (y2-y1)*Fx).
    ref2 = (3.0, 22.5)
    shifted = solver.compute_wrench(*ref2)
    expected_mz = total_w.mz - ((ref2[0] - ref1[0]) * total_w.fy - (ref2[1] - ref1[1]) * total_w.fx)
    assert math.isclose(shifted.mz, expected_mz, abs_tol=1e-10)
    assert "WrenchResult(" in repr(total_w)
    assert "BodyWrenchResult(" in repr(parts[0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_3d_wrench_symmetry_and_multipart_sum(backend: str) -> None:
    cfg = SolverConfig(
        nx=28,
        ny=16,
        nz=16,
        nu=0.025,
        u_inlet=0.05,
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelMovingGround,
    )
    # Centered sphere in ChannelFreeSlip has zero torque about its center.
    sym_cfg = SolverConfig(
        nx=28,
        ny=16,
        nz=16,
        nu=0.025,
        u_inlet=0.05,
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    cx, cy, cz = 10.0, 7.5, 7.5
    sym_solver = create_solver(backend, sym_cfg)
    sym_solver.set_obstacle_mask(sphere_mask(28, 16, 16, cx=cx, cy=cy, cz=cz, radius=3.0))
    sym_solver.reset()
    sym_solver.step(50)
    w_sym = sym_solver.compute_wrench(cx, cy, cz)
    assert w_sym.fx > 0.0
    assert abs(w_sym.mx) < 1e-6
    assert abs(w_sym.my) < 1e-6
    assert abs(w_sym.mz) < 1e-6

    # Multi-part 3D uint8 labels (1, 2, 5) under ChannelMovingGround + RR.
    solver = create_solver(backend, cfg)
    mask = np.zeros((cfg.nz, cfg.ny, cfg.nx), dtype=np.uint8)
    mask[4:8, 2:6, 8:11] = 1
    mask[4:8, 2:6, 11:14] = 2
    mask[9:13, 7:11, 14:18] = 5
    solver.set_obstacle_mask(mask)
    solver.reset()
    solver.step(50)
    assert not solver.is_diverged()

    ref1 = (11.0, 6.5, 7.5)
    ref2 = (2.0, 1.5, 13.0)
    w1 = solver.compute_wrench(*ref1)
    w2 = solver.compute_wrench(*ref2)
    parts = solver.compute_body_wrenches(*ref1)
    assert [p.body_id for p in parts] == [1, 2, 5]

    for field in ("fx", "fy", "fz", "mx", "my", "mz"):
        assert math.isclose(
            sum(getattr(p.wrench, field) for p in parts),
            getattr(w1, field),
            abs_tol=1e-11,
        )

    dx, dy, dz = ref2[0] - ref1[0], ref2[1] - ref1[1], ref2[2] - ref1[2]
    assert math.isclose(w2.mx, w1.mx - (dy * w1.fz - dz * w1.fy), abs_tol=1e-10)
    assert math.isclose(w2.my, w1.my - (dz * w1.fx - dx * w1.fz), abs_tol=1e-10)
    assert math.isclose(w2.mz, w1.mz - (dx * w1.fy - dy * w1.fx), abs_tol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_moving_ground_and_rr_batched_parity(backend: str) -> None:
    cfg = SolverConfig(
        nx=48,
        ny=24,
        nu=0.018,
        u_inlet=0.055,
        collision=CollisionModel.RR,
        boundary=BoundaryCondition.ChannelMovingGround,
        smagorinsky_cs=0.12,
        sponge_width=8,
        sponge_strength=0.4,
    )
    # Empty channel uniform flow fixed point.
    empty = create_solver(backend, cfg)
    empty.step(120)
    assert not empty.is_diverged()
    np.testing.assert_allclose(empty.density(), cfg.rho0, atol=5e-6)
    np.testing.assert_allclose(empty.velocity_x(), cfg.u_inlet, atol=5e-6)
    np.testing.assert_allclose(empty.velocity_y(), 0.0, atol=5e-6)

    # 2D Batched RR + ChannelMovingGround matches single-instance per slot.
    batch = 3
    masks = np.zeros((batch, cfg.ny, cfg.nx), dtype=np.uint8)
    for b in range(batch):
        m = cylinder_mask(cfg.nx, cfg.ny, cx=14.0 + b, cy=6.0 + b, radius=3.0)
        masks[b] = m * np.uint8(b + 1)

    batched = create_batched_solver(backend, cfg, batch_size=batch)
    batched.set_obstacle_masks(masks)
    batched.reset_all()
    batched.step(50)
    b_forces = batched.compute_forces()
    b_ux = batched.velocity_x()

    for b in range(batch):
        single = create_solver(backend, cfg)
        single.set_obstacle_mask(masks[b])
        single.reset()
        single.step(50)
        sf = single.compute_forces()
        assert math.isclose(b_forces[b].fx, sf.fx, abs_tol=1e-10)
        assert math.isclose(b_forces[b].fy, sf.fy, abs_tol=1e-10)
        np.testing.assert_allclose(b_ux[b], single.velocity_x(), atol=1e-6)
