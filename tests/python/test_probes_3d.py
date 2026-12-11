"""Unit tests for ProbeArray3D and 4-fold symmetric sphere_wake_probes."""

import numpy as np
import pytest

from aero_rl import (
    BoundaryCondition,
    ProbeArray3D,
    SolverConfig,
    create_solver,
    sphere_mask,
    sphere_wake_probes,
)


def test_probe_array_3d_validation_errors() -> None:
    mask = np.zeros((10, 12, 16), dtype=np.uint8)
    mask[5, 6, 8] = 1

    with pytest.raises(ValueError, match="integer dtype"):
        ProbeArray3D(np.array([[2.0, 3.0, 4.0]]), nx=16, ny=12, nz=10)

    with pytest.raises(ValueError, match="non-empty"):
        ProbeArray3D(np.empty((0, 3), dtype=np.int64), nx=16, ny=12, nz=10)

    with pytest.raises(ValueError, match="within"):
        ProbeArray3D([(10, 3, 4)], nx=16, ny=12, nz=10)

    with pytest.raises(ValueError, match="solid obstacle"):
        ProbeArray3D([(5, 6, 8), (2, 3, 4)], nx=16, ny=12, nz=10, mask=mask)

    with pytest.raises(ValueError, match="Duplicate"):
        ProbeArray3D([(2, 3, 4)], nx=16, ny=12, nz=10, fields=("ux", "ux"))

    with pytest.raises(ValueError, match="Unknown 3D probe field"):
        ProbeArray3D([(2, 3, 4)], nx=16, ny=12, nz=10, fields=("vorticity",))  # type: ignore[arg-type]


def test_probe_array_3d_analytic_sampling_and_readonly_coords() -> None:
    nz, ny, nx = 12, 14, 18
    rho0, u_inlet = 1.0, 0.08
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    rho = (rho0 + 0.0008 * xx - 0.0004 * yy + 0.0002 * zz).astype(np.float32)
    ux = (0.003 * xx).astype(np.float32)
    uy = (0.002 * yy).astype(np.float32)
    uz = (-0.0015 * zz).astype(np.float32)

    coords = [(2, 4, 6), (8, 10, 14), (5, 7, 9)]
    probes = ProbeArray3D(
        coords=coords,
        nx=nx,
        ny=ny,
        nz=nz,
        fields=("pressure", "ux", "uy", "uz"),
        rho0=rho0,
        u_inlet=u_inlet,
    )
    assert probes.n_probes == 3
    assert probes.n_channels == 4
    assert probes.n_features == 12
    assert not probes.coords.flags.writeable

    vals = probes.sample(rho, ux, uy, uz)
    assert vals.dtype == np.float32 and vals.shape == (12,)

    q_inf = 0.5 * rho0 * u_inlet * u_inlet
    for i, (z, y, x) in enumerate(coords):
        assert vals[i] == pytest.approx(((rho[z, y, x] - rho0) / 3.0) / q_inf, rel=1e-5, abs=1e-6)
        assert vals[3 + i] == pytest.approx(ux[z, y, x] / u_inlet, rel=1e-5, abs=1e-6)
        assert vals[6 + i] == pytest.approx(uy[z, y, x] / u_inlet, rel=1e-5, abs=1e-6)
        assert vals[9 + i] == pytest.approx(uz[z, y, x] / u_inlet, rel=1e-5, abs=1e-6)


def test_probe_array_3d_zero_copy_solver_sampling() -> None:
    cfg = SolverConfig(
        nx=24, ny=12, nz=12, nu=0.02, u_inlet=0.05, rho0=1.0,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )
    solver = create_solver("cpu", cfg)
    solver.step(5)

    probes = ProbeArray3D([(3, 4, 8), (8, 7, 16)], nx=24, ny=12, nz=12, u_inlet=0.05)
    s1 = probes.sample_solver(solver)
    s2 = probes.sample(
        solver.density(), solver.velocity_x(), solver.velocity_y(), solver.velocity_z()
    )
    np.testing.assert_array_equal(s1, s2)
    assert np.all(np.isfinite(s1))


def test_sphere_wake_probes_4fold_mirror_symmetry_and_filtering() -> None:
    nx, ny, nz, diameter = 144, 64, 64, 16.0
    cx, cy, cz = 0.22 * nx, 0.5 * (ny - 1), 0.5 * (nz - 1)
    sponge_width = 24
    mask = sphere_mask(nx, ny, nz, cx, cy, cz, 0.5 * diameter)
    x_max = nx - sponge_width - 2

    coords = sphere_wake_probes(
        nx, ny, nz, cx, cy, cz, diameter, mask=mask, margin=1, x_max=x_max
    )
    assert coords.ndim == 2 and coords.shape[1] == 3
    assert coords.shape[0] >= 60 and coords.shape[0] % 4 == 0

    zs, ys, xs = coords[:, 0], coords[:, 1], coords[:, 2]
    assert np.all((zs >= 1) & (zs < nz - 1))
    assert np.all((ys >= 1) & (ys < ny - 1))
    assert np.all((xs >= 1) & (xs <= x_max))
    assert np.all(mask[zs, ys, xs] == 0)

    # Every quartet [(+z,+y), (+z,-y), (-z,+y), (-z,-y)] is exactly y- and z-mirrored at same x.
    q0, q1, q2, q3 = coords[0::4], coords[1::4], coords[2::4], coords[3::4]
    np.testing.assert_array_equal(q0[:, 2], q1[:, 2])
    np.testing.assert_array_equal(q0[:, 2], q2[:, 2])
    np.testing.assert_array_equal(q0[:, 2], q3[:, 2])
    np.testing.assert_array_equal(q0[:, 0], q1[:, 0])
    np.testing.assert_array_equal(q2[:, 0], q3[:, 0])
    np.testing.assert_array_equal(q0[:, 0] + q2[:, 0], nz - 1)
    np.testing.assert_array_equal(q0[:, 1], q2[:, 1])
    np.testing.assert_array_equal(q1[:, 1], q3[:, 1])
    np.testing.assert_array_equal(q0[:, 1] + q1[:, 1], ny - 1)
    assert np.all(q0[:, 0] > q2[:, 0]) and np.all(q0[:, 1] > q1[:, 1])
