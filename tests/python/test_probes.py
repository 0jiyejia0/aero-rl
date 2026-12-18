"""Unit tests for ProbeArray, cylinder_wake_probes, and ProbeHistoryBuffer."""

import numpy as np
import pytest

from aero_rl import (
    AirfoilParams,
    BoundaryCondition,
    ProbeArray,
    ProbeHistoryBuffer,
    SolverConfig,
    airfoil_surface_probes,
    airfoil_wake_probes,
    create_solver,
    cylinder_mask,
    cylinder_surface_probes,
    cylinder_wake_probes,
    naca4_mask,
)


def test_probe_array_validation_errors() -> None:
    mask = np.zeros((16, 24), dtype=np.uint8)
    mask[8, 10] = 1

    with pytest.raises(ValueError, match="integer dtype"):
        ProbeArray(np.array([[4.0, 5.0]]), nx=24, ny=16)

    with pytest.raises(ValueError, match="non-empty"):
        ProbeArray(np.empty((0, 2), dtype=np.int64), nx=24, ny=16)

    with pytest.raises(ValueError, match="margin=0"):
        ProbeArray([(16, 5)], nx=24, ny=16, fields=("pressure",))

    with pytest.raises(ValueError, match="margin=1"):
        ProbeArray([(0, 5)], nx=24, ny=16, fields=("vorticity",))

    with pytest.raises(ValueError, match="solid obstacle"):
        ProbeArray([(8, 10), (4, 5)], nx=24, ny=16, mask=mask)

    with pytest.raises(ValueError, match="Duplicate"):
        ProbeArray([(4, 5)], nx=24, ny=16, fields=("ux", "ux"))

    with pytest.raises(ValueError, match="Unknown probe field"):
        ProbeArray([(4, 5)], nx=24, ny=16, fields=("temperature",))  # type: ignore[arg-type]


def test_probe_array_analytic_sampling_and_readonly_coords() -> None:
    ny, nx = 20, 30
    rho0 = 1.0
    u_inlet = 0.08
    char_length = 10.0

    yy, xx = np.meshgrid(
        np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij"
    )
    # Linear velocity field: ux = 0.002 * y, uy = 0.005 * x => vorticity = duy/dx - dux/dy = 0.003.
    rho = (rho0 + 0.001 * xx - 0.0005 * yy).astype(np.float32)
    ux = (0.002 * yy).astype(np.float32)
    uy = (0.005 * xx).astype(np.float32)

    coords = [(5, 7), (12, 18), (8, 15)]
    probes = ProbeArray(
        coords=coords,
        nx=nx,
        ny=ny,
        fields=("pressure", "ux", "uy", "vorticity"),
        rho0=rho0,
        u_inlet=u_inlet,
        char_length=char_length,
    )
    assert probes.n_probes == 3
    assert probes.n_channels == 4
    assert probes.n_features == 12
    assert not probes.coords.flags.writeable

    vals = probes.sample(rho, ux, uy)
    assert vals.dtype == np.float32
    assert vals.shape == (12,)

    q_inf = 0.5 * rho0 * u_inlet * u_inlet
    for idx, (y, x) in enumerate(coords):
        expected_p = ((rho[y, x] - rho0) / 3.0) / q_inf
        expected_ux = ux[y, x] / u_inlet
        expected_uy = uy[y, x] / u_inlet
        expected_vort = 0.003 * (char_length / u_inlet)
        assert vals[idx] == pytest.approx(expected_p, rel=1e-5, abs=1e-6)
        assert vals[3 + idx] == pytest.approx(expected_ux, rel=1e-5, abs=1e-6)
        assert vals[6 + idx] == pytest.approx(expected_uy, rel=1e-5, abs=1e-6)
        assert vals[9 + idx] == pytest.approx(expected_vort, rel=1e-4, abs=1e-5)


def test_probe_array_zero_copy_solver_sampling() -> None:
    cfg = SolverConfig(
        nx=48, ny=24, nu=0.02, u_inlet=0.06, rho0=1.0, boundary=BoundaryCondition.ChannelFreeSlip
    )
    solver = create_solver("cpu", cfg)
    solver.step(10)

    probes = ProbeArray([(6, 12), (18, 30)], nx=48, ny=24, u_inlet=0.06)
    s1 = probes.sample_solver(solver)
    s2 = probes.sample(solver.density(), solver.velocity_x(), solver.velocity_y())
    np.testing.assert_array_equal(s1, s2)
    assert np.all(np.isfinite(s1))


def test_cylinder_wake_probes_mirror_symmetry_and_filtering() -> None:
    nx, ny, diameter = 320, 128, 20.0
    cx, cy = 0.20 * nx, 0.5 * (ny - 1)
    sponge_width = 32
    mask = cylinder_mask(nx, ny, cx, cy, 0.5 * diameter)
    x_max = nx - sponge_width - 2

    coords = cylinder_wake_probes(nx, ny, cx, cy, diameter, mask=mask, margin=1, x_max=x_max)
    assert coords.ndim == 2 and coords.shape[1] == 2
    assert coords.shape[0] == 66
    assert coords.shape[0] % 2 == 0
    # Every probe must be strictly inside active fluid region outside sponge and solid.
    ys, xs = coords[:, 0], coords[:, 1]
    assert np.all((ys >= 1) & (ys < ny - 1))
    assert np.all((xs >= 1) & (xs <= x_max))
    assert np.all(mask[ys, xs] == 0)

    # Consecutive entries form exact top/bottom vertical mirror pairs around cy = 63.5.
    top = coords[0::2]
    bot = coords[1::2]
    np.testing.assert_array_equal(top[:, 1], bot[:, 1])
    np.testing.assert_array_equal(top[:, 0] + bot[:, 0], ny - 1)
    assert np.all(top[:, 0] > bot[:, 0])


def test_probe_history_buffer_tiling_order_and_ownership() -> None:
    buf = ProbeHistoryBuffer(n_features=3, history_len=3)
    with pytest.raises(RuntimeError, match="reset"):
        buf.current()

    f0 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    out0 = buf.reset(f0)
    assert out0.dtype == np.float32
    np.testing.assert_array_equal(out0, np.array([1, 2, 3, 1, 2, 3, 1, 2, 3], dtype=np.float32))

    # Mutating returned array must not corrupt internal history buffer.
    out0[:] = -999.0
    np.testing.assert_array_equal(
        buf.current(), np.array([1, 2, 3, 1, 2, 3, 1, 2, 3], dtype=np.float32)
    )

    f1 = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    f2 = np.array([7.0, 8.0, 9.0], dtype=np.float32)
    out1 = buf.push(f1)
    out2 = buf.push(f2)
    np.testing.assert_array_equal(out1, np.array([1, 2, 3, 1, 2, 3, 4, 5, 6], dtype=np.float32))
    np.testing.assert_array_equal(out2, np.array([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.float32))

    with pytest.raises(ValueError, match="Expected frame shape"):
        buf.push(np.zeros(4, dtype=np.float32))


def test_cylinder_surface_probes_wall_adjacency_symmetry_and_validation() -> None:
    nx, ny, diameter = 320, 128, 20.0
    cx, cy = 0.20 * nx, 0.5 * (ny - 1)
    sponge_width = 32
    mask = cylinder_mask(nx, ny, cx, cy, 0.5 * diameter)
    x_max = nx - sponge_width - 2

    coords = cylinder_surface_probes(nx, ny, cx, cy, diameter, mask=mask, margin=1, x_max=x_max)
    assert coords.shape == (12, 2)
    assert coords.dtype == np.intp
    ys, xs = coords[:, 0], coords[:, 1]
    assert np.all((ys >= 1) & (ys < ny - 1))
    assert np.all((xs >= 1) & (xs <= x_max))
    assert np.all(mask[ys, xs] == 0)

    # Every default (standoff=0) probe lies in the first fluid layer adjacent to the solid wall.
    for y, x in coords:
        neighborhood = mask[y - 1 : y + 2, x - 1 : x + 2]
        assert np.any(neighborhood == 1), f"Probe {(y, x)} is not wall-adjacent"

    # Default angles strictly avoid the +/-90 deg jet slots (half-angle 12 deg -> [78, 102] deg).
    angles_deg = np.degrees(np.abs(np.arctan2(ys - cy, xs - cx)))
    assert np.all(np.abs(angles_deg - 90.0) > 12.0)

    # Consecutive entries form exact top/bottom vertical mirror pairs around cy = 63.5.
    top = coords[0::2]
    bot = coords[1::2]
    np.testing.assert_array_equal(top[:, 1], bot[:, 1])
    np.testing.assert_array_equal(top[:, 0] + bot[:, 0], ny - 1)
    assert np.all(top[:, 0] > bot[:, 0])

    # Positive standoff moves probes radially outward while keeping mirror symmetry.
    standoff_coords = cylinder_surface_probes(
        nx, ny, cx, cy, diameter, mask=mask, standoff_cells=2.0, margin=1, x_max=x_max
    )
    r_wall = np.hypot(coords[:, 1] - cx, coords[:, 0] - cy)
    r_out = np.hypot(standoff_coords[:, 1] - cx, standoff_coords[:, 0] - cy)
    assert np.all(r_out > r_wall + 1.0)
    assert np.all(mask[standoff_coords[:, 0], standoff_coords[:, 1]] == 0)

    # Stagnation-point angles 0 and 180 deg are supported without duplicate emission.
    stag = cylinder_surface_probes(
        nx, ny, cx, cy, diameter, mask=mask, angles_deg=(0.0, 180.0), margin=1, x_max=x_max
    )
    assert stag.shape[0] >= 2
    assert np.all(mask[stag[:, 0], stag[:, 1]] == 0)

    # Input validation errors.
    with pytest.raises(ValueError, match="non-empty"):
        cylinder_surface_probes(nx, ny, cx, cy, diameter, mask=mask, angles_deg=())
    with pytest.raises(ValueError, match="angles_deg"):
        cylinder_surface_probes(nx, ny, cx, cy, diameter, mask=mask, angles_deg=(-5.0, 45.0))
    with pytest.raises(ValueError, match="angles_deg"):
        cylinder_surface_probes(nx, ny, cx, cy, diameter, mask=mask, angles_deg=(45.0, 185.0))
    with pytest.raises(ValueError, match="standoff_cells"):
        cylinder_surface_probes(nx, ny, cx, cy, diameter, mask=mask, standoff_cells=-0.5)
    with pytest.raises(ValueError, match="diameter"):
        cylinder_surface_probes(nx, ny, cx, cy, 0.0, mask=mask)


def test_airfoil_surface_and_wake_probes_avoid_solid_sponge_and_jets() -> None:
    nx, ny, chord = 320, 160, 48.0
    x_pivot, y_pivot = 96.0, 0.5 * (ny - 1)
    sponge_width = 32
    x_max = nx - sponge_width - 2
    params = AirfoilParams(m=0.0, p=0.4, t=0.15, alpha_deg=20.0)
    mask = naca4_mask(nx, ny, chord, x_pivot, y_pivot, params)

    from aero_rl._airfoil_afc_utils import build_znmf_airfoil_dsja

    jets, _ = build_znmf_airfoil_dsja(
        mask, chord, x_pivot, y_pivot, params, (0.06, 0.16), (0.20, 0.30), 0.08
    )
    jet_cells = np.vstack((jets.slot1_coords, jets.slot2_coords))

    surf = airfoil_surface_probes(
        nx, ny, chord, x_pivot, y_pivot, params, mask, exclude_coords=jet_cells, x_max=x_max
    )
    assert surf.ndim == 2 and surf.shape[1] == 2
    assert 12 <= surf.shape[0] <= 16
    assert surf.dtype == np.intp
    assert np.all((surf[:, 0] >= 1) & (surf[:, 0] < ny - 1))
    assert np.all((surf[:, 1] >= 1) & (surf[:, 1] <= x_max))
    assert np.all(mask[surf[:, 0], surf[:, 1]] == 0)

    # Every default surface tap is wall-adjacent and strictly avoids the 1-ring of jet slots.
    jet_ring = {
        (int(y) + dy, int(x) + dx)
        for y, x in jet_cells
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
    }
    for py, px in surf:
        assert np.any(mask[py - 1 : py + 2, px - 1 : px + 2] == 1)
        assert (int(py), int(px)) not in jet_ring

    wake = airfoil_wake_probes(nx, ny, chord, x_pivot, y_pivot, params, mask, x_max=x_max)
    assert wake.ndim == 2 and wake.shape[1] == 2
    assert 40 <= wake.shape[0] <= 60
    assert np.all((wake[:, 0] >= 1) & (wake[:, 0] < ny - 1))
    assert np.all((wake[:, 1] >= 1) & (wake[:, 1] <= x_max))
    assert np.all(mask[wake[:, 0], wake[:, 1]] == 0)

    # Negative AoA mirrors wake y_offsets to cover the lower suction side cleanly.
    neg_params = AirfoilParams(m=0.0, p=0.4, t=0.15, alpha_deg=-20.0)
    neg_mask = naca4_mask(nx, ny, chord, x_pivot, y_pivot, neg_params)
    neg_wake = airfoil_wake_probes(
        nx, ny, chord, x_pivot, y_pivot, neg_params, neg_mask, x_max=x_max
    )
    assert np.all(neg_mask[neg_wake[:, 0], neg_wake[:, 1]] == 0)
    assert float(np.mean(neg_wake[:, 0])) < y_pivot < float(np.mean(wake[:, 0]))

    # Validation checks.
    with pytest.raises(ValueError, match="non-empty"):
        airfoil_surface_probes(
            nx, ny, chord, x_pivot, y_pivot, params, mask, upper_x_fracs=(), lower_x_fracs=()
        )
    with pytest.raises(ValueError, match="strictly in"):
        airfoil_surface_probes(
            nx, ny, chord, x_pivot, y_pivot, params, mask, upper_x_fracs=(0.0, 0.5)
        )
    with pytest.raises(ValueError, match="non-empty"):
        airfoil_wake_probes(nx, ny, chord, x_pivot, y_pivot, params, mask, x_offsets=())
