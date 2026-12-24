"""Unit & mathematical tests for v0.9b: 3D local B-Spline FFD, 2D CST + Bouzidi, CMA-ES & GP-BO."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from aero_rl import (
    AirfoilOptEnv,
    AirfoilParams,
    CSTAirfoilParams,
    FFDLattice3D,
    OutletModel,
    STLShapeOptEnv,
    TriangleMesh,
    available_backends,
    cst_airfoil_mask,
    cst_curved_links,
    cst_surface_coords,
    fit_naca4_to_cst,
    make_fastback_body_meshes,
    place_mesh_in_tunnel,
)
from aero_rl._ffd_basis import _bernstein_basis_1d, _bspline_basis_1d
from aero_rl.curved_boundary import cst_curved_links as cb_cst_curved_links
from aero_rl.ffd_3d import make_default_rear_ffd
from aero_rl.geometry import _naca4_camber_line, _naca4_half_thickness

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


def _ensure_examples_on_path() -> None:
    s = str(EXAMPLES_DIR)
    if s not in sys.path:
        sys.path.insert(0, s)


# ---------------------------------------------------------------------------
# 1. 3D Local-Support Clamped Uniform B-Spline FFD Tests
# ---------------------------------------------------------------------------


def test_bspline_basis_partition_of_unity_and_bernstein_equivalence() -> None:
    ts = np.linspace(0.0, 1.0, 257, dtype=np.float64)
    for n_cp in (2, 4, 6, 8):
        for deg in range(1, n_cp):
            vals = _bspline_basis_1d(ts, n_cp, deg)
            assert vals.shape == (ts.size, n_cp)
            assert float(vals.min()) >= -1e-15
            np.testing.assert_allclose(vals.sum(axis=1), 1.0, atol=1e-13)
            # Clamped endpoints interpolate control points 0 and n_cp - 1 exactly.
            assert vals[0, 0] == pytest.approx(1.0, abs=1e-15)
            assert np.all(vals[0, 1:] == 0.0)
            assert vals[-1, -1] == pytest.approx(1.0, abs=1e-15)
            assert np.all(vals[-1, :-1] == 0.0)

        # When degree == n_cp - 1, clamped B-spline reduces identically to Bernstein.
        b_spline = _bspline_basis_1d(ts, n_cp, n_cp - 1)
        b_bern = _bernstein_basis_1d(ts, n_cp)
        np.testing.assert_allclose(b_spline, b_bern, atol=1e-14)

    with pytest.raises(ValueError, match="degree"):
        FFDLattice3D((0, 0, 0), (1, 1, 1), n_cp=(4, 3, 2), basis="bspline", degree=(4, 2, 1))
    with pytest.raises(ValueError, match="basis"):
        FFDLattice3D((0, 0, 0), (1, 1, 1), n_cp=(4, 3, 2), basis="invalid")  # type: ignore[arg-type]


def test_bspline_ffd_strict_local_support_vs_bernstein_global() -> None:
    n_cp = (6, 3, 2)
    deg = (2, 2, 1)
    lat_bs = FFDLattice3D((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), n_cp=n_cp, basis="bspline", degree=deg)
    lat_bn = FFDLattice3D((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), n_cp=n_cp, basis="bernstein")

    # Knots on x for n=6, p=2: [0,0,0, 0.25, 0.5, 0.75, 1,1,1]. Support of i=5 is [0.5, 1.0].
    kx, _, _ = lat_bs.knot_vectors()
    np.testing.assert_allclose(kx, [0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0])

    xs = np.linspace(0.0, 1.0, 41)
    pts = np.column_stack([xs, np.full_like(xs, 0.5), np.full_like(xs, 0.5)])
    disp = np.zeros((*n_cp, 3), dtype=np.float64)
    disp[5, :, :, 1] = 0.25  # Perturb only the aftmost x-plane i = 5.

    d_bs = lat_bs.deform_points(pts, disp) - pts
    d_bn = lat_bn.deform_points(pts, disp) - pts

    front_mask = xs < 0.5 - 1e-12
    aft_mask = xs > 0.55
    # B-spline has bit-exact 0.0 displacement outside [u_5, u_8] = [0.5, 1.0].
    assert np.all(d_bs[front_mask, 1] == 0.0)
    assert float(np.max(np.abs(d_bs[aft_mask, 1]))) > 0.05
    # Bernstein bleeds globally into the entire front half.
    assert float(np.max(np.abs(d_bn[front_mask, 1]))) > 1e-3

    # Exact Bernstein equivalence when degree == n_cp - 1 in 3D.
    lat_bs_max = FFDLattice3D(
        (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), n_cp=(4, 3, 2), basis="bspline", degree=(3, 2, 1)
    )
    lat_bn_4 = FFDLattice3D((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), n_cp=(4, 3, 2), basis="bernstein")
    rng = np.random.default_rng(7)
    disp4 = rng.uniform(-0.1, 0.1, size=(4, 3, 2, 3))
    np.testing.assert_allclose(
        lat_bs_max.deform_points(pts, disp4), lat_bn_4.deform_points(pts, disp4), atol=1e-14
    )


def test_bspline_ffd_c0_c1_clamping_symmetry_and_stl_env() -> None:
    raw_body, raw_stilts = make_fastback_body_meshes(slant_deg=25.0, stilt_diameter=0.10)
    pl = place_mesh_in_tunnel(
        TriangleMesh.merge([raw_body, raw_stilts]),
        48,
        20,
        22,
        target_length=18.0,
        x_front=0.18 * 48,
        ground_clearance=0.0,
    )
    body = pl.apply(raw_body)
    stilts = pl.apply(raw_stilts)

    ffd = make_default_rear_ffd(body, basis="bspline", rear_fraction=0.55)
    assert ffd.lattice.basis == "bspline"
    assert ffd.lattice.n_cp == (6, 2, 2)
    assert ffd.lattice.degree == (2, 1, 1)
    assert ffd.n_params == 16

    # Zero displacement is exact identity.
    m0, d0 = ffd.deform(np.zeros(ffd.n_params))
    assert m0 is body
    assert np.all(d0 == 0.0)

    # C1 continuity at x = box_min[0]: slope d(disp)/ds at s = 0+ vanishes when fixed_i=(0, 1).
    z_rand = np.random.default_rng(3).uniform(-0.5, 0.5, size=ffd.n_params)
    disp = ffd.params_to_displacements(z_rand)
    s_probe = np.array([0.0, 1e-4, 2e-4], dtype=np.float64)
    p_probe = np.column_stack(
        [
            ffd.lattice.box_min[0] + s_probe * ffd.lattice.span[0],
            np.full_like(s_probe, 0.5 * (ffd.lattice.box_min[1] + ffd.lattice.box_max[1])),
            np.full_like(s_probe, ffd.lattice.box_max[2] - 0.1 * ffd.lattice.span[2]),
        ]
    )
    delta = ffd.lattice.deform_points(p_probe, disp) - p_probe
    assert np.allclose(delta[0], 0.0, atol=1e-15)
    slope = np.linalg.norm(delta[1] - delta[0]) / 1e-4
    assert slope < 1e-3  # O(s) -> 0 as s -> 0 for C1 clamping

    # Strict z-mirror symmetry on deformed mesh & STLShapeOptEnv CPU/CUDA integration.
    m_def, _ = ffd.deform(z_rand)
    z_mid = 0.5 * (body.bounds_min[2] + body.bounds_max[2])
    assert abs(0.5 * (m_def.bounds_min[2] + m_def.bounds_max[2]) - z_mid) < 1e-10

    for backend in available_backends():
        env = STLShapeOptEnv(
            nx=48,
            ny=20,
            nz=22,
            u_inlet=0.05,
            reynolds=80.0,
            ffd=ffd,
            fixed_parts=[(stilts, 2)],
            outlet=OutletModel.NSCBC,
            sponge_width=0,
            sponge_strength=0.0,
            warmup_steps=10,
            n_substeps=6,
            force_avg_window=4,
            force_sample_stride=2,
            max_steps=2,
            margin=2,
            backend=backend,
        )
        check_env(env, skip_render_check=True)
        _, info = env.reset(seed=5)
        assert info["cd"] > 0.0 and abs(info["cs"]) < 1e-4


# ---------------------------------------------------------------------------
# 2. 2D CST Airfoil + Bouzidi + AirfoilOptEnv Tests
# ---------------------------------------------------------------------------


def test_cst_fit_naca4_accuracy_and_validation() -> None:
    xs = np.linspace(0.0, 1.0, 401, dtype=np.float64)
    for naca in (AirfoilParams(m=0.0, p=0.4, t=0.12), AirfoilParams(m=0.02, p=0.4, t=0.12)):
        cst = fit_naca4_to_cst(naca, order=3)
        surf = cst_surface_coords(xs, cst)
        y_t = _naca4_half_thickness(xs, naca.t)
        y_c = _naca4_camber_line(xs, naca.m, naca.p)
        err_u = float(np.max(np.abs(surf.y_upper - (y_c + y_t))))
        err_l = float(np.max(np.abs(surf.y_lower - (y_c - y_t))))
        assert max(err_u, err_l) < 1e-3, f"NACA->CST fit error too large: {max(err_u, err_l)}"
        assert surf.min_interior_thickness >= 0.0
        assert surf.max_thickness == pytest.approx(naca.t, abs=2e-3)
        if naca.m == 0.0:
            np.testing.assert_array_equal(
                np.asarray(cst.upper_weights), -np.asarray(cst.lower_weights)
            )

    # Self-intersecting weights must be rejected by validate().
    bad = CSTAirfoilParams(
        upper_weights=(0.10, -0.15, -0.10, 0.05), lower_weights=(-0.10, 0.15, 0.10, -0.05)
    )
    with pytest.raises(ValueError, match="self-intersect"):
        bad.validate()


def test_cst_curved_links_precision_and_mirror_symmetry() -> None:
    assert cst_curved_links is cb_cst_curved_links
    nx, ny, chord = 160, 64, 42.0
    xp, yp = 0.30 * nx, 0.5 * (ny - 1)

    # Cambered aft-loaded CST at AoA=8 deg: check exact contour residual < 1e-6.
    cst_cam = CSTAirfoilParams(
        upper_weights=(0.20, 0.24, 0.22, 0.19),
        lower_weights=(-0.14, -0.10, -0.04, 0.06),
        alpha_deg=8.0,
    )
    mask = cst_airfoil_mask(nx, ny, chord, xp, yp, cst_cam)
    coords, dirs, qs = cst_curved_links(mask, chord, xp, yp, cst_cam)
    assert coords.shape[0] > 80
    assert float(qs.min()) > 0.0 and float(qs.max()) <= 1.0

    # Verify wall intersection points lie on the analytical CST contour (residual < 1e-6).
    cx2 = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.float64)
    cy2 = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.float64)
    wx = coords[:, 1].astype(np.float64) + qs.astype(np.float64) * cx2[dirs] - xp
    wy = coords[:, 0].astype(np.float64) + qs.astype(np.float64) * cy2[dirs] - yp
    ang = np.deg2rad(cst_cam.alpha_deg)
    xb = (0.25 * chord + wx * math.cos(ang) - wy * math.sin(ang)) / chord
    yb = (wx * math.sin(ang) + wy * math.cos(ang)) / chord
    interior = (xb > 1e-3) & (xb < 1.0 - 1e-3)
    surf = cst_surface_coords(xb[interior], cst_cam)
    dist = np.minimum(np.abs(yb[interior] - surf.y_upper), np.abs(yb[interior] - surf.y_lower))
    assert float(np.max(dist)) < 1e-5

    # Symmetric CST at alpha=0 must have bit-exact vertical mirror symmetry in mask and q_i.
    cst_sym = fit_naca4_to_cst(AirfoilParams(m=0.0, t=0.14, alpha_deg=0.0), order=3)
    m_sym = cst_airfoil_mask(nx, ny, chord, xp, yp, cst_sym)
    np.testing.assert_array_equal(m_sym, m_sym[::-1, :])
    c_s, d_s, q_s = cst_curved_links(m_sym, chord, xp, yp, cst_sym)
    flip_y = np.array([0, 1, 4, 3, 2, 8, 7, 6, 5], dtype=np.uint8)
    lookup = {
        (int(y), int(x), int(d)): float(q)
        for (y, x), d, q in zip(c_s, d_s, q_s, strict=True)
    }
    for (y, x), d, q in zip(c_s, d_s, q_s, strict=True):
        assert lookup[(ny - 1 - int(y), int(x), int(flip_y[int(d)]))] == pytest.approx(
            float(q), abs=1e-7
        )


@pytest.mark.parametrize("backend", available_backends())
def test_airfoil_opt_env_cst_bouzidi_nscbc(backend: str) -> None:
    env = AirfoilOptEnv(
        nx=80,
        ny=36,
        chord=16.0,
        u_inlet=0.05,
        reynolds=80.0,
        param_mode="cst",
        cst_order=3,
        min_thickness_ratio=0.12,
        action_mode="absolute",
        use_curved_boundary=True,
        outlet=OutletModel.NSCBC,
        outlet_sigma=0.25,
        use_snapshot=True,
        randomize_init=False,
        warmup_steps=20,
        n_substeps=15,
        force_avg_window=10,
        max_steps=4,
        backend=backend,
    )
    check_env(env, skip_render_check=True)
    assert env.action_space.shape == (9,)

    obs, info = env.reset(seed=0)
    assert obs["params"].shape == (9,)
    assert info["param_mode"] == "cst"
    assert info["cd"] > 0.0 and info["geometry_valid"] is True

    # Self-intersecting candidate (upper low, lower high) is rejected safely without diverging.
    bad_act = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    _, rew_bad, term_bad, _, info_bad = env.step(bad_act)
    assert not term_bad and rew_bad <= -5.0 and info_bad["geometry_valid"] is False

    # Valid cambered CST step succeeds with positive lift.
    good_act = np.array([0.0, 0.1, 0.1, 0.0, 0.0, 0.15, 0.25, 0.3, 0.35], dtype=np.float32)
    _, rew_ok, term_ok, _, info_ok = env.step(good_act)
    assert not term_ok and np.isfinite(rew_ok) and info_ok["geometry_valid"] is True
    assert info_ok["cl"] > 0.0


# ---------------------------------------------------------------------------
# 3. Pure-NumPy CMA-ES & GP-BO Mathematical Verification + Zero-Heavy-Dep Guard
# ---------------------------------------------------------------------------


def test_erf_approx_and_normal_cdf_accuracy() -> None:
    _ensure_examples_on_path()
    from _opt_core import erf_approx, normal_cdf

    xs = np.linspace(-5.0, 5.0, 1001, dtype=np.float64)
    exact_erf = np.array([math.erf(float(v)) for v in xs], dtype=np.float64)
    exact_cdf = np.array([0.5 * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in xs])
    assert float(np.max(np.abs(erf_approx(xs) - exact_erf))) < 2e-7
    assert float(np.max(np.abs(normal_cdf(xs) - exact_cdf))) < 2e-7


def test_cmaes_beats_diagonal_cem_on_rotated_ill_conditioned_valley() -> None:
    _ensure_examples_on_path()
    from _opt_core import CMAES, DiagonalCEM

    dim = 8
    rng_q = np.random.default_rng(123)
    q_mat, _ = np.linalg.qr(rng_q.standard_normal((dim, dim)))
    x_star = np.array([0.35, -0.40, 0.25, -0.30, 0.45, -0.20, 0.15, -0.35], dtype=np.float64)
    weights = np.geomspace(1.0, 400.0, dim)

    def objective(x: np.ndarray) -> float:
        rot = q_mat.T @ (x - x_star)
        return -float(np.sum(weights * (rot**2)))

    cma_vals: list[float] = []
    cem_vals: list[float] = []
    for seed in (0, 1, 2):
        cma = CMAES(dim, pop_size=12, sigma0=0.45, maximize=True, seed=seed)
        cem = DiagonalCEM(dim, pop_size=12, elite_k=4, init_std=0.55, maximize=True, seed=seed)
        for _ in range(115):  # 1,380 evals equal budget: full 8D covariance alignment
            xc = cma.ask()
            cma.tell(xc, [objective(row) for row in xc])
            xd = cem.ask()
            cem.tell(xd, [objective(row) for row in xd])
        cma_vals.append(-cma.best_value)
        cem_vals.append(-cem.best_value)

    assert float(np.mean(cma_vals)) < 0.02 * float(np.mean(cem_vals))
    assert float(np.mean(cma_vals)) < 1e-3


def test_gp_bo_beats_random_and_cem_under_low_budget() -> None:
    _ensure_examples_on_path()
    from _opt_core import DiagonalCEM, GPBayesianOptimizer

    dim = 6
    x_star = np.array([0.42, -0.55, 0.30, -0.25, 0.60, -0.45], dtype=np.float64)
    w = np.array([3.5, 2.5, 2.0, 1.5, 1.0, 0.8], dtype=np.float64)

    def objective(x: np.ndarray) -> float:
        d = x - x_star
        # Smooth multimodal landscape with correlated cross-term.
        quad = float(np.sum(w * d * d) + 1.5 * (d[0] + d[1]) ** 2)
        return -(quad + 0.15 * float(np.sum(1.0 - np.cos(3.0 * d))))

    budget = 56
    bo_scores, cem_scores, rnd_scores = [], [], []
    for seed in (0, 1):
        # Sequential EI GP-BO
        bo = GPBayesianOptimizer(dim, n_init=12, acquisition="ei", n_candidates=1024, seed=seed)
        for _ in range(budget):
            cand = bo.ask(batch_size=1)
            bo.tell(cand, [objective(cand[0])])
        bo_scores.append(bo.best_value)

        # Diagonal CEM (7 iters x 8 pop = 56 evals)
        cem = DiagonalCEM(dim, pop_size=8, elite_k=3, seed=seed)
        for _ in range(budget // 8):
            xs = cem.ask()
            cem.tell(xs, [objective(row) for row in xs])
        cem_scores.append(cem.best_value)

        # Random Search (56 evals)
        rng = np.random.default_rng(seed)
        pts = rng.uniform(-1.0, 1.0, size=(budget, dim))
        rnd_scores.append(max(objective(row) for row in pts))

    bo_err = -float(np.mean(bo_scores))
    cem_err = -float(np.mean(cem_scores))
    rnd_err = -float(np.mean(rnd_scores))
    assert bo_err < 0.15 * rnd_err
    assert bo_err < 0.25 * cem_err

    # Verify Kriging-Believer batch mode (q=4) and UCB acquisition work cleanly.
    bo_q = GPBayesianOptimizer(dim, n_init=8, acquisition="ucb", n_candidates=512, seed=7)
    for _ in range(4):
        batch = bo_q.ask(batch_size=4)
        assert batch.shape == (4, dim)
        bo_q.tell(batch, [objective(row) for row in batch])
    assert bo_q.eval_count == 16 and np.isfinite(bo_q.best_value)


def test_gp_bo_noisy_plugin_ei_and_profile_noise_estimation() -> None:
    _ensure_examples_on_path()
    from _opt_core import GPBayesianOptimizer

    dim = 5
    x_star = np.array([0.35, -0.40, 0.25, -0.30, 0.20], dtype=np.float64)
    w = np.array([2.5, 2.0, 1.5, 1.2, 0.8], dtype=np.float64)

    def true_fn(x: np.ndarray) -> float:
        d = x - x_star
        return -float(np.sum(w * d * d))

    # Add substantial Gaussian observation noise (sigma = 0.25) so naive max(y) EI is misled.
    noise_std = 0.25
    true_bests: list[float] = []
    noisy_vars: list[float] = []
    clean_vars: list[float] = []
    rnd_bests: list[float] = []
    for seed in (0, 1, 2):
        rng_n = np.random.default_rng(100 + seed)
        bo = GPBayesianOptimizer(
            dim, n_init=12, acquisition="ei", n_candidates=1024, trust_region=False, seed=seed
        )
        assert not bo.trust_region_enabled
        best_true = -np.inf
        for _ in range(56):
            cand = bo.ask(batch_size=1)
            tv = true_fn(cand[0])
            best_true = max(best_true, tv)
            bo.tell(cand, [tv + float(rng_n.normal(0.0, noise_std))])
        true_bests.append(best_true)
        noisy_vars.append(bo._noise_var)

        # Clean noiseless reference on same budget to verify noise variance adaptation.
        bo_clean = GPBayesianOptimizer(
            dim, n_init=12, acquisition="ei", n_candidates=1024, trust_region=False, seed=seed
        )
        for _ in range(56):
            cand = bo_clean.ask(batch_size=1)
            bo_clean.tell(cand, [true_fn(cand[0])])
        clean_vars.append(bo_clean._noise_var)

        rng_r = np.random.default_rng(200 + seed)
        pts = rng_r.uniform(-1.0, 1.0, size=(56, dim))
        rnd_bests.append(max(true_fn(row) for row in pts))

    # GP-BO must infer far larger noise variance on noisy targets and beat random decisively.
    assert float(np.mean(noisy_vars)) > 5e-3
    assert float(np.mean(noisy_vars)) > 4.0 * float(np.mean(clean_vars))
    assert -float(np.mean(true_bests)) < 0.25 * (-float(np.mean(rnd_bests)))


def test_gp_bo_16d_turbo_trust_region_beats_global_lhs() -> None:
    _ensure_examples_on_path()
    from _opt_core import GPBayesianOptimizer

    dim = 16
    rng_t = np.random.default_rng(99)
    x_star = rng_t.uniform(-0.55, 0.55, size=dim)
    # Effective low-rank + anisotropic weights mimicking 16D B-Spline FFD.
    weights = np.geomspace(4.0, 0.25, dim)

    def objective(x: np.ndarray) -> float:
        d = x - x_star
        return -float(np.sum(weights * (d**2)))

    budget = 96
    turbo_errs: list[float] = []
    global_errs: list[float] = []
    for seed in (0, 1, 2):
        bo_tr = GPBayesianOptimizer(
            dim, n_init=18, acquisition="ei", n_candidates=1024, trust_region="auto", seed=seed
        )
        assert bo_tr.trust_region_enabled
        bo_gl = GPBayesianOptimizer(
            dim, n_init=18, acquisition="ei", n_candidates=1024, trust_region=False, seed=seed
        )
        assert not bo_gl.trust_region_enabled
        for _ in range(budget):
            c_tr = bo_tr.ask(batch_size=1)
            bo_tr.tell(c_tr, [objective(c_tr[0])])
            c_gl = bo_gl.ask(batch_size=1)
            bo_gl.tell(c_gl, [objective(c_gl[0])])
        turbo_errs.append(-bo_tr.best_value)
        global_errs.append(-bo_gl.best_value)

    assert float(np.mean(turbo_errs)) < 0.65 * float(np.mean(global_errs))


def test_zero_heavy_deps_for_aero_rl_and_opt_core() -> None:
    code = f"""
import importlib.abc, sys
BANNED = {{
    'scipy', 'torch', 'cma', 'botorch', 'matplotlib',
    'PIL', 'pyvista', 'trimesh', 'stable_baselines3',
}}
class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in BANNED:
            raise ImportError(f'Blocked heavy dependency: {{fullname}}')
        return None
sys.meta_path.insert(0, Blocker())
sys.path.insert(0, {str(EXAMPLES_DIR)!r})

import numpy as np
import aero_rl
from _opt_core import CMAES, DiagonalCEM, GPBayesianOptimizer

lat = aero_rl.FFDLattice3D((0, 0, 0), (1, 1, 1), n_cp=(6, 2, 2), basis='bspline', degree=(2, 1, 1))
assert lat.basis == 'bspline'
cst = aero_rl.fit_naca4_to_cst(aero_rl.AirfoilParams(), order=3)
assert aero_rl.cst_surface_coords(np.linspace(0, 1, 21), cst).max_thickness > 0.11

opts = (
    DiagonalCEM(3, pop_size=6, seed=0),
    CMAES(3, pop_size=6, seed=0),
    GPBayesianOptimizer(3, n_init=4, n_candidates=128, seed=0),
)
for opt in opts:
    xs = opt.ask(batch_size=4 if isinstance(opt, GPBayesianOptimizer) else None)
    vals = [-float(np.sum(row**2)) for row in xs]
    opt.tell(xs, vals)
    assert np.isfinite(opt.best_value)
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
