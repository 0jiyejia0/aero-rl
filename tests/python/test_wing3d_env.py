"""Unit tests for 3D geometry, 3D slice vorticity/tri-view render, and Wing3DOptEnv."""

import subprocess
import sys

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from aero_rl import (
    Wing3DOptEnv,
    Wing3DParams,
    available_backends,
    compute_slice_speed_xz,
    compute_slice_vorticity_xy,
    compute_slice_vorticity_yz,
    render_3d_comparison_frame,
    render_3d_triview_frame,
    sphere_mask,
    wing3d_mask,
)

try:
    import torch
except ImportError:  # pragma: no cover - optional [rl] dependency
    torch = None

HAS_CUDA = "cuda" in available_backends()
HAS_TORCH = torch is not None
HAS_TORCH_CUDA = bool(HAS_TORCH and torch.cuda.is_available())


def test_sphere_and_wing3d_mask_contract_symmetry_and_constant_area() -> None:
    s_mask = sphere_mask(24, 20, 20, cx=11.5, cy=9.5, cz=9.5, radius=4.0)
    assert s_mask.shape == (20, 20, 24) and s_mask.dtype == np.uint8 and s_mask.flags.c_contiguous
    assert np.array_equal(s_mask, s_mask[::-1, :, :])
    assert np.array_equal(s_mask, s_mask[:, ::-1, :])

    # 6-face safety margin violation must raise ValueError.
    with pytest.raises(ValueError, match="margin"):
        sphere_mask(24, 20, 20, cx=1.5, cy=9.5, cz=9.5, radius=3.0, margin=2)
    with pytest.raises(ValueError, match="margin"):
        sphere_mask(24, 20, 20, cx=11.5, cy=9.5, cz=18.5, radius=3.0, margin=2)

    areas: list[float] = []
    for taper in (0.50, 0.75, 1.00):
        params = Wing3DParams(m=0.04, alpha_deg=10.0, twist_deg=-5.0, taper_ratio=taper)
        w_mask, area = wing3d_mask(
            96, 48, 48, mean_chord=18.0, span=26.0, x_pivot=26.9, y_pivot=23.5, params=params
        )
        assert w_mask.shape == (48, 48, 96) and w_mask.dtype == np.uint8
        assert w_mask.flags.c_contiguous
        # Exact bit-for-bit spanwise symmetry ensures Cs ~ 0.
        assert np.array_equal(w_mask, w_mask[::-1, :, :])
        areas.append(area)
    # Constant-area taper parameterization preserves exact planform area S_ref across taper ratios.
    assert areas[0] == pytest.approx(areas[1], rel=1e-12)
    assert areas[1] == pytest.approx(areas[2], rel=1e-12)

    with pytest.raises(ValueError, match="thickness"):
        wing3d_mask(64, 32, 32, 12.0, 16.0, 18.0, 15.5, thickness=0.05)
    with pytest.raises(ValueError, match="taper_ratio"):
        Wing3DParams(taper_ratio=0.2).validate()
    with pytest.raises(ValueError, match="margin"):
        wing3d_mask(64, 32, 32, 12.0, 30.0, 18.0, 15.5, margin=2)


def test_3d_slice_vorticity_rigid_body_rotation_and_lazy_import() -> None:
    nz, ny, nx = 16, 18, 20
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    # Rigid-body rotation around +z: u = (-omega * y, +omega * x, 0) -> omega_z = +2 * omega.
    omega = 0.25
    wz = compute_slice_vorticity_xy(-omega * yy, omega * xx, z_index=nz // 2)
    assert wz.shape == (ny, nx) and wz.dtype == np.float32
    assert np.allclose(wz[1:-1, 1:-1], 2.0 * omega, atol=1e-4)

    # Rigid-body rotation around +x: u = (0, -omega * z, +omega * y) -> omega_x = +2 * omega.
    wx = compute_slice_vorticity_yz(-omega * zz, omega * yy, x_index=nx // 2)
    assert wx.shape == (nz, ny) and wx.dtype == np.float32
    assert np.allclose(wx[1:-1, 1:-1], 2.0 * omega, atol=1e-4)

    mask = np.zeros((nz, ny, nx), dtype=np.uint8)
    mask[:, ny // 2, 5:8] = 1
    spd = compute_slice_speed_xz(
        np.full((nz, ny, nx), 0.3, dtype=np.float32),
        np.full((nz, ny, nx), 0.4, dtype=np.float32),
        np.zeros((nz, ny, nx), dtype=np.float32),
        mask=mask,
        y_index=ny // 2,
    )
    assert spd.shape == (nz, nx)
    assert np.all(spd[:, 5:8] == 0.0)
    assert np.allclose(spd[:, 0], 0.5, atol=1e-5)

    # Importing aero_rl must stay free of matplotlib, PIL, and torch.
    probe = (
        "import sys, aero_rl; "
        "assert 'matplotlib' not in sys.modules; "
        "assert 'PIL' not in sys.modules; "
        "assert 'torch' not in sys.modules"
    )
    subprocess.check_call([sys.executable, "-c", probe])


def _make_fast_env(backend: str = "cpu", **kwargs: object) -> Wing3DOptEnv:
    defaults: dict[str, object] = {
        "nx": 48,
        "ny": 24,
        "nz": 24,
        "mean_chord": 10.0,
        "span": 12.0,
        "u_inlet": 0.06,
        "reynolds": 60.0,
        "backend": backend,
        "warmup_steps": 25,
        "n_substeps": 15,
        "force_avg_window": 10,
        "force_sample_stride": 5,
        "max_steps": 3,
    }
    defaults.update(kwargs)
    return Wing3DOptEnv(**defaults)  # type: ignore[arg-type]


@pytest.mark.parametrize("objective", ["lift_to_drag", "drag"])
def test_wing3d_env_check_env_cpu_and_optional_cuda(objective: str) -> None:
    for backend in available_backends():
        env = _make_fast_env(backend=backend, objective=objective)
        check_env(env, skip_render_check=True)
        env.close()

    with pytest.raises(ValueError, match="Unknown"):
        _make_fast_env(backend="tpu")


def test_wing3d_env_seed_reproducibility_and_owned_observations() -> None:
    e1, e2 = _make_fast_env(backend="cpu"), _make_fast_env(backend="cpu")
    obs1, info1 = e1.reset(seed=123)
    obs2, info2 = e2.reset(seed=123)
    for key in ("xy_mid", "xz_mid", "yz_wake", "params"):
        assert np.array_equal(obs1[key], obs2[key])
    assert info1["cd"] == pytest.approx(info2["cd"], abs=1e-7)

    # Saved reset observation must not be overwritten in-place by subsequent step().
    snap_xy = obs1["xy_mid"].copy()
    snap_yz = obs1["yz_wake"].copy()
    action = np.array([0.8, 0.9, -0.5, -0.6], dtype=np.float32)
    next1, r1, _, _, i1 = e1.step(action)
    next2, r2, _, _, i2 = e2.step(action)

    assert np.array_equal(obs1["xy_mid"], snap_xy)
    assert np.array_equal(obs1["yz_wake"], snap_yz)
    assert not np.array_equal(obs1["xy_mid"], next1["xy_mid"])
    assert r1 == pytest.approx(r2, abs=1e-7)
    assert i1["lift_to_drag"] == pytest.approx(i2["lift_to_drag"], abs=1e-7)
    assert abs(i1["cs"]) < 1e-3
    e1.close()
    e2.close()


def test_wing3d_env_bounds_render_and_divergence_termination() -> None:
    env = _make_fast_env(backend="cpu", randomize_init=False, render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    for _ in range(3):
        obs, _, _, _, info = env.step(np.array([-1.0, 1.0, -1.0, -1.0], dtype=np.float32))
        assert env.observation_space.contains(obs)
        assert not info["diverged"]

    frame = env.render()
    assert frame is not None and frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
    assert int(frame.max()) > int(frame.min())

    # Verify 2x3 comparison frame helper directly on solver views.
    s = env._solver
    assert env._mask is not None
    bundle = (s.velocity_x(), s.velocity_y(), s.velocity_z(), env._mask)
    comp = render_3d_comparison_frame(bundle, bundle, dpi=60)
    assert comp.ndim == 3 and comp.shape[2] == 3 and comp.dtype == np.uint8

    # Also check direct 1x3 render_3d_triview_frame helper.
    tri = render_3d_triview_frame(*bundle, title="Test Tri-View", dpi=60)
    assert tri.ndim == 3 and tri.shape[2] == 3 and tri.dtype == np.uint8
    env.close()

    # Supersonic + near-zero viscosity regime must terminate safely with finite penalty & obs.
    bad_env = _make_fast_env(
        backend="cpu", u_inlet=0.85, reynolds=50_000.0,
        warmup_steps=10, n_substeps=120, force_avg_window=10, randomize_init=False,
    )
    bad_env.reset(seed=0)
    bad_obs, reward, terminated, truncated, bad_info = bad_env.step(np.zeros(4, dtype=np.float32))
    assert terminated and not truncated and bad_info["diverged"]
    assert reward == pytest.approx(-20.0)
    assert bad_env.observation_space.contains(bad_obs)
    for arr in bad_obs.values():
        assert np.all(np.isfinite(arr))
    bad_env.close()


@pytest.mark.skipif(not HAS_TORCH, reason="Requires optional PyTorch dependency")
def test_wing3d_env_flow_gpu_tensor_dlpack() -> None:
    assert torch is not None
    backends = ["cpu"] + (["cuda"] if (HAS_CUDA and HAS_TORCH_CUDA) else [])
    for backend in backends:
        env = _make_fast_env(backend=backend, randomize_init=False)
        env.reset(seed=7)
        t0 = env.flow_gpu_tensor()
        assert tuple(t0.shape) == (4, 24, 24, 48)
        assert t0.dtype == torch.float32
        assert t0.is_cuda == (backend == "cuda")
        assert np.array_equal(t0[0].cpu().numpy(), env._solver.density())
        assert np.array_equal(t0[3].cpu().numpy(), env._solver.velocity_z())

        # Owned stacked tensor must remain unaffected by subsequent env.step().
        snap = t0.clone()
        env.step(np.array([0.5, 0.5, -0.3, -0.3], dtype=np.float32))
        assert torch.equal(t0, snap)
        env.close()
