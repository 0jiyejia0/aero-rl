"""Unit tests for v0.8a GPU-Native RL core, pure-NumPy ERA/OKID-LQG, and privileged state."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aero_rl import (
    AirfoilParams,
    ProbeArray,
    VectorizedAirfoilStallAFCEnv,
    VectorizedCylinderAFCEnv,
    available_backends,
    cylinder_mask,
    cylinder_surface_probes,
    cylinder_wake_probes,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


def _ensure_examples_on_path() -> None:
    s = str(EXAMPLES_DIR)
    if s not in sys.path:
        sys.path.insert(0, s)


# ---------------------------------------------------------------------------
# 1. Core package zero heavy-dependency guard & Pure-NumPy ERA/OKID-LQG guard
# ---------------------------------------------------------------------------


def test_import_aero_rl_zero_heavy_deps_after_v08a() -> None:
    code = (
        "import sys, aero_rl\n"
        "forbidden = ('torch', 'scipy', 'stable_baselines3', 'matplotlib', 'PIL', 'pyvista')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Unexpected heavy imports: {loaded}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_era_lqg_pure_numpy_without_torch_or_scipy() -> None:
    code = f"""
import sys
class _BlockHeavy:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split('.')[0]
        if root in ('torch', 'scipy'):
            raise ImportError(f'Blocked {{fullname}}')
        return None
sys.meta_path.insert(0, _BlockHeavy())
sys.path.insert(0, {str(EXAMPLES_DIR)!r})
import numpy as np
from _rl_core.era_lqg import solve_dare_numpy, dare_residual, fit_okid_era
A = np.array([[0.9, 0.2], [-0.1, 0.85]])
B = np.array([[0.0], [1.0]])
Q = np.eye(2)
R = np.array([[0.5]])
P, K = solve_dare_numpy(A, B, Q, R)
assert dare_residual(A, B, Q, R, P) < 1e-12
assert np.max(np.abs(np.linalg.eigvals(A - B @ K))) < 1.0
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. Pure-NumPy DARE (SDA), OKID/ERA eigenvalue recovery, and LQG stabilization
# ---------------------------------------------------------------------------


def test_solve_dare_numpy_residual_below_1e10() -> None:
    _ensure_examples_on_path()
    from _rl_core.era_lqg import dare_residual, solve_dare_numpy

    # Case 1: Unstable 2D double-integrator-like system (open-loop rho > 1).
    A1 = np.array([[1.05, 0.25], [0.0, 1.02]], dtype=np.float64)
    B1 = np.array([[0.05], [0.4]], dtype=np.float64)
    Q1 = np.diag([2.0, 0.5])
    R1 = np.array([[0.8]])
    P1, K1 = solve_dare_numpy(A1, B1, Q1, R1)
    assert dare_residual(A1, B1, Q1, R1, P1) < 1e-12
    assert np.allclose(P1, P1.T, atol=1e-12)
    assert np.max(np.abs(np.linalg.eigvals(A1 - B1 @ K1))) < 1.0

    # Case 2: 6D MIMO coupled oscillatory system.
    rng = np.random.default_rng(123)
    M = rng.normal(0.0, 0.45, size=(6, 6))
    A2 = 0.85 * M / max(1.0, float(np.max(np.abs(np.linalg.eigvals(M)))))
    B2 = rng.normal(0.0, 1.0, size=(6, 2))
    C2 = rng.normal(0.0, 1.0, size=(3, 6))
    Q2 = C2.T @ C2 + 1e-2 * np.eye(6)
    R2 = np.diag([0.5, 1.5])
    P2, K2 = solve_dare_numpy(A2, B2, Q2, R2)
    assert dare_residual(A2, B2, Q2, R2, P2) < 1e-11
    assert np.max(np.abs(np.linalg.eigvals(A2 - B2 @ K2))) < 1.0


def test_okid_era_recovers_synthetic_eigenvalues_and_lqg_stabilizes() -> None:
    _ensure_examples_on_path()
    from _rl_core.era_lqg import build_lqg_from_model, fit_okid_era, generate_prbs_excitation

    # Synthetic 4-state damped oscillatory system with two distinct conjugate-pair modes.
    r1, th1 = 0.92, 0.35
    r2, th2 = 0.80, 0.95
    A_true = np.array(
        [
            [r1 * np.cos(th1), -r1 * np.sin(th1), 0.0, 0.0],
            [r1 * np.sin(th1), r1 * np.cos(th1), 0.0, 0.0],
            [0.0, 0.0, r2 * np.cos(th2), -r2 * np.sin(th2)],
            [0.0, 0.0, r2 * np.sin(th2), r2 * np.cos(th2)],
        ],
        dtype=np.float64,
    )
    B_true = np.array([[0.8], [0.2], [0.5], [-0.4]], dtype=np.float64)
    C_true = np.array(
        [[1.0, 0.3, 0.5, -0.2], [-0.4, 0.9, 0.2, 0.7], [0.2, -0.5, 0.8, 0.4]],
        dtype=np.float64,
    )

    n_steps = 400
    u_seq = generate_prbs_excitation(n_steps, amplitude=1.0, hold_steps=1, seed=7)
    x = np.zeros(4, dtype=np.float64)
    Y = np.zeros((n_steps, 3), dtype=np.float64)
    for t in range(n_steps):
        Y[t] = C_true @ x
        x = A_true @ x + B_true[:, 0] * u_seq[t]

    model = fit_okid_era(U=u_seq, Y=Y, order=4, okid_q=10, ridge=0.0, strictly_proper=True)
    assert model.A.shape == (4, 4)
    assert model.spectral_radius < 1.0

    eig_true = np.sort_complex(np.linalg.eigvals(A_true))
    eig_id = np.sort_complex(np.linalg.eigvals(model.A))
    assert float(np.max(np.abs(eig_true - eig_id))) < 1e-4

    # Closed-loop LQG regulator on the same plant reduces oscillation energy vs uncontrolled.
    ctrl = build_lqg_from_model(
        model,
        y_mean=np.zeros(3, dtype=np.float64),
        strip_prev_action=False,
        r_weight=0.5,
        q_process=1.0,
        r_sensor=0.1,
    )
    x0 = np.array([1.0, -0.5, 0.8, -0.6], dtype=np.float64)
    x_unc, x_ctl = x0.copy(), x0.copy()
    e_unc = e_ctl = 0.0
    ctrl.reset()
    for _ in range(80):
        y_unc = C_true @ x_unc
        e_unc += float(np.dot(y_unc, y_unc))
        x_unc = A_true @ x_unc

        y_ctl = C_true @ x_ctl
        e_ctl += float(np.dot(y_ctl, y_ctl))
        u_t = ctrl.act(y_ctl)
        assert -1.0 <= u_t <= 1.0
        x_ctl = A_true @ x_ctl + B_true[:, 0] * u_t
    assert e_ctl < 0.7 * e_unc


# ---------------------------------------------------------------------------
# 3. TanhNormal, ScaledBeta, RunningReturnNormalizer, and Exact ReflectionOp
# ---------------------------------------------------------------------------


def test_tanh_normal_conservation_and_extreme_u_stability() -> None:
    torch = pytest.importorskip("torch")
    _ensure_examples_on_path()
    from _rl_core.distributions import RunningReturnNormalizer, ScaledBeta, TanhNormal

    # Numerical quadrature: integral_{-1}^{1} pi(a) da == 1 via da = sech^2(u) du.
    u_grid = torch.linspace(-12.0, 12.0, 20001, dtype=torch.float64)
    du = float(u_grid[1] - u_grid[0])
    for mu_val, std_val in ((0.0, 1.0), (1.3, 0.45), (-2.1, 1.7)):
        loc = torch.full((u_grid.shape[0], 1), mu_val, dtype=torch.float64)
        scale = torch.full((u_grid.shape[0], 1), std_val, dtype=torch.float64)
        dist = TanhNormal(loc, scale)
        lp = dist.log_prob_from_pre_tanh(u_grid.unsqueeze(-1))
        sech2 = 1.0 - torch.tanh(u_grid) ** 2
        integral = float(torch.sum(torch.exp(lp) * sech2).item() * du)
        assert abs(integral - 1.0) < 1e-4

    # Extreme pre-tanh u = +-20: zero NaN/Inf and exact even Jacobian symmetry.
    u_ext = torch.tensor([[20.0], [-20.0], [0.0]], dtype=torch.float32)
    dist_sym = TanhNormal(torch.zeros_like(u_ext), torch.ones_like(u_ext))
    lp_ext = dist_sym.log_prob_from_pre_tanh(u_ext)
    assert torch.all(torch.isfinite(lp_ext))
    assert abs(float(lp_ext[0] - lp_ext[1])) < 1e-5

    # ScaledBeta smoke: samples strictly in [-1, 1], finite log-prob and entropy.
    beta_d = ScaledBeta(torch.tensor([[0.5], [-1.0]]), torch.tensor([[-0.2], [1.2]]))
    a_b, z_b = beta_d.sample_with_pre_tanh()
    assert torch.all((a_b >= -1.0) & (a_b <= 1.0))
    assert torch.all(torch.isfinite(beta_d.log_prob_from_pre_tanh(z_b)))
    assert torch.all(torch.isfinite(beta_d.entropy_estimate()))

    # RunningReturnNormalizer never shifts zero reward (zero-mean preservation).
    norm = RunningReturnNormalizer(num_envs=4, gamma=0.99)
    for _ in range(10):
        norm.normalize(torch.full((4,), 2.0), torch.zeros(4))
    z_out = norm.normalize(torch.zeros(4), torch.zeros(4))
    assert torch.allclose(z_out, torch.zeros(4), atol=1e-7)


def test_reflection_involution_and_exact_odd_equivariance() -> None:
    torch = pytest.importorskip("torch")
    _ensure_examples_on_path()
    from _rl_core.distributions import build_cylinder_reflection_op
    from _rl_core.models import AsymmetricActorCriticGRU, AsymmetricActorCriticMLP
    from _rl_core.sac_batched import SquashedGaussianActor

    nx, ny, d = 80, 32, 8.0
    cx, cy = 0.2 * nx, 0.5 * (ny - 1)
    mask = cylinder_mask(nx, ny, cx, cy, 0.5 * d)

    for layout in ("wake", "surface"):
        coords = (
            cylinder_wake_probes(nx, ny, cx, cy, d, mask=mask, margin=1, x_max=nx - 8)
            if layout == "wake"
            else cylinder_surface_probes(nx, ny, cx, cy, d, mask=mask, margin=1, x_max=nx - 8)
        )
        fields = ("pressure", "ux", "uy") if layout == "wake" else ("pressure",)
        probes = ProbeArray(coords=coords, nx=nx, ny=ny, mask=mask, fields=fields)
        hist = 2 if layout == "wake" else 1
        op = build_cylinder_reflection_op(probes, ny=ny, history_len=hist, include_prev_action=True)

        rng = torch.Generator().manual_seed(42)
        s = torch.randn((5, op.dim), generator=rng)
        ps = op.apply(s)
        # Exact involution P^2 = I.
        assert torch.allclose(op.apply(ps), s, atol=1e-6)

        # 1. Equivariant Tanh-MLP: pi(-a | P s) == pi(a | s) & mean(P s) == -mean(s).
        mlp = AsymmetricActorCriticMLP(op.dim, hidden_size=32, reflection_op=op)
        u = torch.randn((5, 1), generator=rng)
        d_s = mlp._actor_dist(s)
        d_ps = mlp._actor_dist(ps)
        assert float(torch.max(torch.abs(d_s.mode() + d_ps.mode())).item()) < 1e-6
        lp_s = d_s.log_prob_from_pre_tanh(u)
        lp_ps = d_ps.log_prob_from_pre_tanh(-u)
        assert float(torch.max(torch.abs(lp_s - lp_ps)).item()) < 1e-5
        # Symmetric state s_even = 0.5 * (s + P s) must yield exact zero DC bias.
        s_sym = 0.5 * (s + ps)
        assert float(torch.max(torch.abs(mlp._actor_dist(s_sym).mode())).item()) < 1e-6

        # 2. Equivariant GRU over multi-step sequence (T=6, B=4).
        gru = AsymmetricActorCriticGRU(op.dim, hidden_size=24, aux_dim=5, reflection_op=op)
        seq = torch.randn((6, 4, op.dim), generator=rng)
        pseq = op.apply(seq)
        u_seq = torch.randn((6, 4, 1), generator=rng)
        ep = torch.zeros((6, 4))
        ep[0] = 1.0
        h0 = gru.initial_hidden(4, seq.device)
        lp1, _, _, _, _ = gru.evaluate_sequence(seq, seq, u_seq, ep, h0)
        lp2, _, _, _, _ = gru.evaluate_sequence(pseq, pseq, -u_seq, ep, h0)
        assert float(torch.max(torch.abs(lp1 - lp2)).item()) < 1e-5

        # 3. Equivariant SAC Actor.
        sac_actor = SquashedGaussianActor(op.dim, hidden_size=32, reflection_op=op)
        ds1, ds2 = sac_actor.dist(s), sac_actor.dist(ps)
        assert float(torch.max(torch.abs(ds1.mode() + ds2.mode())).item()) < 1e-6
        lp_diff = torch.abs(
            ds1.log_prob_from_pre_tanh(u) - ds2.log_prob_from_pre_tanh(-u)
        )
        assert float(torch.max(lp_diff).item()) < 1e-5


# ---------------------------------------------------------------------------
# 4. Asymmetric GRU-PPO BPTT equivalence, zero leakage & truncation bootstrap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("equivariant", [False, True])
def test_asymmetric_gru_bptt_equivalence_and_zero_leakage(equivariant: bool) -> None:
    torch = pytest.importorskip("torch")
    _ensure_examples_on_path()
    from _rl_core.distributions import ReflectionOp
    from _rl_core.models import AsymmetricActorCriticGRU

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        torch.manual_seed(11)
        a_dim, c_dim, aux_dim = 8, 14, 5
        refl = (
            ReflectionOp(
                np.array([1, 0, 3, 2, 5, 4, 6, 7], dtype=np.int64),
                np.array([1, 1, 1, 1, -1, -1, 1, -1], dtype=np.float32),
            )
            if equivariant
            else None
        )
        agent = AsymmetricActorCriticGRU(
            actor_obs_dim=a_dim,
            critic_obs_dim=c_dim,
            hidden_size=16,
            aux_dim=aux_dim,
            reflection_op=refl,
        ).to(dev)

        t_steps, b_envs = 9, 3
        obs_seq = torch.randn((t_steps, b_envs, a_dim), device=dev)
        priv_seq = torch.randn((t_steps, b_envs, c_dim), device=dev)
        raw_act_seq = torch.randn((t_steps, b_envs, 1), device=dev)
        ep_starts = torch.zeros((t_steps, b_envs), device=dev)
        ep_starts[0] = 1.0
        ep_starts[4, 1] = 1.0
        ep_starts[6, 0] = 1.0
        init_h = torch.randn((agent.n_hidden_slots, b_envs, 16), device=dev)

        # Reference step-by-step recurrence.
        h = init_h.clone()
        step_lp, step_v = [], []
        for t in range(t_steps):
            h = h * (1.0 - ep_starts[t]).view(1, b_envs, 1)
            _, _, lp, _, v, h = agent.step(obs_seq[t], h, priv_seq[t], raw_act_seq[t])
            step_lp.append(lp)
            step_v.append(v)
        ref_lp = torch.stack(step_lp, dim=0)
        ref_v = torch.stack(step_v, dim=0)

        # Fused chunked cuDNN BPTT.
        seq_lp, _, seq_v, seq_aux, h_final = agent.evaluate_sequence(
            obs_seq, priv_seq, raw_act_seq, ep_starts, init_h
        )
        assert seq_aux is not None and seq_aux.shape == (t_steps, b_envs, aux_dim)
        assert float(torch.max(torch.abs(seq_lp - ref_lp)).item()) < 1e-5
        assert float(torch.max(torch.abs(seq_v - ref_v)).item()) < 1e-5
        assert float(torch.max(torch.abs(h_final - h)).item()) < 1e-5

        # Zero cross-episode gradient leakage across ep_starts[4, 1] == 1.
        obs_req = obs_seq.clone().detach().requires_grad_(True)
        priv_req = priv_seq.clone().detach().requires_grad_(True)
        lp_g, _, v_g, aux_g, _ = agent.evaluate_sequence(
            obs_req, priv_req, raw_act_seq, ep_starts, init_h
        )
        assert aux_g is not None
        loss_after = lp_g[4:, 1].sum() + v_g[4:, 1].sum() + aux_g[4:, 1].sum()
        loss_after.backward()
        assert obs_req.grad is not None and priv_req.grad is not None
        assert float(torch.max(torch.abs(obs_req.grad[:4, 1])).item()) == 0.0
        assert float(torch.max(torch.abs(priv_req.grad[:4, 1])).item()) == 0.0


def test_asymmetric_truncation_bootstrap_uses_final_privileged_obs() -> None:
    torch = pytest.importorskip("torch")
    _ensure_examples_on_path()
    from _rl_core._ppo_rollout import alloc_rollout_buffers, collect_rollout_v2
    from _rl_core.models import AsymmetricActorCriticGRU

    class _DummyVecEnv:
        num_envs = 2

        def step_gpu(self, action: torch.Tensor):
            next_obs = torch.zeros((2, 4))
            next_priv = torch.zeros((2, 6))
            final_priv = torch.tensor([[3.0] * 6, [-2.0] * 6])
            rew = torch.tensor([1.0, 1.0])
            # Slot 0: truncated (bootstraps final_priv[0]); Slot 1: terminated (no bootstrap).
            term = torch.tensor([False, True])
            trunc = torch.tensor([True, False])
            info = {
                "privileged_obs_gpu": next_priv,
                "final_obs_gpu": torch.ones((2, 4)),
                "final_privileged_obs_gpu": final_priv,
                "aux_physics_gpu": torch.zeros((2, 3)),
            }
            return next_obs, rew, term, trunc, info

    torch.manual_seed(0)
    agent = AsymmetricActorCriticGRU(4, 6, hidden_size=8, aux_dim=3)
    bufs = alloc_rollout_buffers(1, 2, 4, 6, 3, torch.device("cpu"))
    obs0 = torch.zeros((2, 4))
    priv0 = torch.zeros((2, 6))
    h0 = agent.initial_hidden(2, torch.device("cpu"))
    # Compute expected pre-reset h_next and V(final_priv[0], h_next).
    with torch.no_grad():
        _, _, _, _, _, h_next = agent.step(obs0, h0, priv0)
        expected_v_final = float(
            agent.value_step(torch.tensor([[3.0] * 6]), h_next[:, 0:1]).item()
        )
    gamma = 0.95
    collect_rollout_v2(
        _DummyVecEnv(), agent, obs0, priv0, torch.zeros((2, 3)), h0,
        torch.ones(2), bufs, normalizer=None, asymmetric=True, gamma=gamma, gae_lambda=0.95,
    )
    assert abs(float(bufs["rew"][0, 0].item()) - (1.0 + gamma * expected_v_final)) < 1e-5
    assert abs(float(bufs["rew"][0, 1].item()) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# 5. Batched SAC VRAM buffer, truncation masking, and finite update check
# ---------------------------------------------------------------------------


def test_batched_sac_buffer_wrap_truncation_mask_and_update() -> None:
    torch = pytest.importorskip("torch")
    _ensure_examples_on_path()
    from _rl_core.distributions import ReflectionOp
    from _rl_core.replay_buffer import VRAMReplayBuffer, resolve_real_next
    from _rl_core.sac_batched import BatchedSACAgent, SACConfig

    buf = VRAMReplayBuffer(capacity=6, obs_dim=4, priv_dim=8, act_dim=1)
    # Test wrap-around + resolve_real_next.
    next_obs = torch.zeros((4, 4))
    final_obs = torch.full((4, 4), 7.0)
    done = torch.tensor([False, True, False, True])
    resolved = resolve_real_next(next_obs, final_obs, done)
    assert torch.allclose(resolved[1], torch.full((4,), 7.0))
    assert torch.allclose(resolved[0], torch.zeros(4))

    for k in range(3):
        buf.add_batch(
            torch.full((4, 4), float(k)),
            torch.zeros((4, 1)),
            torch.ones(4),
            torch.full((4, 4), float(k + 1)),
            torch.tensor([False, True, False, False]),
            priv_obs=torch.full((4, 8), float(k)),
            next_priv_obs=torch.full((4, 8), float(k + 1)),
        )
    assert buf.size == 6 and buf.ptr == 0

    # Verify terminated vs. truncated Bellman target masking explicitly.
    refl = ReflectionOp(
        np.array([1, 0, 2, 3], dtype=np.int64), np.array([1, 1, -1, -1], dtype=np.float32)
    )
    cfg = SACConfig(hidden_size=32, asymmetric=True, equivariant=True, gamma=0.95)
    agent = BatchedSACAgent(obs_dim=4, critic_obs_dim=8, cfg=cfg, reflection_op=refl)
    # Set critic_target weights so target Q is clearly non-zero.
    with torch.no_grad():
        for m in (agent.critic_target.q1, agent.critic_target.q2):
            m[-1].bias.fill_(5.0)
        for m in (agent.critic.q1, agent.critic.q2):
            m[-1].bias.fill_(0.0)

    # Identical transitions except term=0 (truncated) vs term=1 (terminated).
    batch_trunc = {
        "obs": torch.zeros((16, 4)),
        "act": torch.zeros((16, 1)),
        "rew": torch.ones(16),
        "next_obs": torch.zeros((16, 4)),
        "term": torch.zeros(16),
        "priv_obs": torch.zeros((16, 8)),
        "next_priv_obs": torch.zeros((16, 8)),
    }
    batch_term = dict(batch_trunc, term=torch.ones(16))
    s_trunc = agent.update(batch_trunc)
    s_term = agent.update(batch_term)
    assert all(np.isfinite(v) for v in s_trunc.values())
    assert all(np.isfinite(v) for v in s_term.values())
    # Truncated target ~ 1 + 0.95*5 = 5.75 (large q_loss), terminated target ~ 1.0 (much smaller).
    assert s_trunc["q_loss"] > 5.0 * s_term["q_loss"]


# ---------------------------------------------------------------------------
# 6. Privileged state interface & CPU/CUDA parity on both Vectorized AFC envs
# ---------------------------------------------------------------------------


def test_vectorized_cylinder_and_airfoil_privileged_state_and_parity() -> None:
    torch = pytest.importorskip("torch")

    # 1. Cylinder default (False) omits privileged keys; True emits exact pre-reset tensors.
    cyl_kw = dict(
        num_envs=2, nx=80, ny=32, diameter=8.0, reynolds=80.0,
        sponge_width=6, sponge_strength=0.4, probe_layout="surface",
        history_len=1, warmup_steps=16, baseline_window=10,
        n_substeps=10, ramp_chunks=2, max_steps=2,
        randomize_phase=False, max_phase_steps=0,
    )
    env_off = VectorizedCylinderAFCEnv(backend="cpu", return_privileged_state=False, **cyl_kw)
    assert env_off.privileged_obs_dim == 0 and env_off.aux_physics_dim == 0
    _, info_off = env_off.reset_gpu(seed=0)
    assert "privileged_obs_gpu" not in info_off and "aux_physics_gpu" not in info_off

    env_cpu = VectorizedCylinderAFCEnv(backend="cpu", return_privileged_state=True, **cyl_kw)
    assert env_cpu.privileged_obs_dim > env_cpu.single_observation_space.shape[0]
    assert env_cpu.aux_physics_dim >= 5
    _, info0_c = env_cpu.reset_gpu(seed=0)
    assert info0_c["privileged_obs_gpu"].shape == (2, env_cpu.privileged_obs_dim)
    assert info0_c["aux_physics_gpu"].shape == (2, env_cpu.aux_physics_dim)
    _, _, _, trunc1, info1_c = env_cpu.step_gpu(torch.tensor([[0.4], [-0.4]]))
    assert not bool(trunc1.any()) and "final_privileged_obs_gpu" not in info1_c
    _, _, _, trunc2, info2_c = env_cpu.step_gpu(torch.tensor([[0.4], [-0.4]]))
    assert bool(trunc2.all())
    assert "final_privileged_obs_gpu" in info2_c
    # Pre-reset final_privileged_obs_gpu must differ from post-reset privileged_obs_gpu!
    diff_reset = float(
        torch.max(
            torch.abs(info2_c["final_privileged_obs_gpu"] - info2_c["privileged_obs_gpu"])
        ).item()
    )
    assert diff_reset > 1e-4

    # 2. Airfoil privileged state check.
    air_kw = dict(
        num_envs=2, nx=120, ny=64, chord=28.0,
        airfoil_params=AirfoilParams(m=0.0, p=0.4, t=0.15, alpha_deg=20.0),
        reynolds=400.0, smagorinsky_cs=0.15, sponge_width=10, sponge_strength=0.4,
        use_curved_boundary=True, probe_layout="surface", history_len=1,
        warmup_steps=16, baseline_window=10, n_substeps=10, ramp_chunks=2,
        max_steps=2, randomize_phase=False, max_phase_steps=0,
    )
    air_cpu = VectorizedAirfoilStallAFCEnv(backend="cpu", return_privileged_state=True, **air_kw)
    _, a_info0 = air_cpu.reset_gpu(seed=0)
    assert a_info0["privileged_obs_gpu"].shape == (2, air_cpu.privileged_obs_dim)
    assert a_info0["aux_physics_gpu"].shape == (2, air_cpu.aux_physics_dim)
    air_cpu.step_gpu(torch.tensor([[0.3], [-0.3]]))
    _, _, _, a_trunc2, a_info2 = air_cpu.step_gpu(torch.tensor([[0.3], [-0.3]]))
    assert bool(a_trunc2.all()) and "final_privileged_obs_gpu" in a_info2

    # 3. CPU vs CUDA parity for both environments when CUDA is compiled.
    if "cuda" in available_backends() and torch.cuda.is_available():
        env_gpu = VectorizedCylinderAFCEnv(backend="cuda", return_privileged_state=True, **cyl_kw)
        _, info0_g = env_gpu.reset_gpu(seed=0)
        assert info0_g["privileged_obs_gpu"].is_cuda
        assert torch.allclose(
            info0_c["privileged_obs_gpu"], info0_g["privileged_obs_gpu"].cpu(), atol=5e-4
        )
        assert torch.allclose(
            info0_c["aux_physics_gpu"], info0_g["aux_physics_gpu"].cpu(), atol=5e-4
        )
        env_gpu.step_gpu(torch.tensor([[0.4], [-0.4]], device="cuda"))
        _, _, _, _, info2_g = env_gpu.step_gpu(torch.tensor([[0.4], [-0.4]], device="cuda"))
        assert torch.allclose(
            info2_c["final_privileged_obs_gpu"],
            info2_g["final_privileged_obs_gpu"].cpu(),
            atol=5e-4,
        )

        air_gpu = VectorizedAirfoilStallAFCEnv(
            backend="cuda", return_privileged_state=True, **air_kw
        )
        _, ag_info0 = air_gpu.reset_gpu(seed=0)
        assert ag_info0["privileged_obs_gpu"].is_cuda
        assert torch.allclose(
            a_info0["privileged_obs_gpu"], ag_info0["privileged_obs_gpu"].cpu(), atol=1e-3
        )
        assert torch.allclose(
            a_info0["aux_physics_gpu"], ag_info0["aux_physics_gpu"].cpu(), atol=1e-3
        )


# ---------------------------------------------------------------------------
# 7. Multi-dimensional act_dim (2D / 4D), Value Clipping & 3D Sphere ReflectionOp (v0.9.1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("act_dim", [2, 4])
def test_multidim_distributions_and_equivariant_models(act_dim: int) -> None:
    torch = pytest.importorskip("torch")
    _ensure_examples_on_path()
    from _rl_core.distributions import ReflectionOp, ScaledBeta, TanhNormal
    from _rl_core.models import AsymmetricActorCriticGRU, AsymmetricActorCriticMLP
    from _rl_core.sac_batched import SquashedGaussianActor

    torch.manual_seed(7 + act_dim)
    obs_dim = 8
    perm = np.array([1, 0, 3, 2, 5, 4, 6, 7], dtype=np.int64)
    sign = np.array([1, 1, 1, 1, -1, -1, 1, -1], dtype=np.float32)
    if act_dim == 2:
        act_perm = np.array([0, 1], dtype=np.int64)
        act_sign = np.array([-1.0, 1.0], dtype=np.float32)
    else:
        act_perm = np.array([1, 0, 3, 2], dtype=np.int64)
        act_sign = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float32)
    op = ReflectionOp(perm, sign, action_perm=act_perm, action_sign=act_sign)
    assert op.action_dim == act_dim

    # TanhNormal & ScaledBeta multi-dim shapes and finite outputs.
    loc = torch.randn((5, act_dim))
    scale = torch.full((5, act_dim), 0.7)
    tn = TanhNormal(loc, scale)
    a_t, u_t = tn.rsample_with_pre_tanh()
    assert a_t.shape == (5, act_dim) and u_t.shape == (5, act_dim)
    assert tn.log_prob_from_pre_tanh(u_t).shape == (5,)
    assert tn.entropy_estimate().shape == (5,)
    assert tn.mode().shape == (5, act_dim)

    sb = ScaledBeta(torch.randn((5, act_dim)), torch.randn((5, act_dim)))
    a_b, z_b = sb.sample_with_pre_tanh()
    assert a_b.shape == (5, act_dim) and z_b.shape == (5, act_dim)
    assert sb.log_prob_from_pre_tanh(z_b).shape == (5,)
    assert sb.entropy_estimate().shape == (5,)

    # Exact multi-dim equivariance: mode(P s) == T_a mode(s), log pi(T_a a | P s) == log pi(a | s).
    s = torch.randn((6, obs_dim))
    ps = op.apply(s)
    u = torch.randn((6, act_dim))
    tu = op.apply_action(u)
    assert torch.allclose(op.apply_action(tu), u, atol=1e-6)

    for dist_type in ("tanh_normal", "beta"):
        mlp = AsymmetricActorCriticMLP(
            obs_dim, act_dim=act_dim, hidden_size=24, dist_type=dist_type, reflection_op=op
        )
        d_s, d_ps = mlp._actor_dist(s), mlp._actor_dist(ps)
        assert d_s.mode().shape == (6, act_dim)
        assert float(torch.max(torch.abs(d_ps.mode() - op.apply_action(d_s.mode()))).item()) < 1e-5
        if dist_type == "tanh_normal":
            lp_diff = torch.abs(d_s.log_prob_from_pre_tanh(u) - d_ps.log_prob_from_pre_tanh(tu))
            assert float(torch.max(lp_diff).item()) < 1e-5
        else:
            z = torch.rand((6, act_dim)).clamp(0.05, 0.95)
            z_perm = op.apply_action_perm(z)
            flip = torch.as_tensor(act_sign < 0.0)
            z_ref = torch.where(flip, 1.0 - z_perm, z_perm)
            lp_diff = torch.abs(d_s.log_prob_from_pre_tanh(z) - d_ps.log_prob_from_pre_tanh(z_ref))
            assert float(torch.max(lp_diff).item()) < 1e-5
        det = mlp.act_deterministic(s[0].numpy(), torch.device("cpu"))
        assert isinstance(det, np.ndarray) and det.shape == (act_dim,)

    gru = AsymmetricActorCriticGRU(
        obs_dim, act_dim=act_dim, hidden_size=20, aux_dim=3, reflection_op=op
    )
    seq = torch.randn((5, 3, obs_dim))
    pseq = op.apply(seq)
    u_seq = torch.randn((5, 3, act_dim))
    tu_seq = op.apply_action(u_seq)
    ep = torch.zeros((5, 3))
    ep[0] = 1.0
    h0 = gru.initial_hidden(3, seq.device)
    lp1, _, _, _, _ = gru.evaluate_sequence(seq, seq, u_seq, ep, h0)
    lp2, _, _, _, _ = gru.evaluate_sequence(pseq, pseq, tu_seq, ep, h0)
    assert float(torch.max(torch.abs(lp1 - lp2)).item()) < 1e-5
    act_det, _ = gru.act_deterministic_step(
        s[0].numpy(), gru.initial_hidden(1, seq.device), seq.device
    )
    assert isinstance(act_det, np.ndarray) and act_det.shape == (act_dim,)

    sac_actor = SquashedGaussianActor(obs_dim, act_dim=act_dim, hidden_size=24, reflection_op=op)
    ds1, ds2 = sac_actor.dist(s), sac_actor.dist(ps)
    assert float(torch.max(torch.abs(ds2.mode() - op.apply_action(ds1.mode()))).item()) < 1e-5
    lp_diff = torch.abs(ds1.log_prob_from_pre_tanh(u) - ds2.log_prob_from_pre_tanh(tu))
    assert float(torch.max(lp_diff).item()) < 1e-5
    sac_det = sac_actor.act_deterministic(s[0].numpy(), torch.device("cpu"))
    assert isinstance(sac_det, np.ndarray) and sac_det.shape == (act_dim,)

    # Invalid non-involution action_perm raises ValueError.
    with pytest.raises(ValueError, match="involution"):
        ReflectionOp(perm, sign, action_perm=[1, 2, 0], action_sign=[-1.0, -1.0, -1.0])


def test_sphere3d_y_reflection_op_exact_involution() -> None:
    torch = pytest.importorskip("torch")
    _ensure_examples_on_path()
    from _rl_core.distributions import build_sphere3d_y_reflection_op

    from aero_rl import Sphere3DAFCEnv

    env = Sphere3DAFCEnv(
        nx=48, ny=24, nz=24, diameter=6.0, reynolds=40.0, smagorinsky_cs=0.14,
        sponge_width=6, history_len=2, include_prev_action=True,
        warmup_steps=10, baseline_window=5, n_substeps=5, ramp_chunks=1, max_steps=2,
    )
    op = build_sphere3d_y_reflection_op(env.probes, ny=24, history_len=2, include_prev_action=True)
    assert op.dim == env.observation_space.shape[0]
    assert op.action_dim == 2
    assert np.allclose(op.action_sign_np, np.array([-1.0, 1.0], dtype=np.float32))
    s = torch.randn((4, op.dim))
    assert torch.allclose(op.apply(op.apply(s)), s, atol=1e-6)


def test_ppo_value_clipping_and_multidim_ppo_sac_end_to_end() -> None:
    torch = pytest.importorskip("torch")
    import gymnasium as gym

    _ensure_examples_on_path()
    from _rl_core.distributions import ReflectionOp
    from _rl_core.models import AsymmetricActorCriticMLP
    from _rl_core.ppo_v2 import PPOv2Config, _ppo_minibatch_step, train_ppo_v2
    from _rl_core.sac_batched import BatchedSACAgent, SACConfig, train_sac_batched

    # 1. Verify clip_vloss=True alters critic update when |new_val - old_val| > clip_coef.
    def _run_one_v_step(clip_vloss: bool) -> float:
        torch.manual_seed(0)
        m = AsymmetricActorCriticMLP(4, act_dim=2, hidden_size=16)
        with torch.no_grad():
            m.critic[-1].bias.fill_(2.0)  # new_val ~ 2.0 vs old_val = 0.0 -> |dv| = 2.0 > 0.2
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        obs = torch.randn((8, 4))
        raw = torch.zeros((8, 2))
        _, _, new_lp, ent, new_v = m.get_action_and_value(obs, obs, raw)
        cfg = PPOv2Config(
            clip_vloss=clip_vloss, clip_coef=0.2, ent_coef=0.0, vf_coef=1.0, max_grad_norm=100.0
        )
        _ppo_minibatch_step(
            m, opt, new_lp, new_lp.detach(), ent, new_v,
            torch.zeros(8), torch.full((8,), 5.0), cfg, old_val=torch.zeros(8),
        )
        return float(m.critic[-1].bias.item())

    b_clipped = _run_one_v_step(clip_vloss=True)
    b_unclipped = _run_one_v_step(clip_vloss=False)
    # Clipped max((v-5)^2, (0.2-5)^2) = 4.8^2 has zero grad w.r.t. v (bias stays 2.0),
    # whereas unclipped (v-5)^2 pulls bias strongly upward toward 5.0.
    assert abs(b_clipped - 2.0) < 1e-6
    assert b_unclipped > 2.05

    # 2. SACConfig.target_entropy auto-resolves to -float(act_dim).
    for d in (1, 2, 4):
        ag = BatchedSACAgent(4, 4, SACConfig(hidden_size=16), act_dim=d)
        assert ag.target_entropy == pytest.approx(-float(d))
    ag_custom = BatchedSACAgent(4, 4, SACConfig(hidden_size=16, target_entropy=-0.75), act_dim=2)
    assert ag_custom.target_entropy == pytest.approx(-0.75)

    # 3. End-to-end act_dim=2 training for MLP-PPO, GRU-PPO, and Batched SAC.
    class _MockVec2DEnv:
        num_envs = 2
        single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        def __init__(self) -> None:
            self._t = 0

        def reset_gpu(self, seed: int | None = None):
            self._t = 0
            return torch.zeros((2, 4)), {}

        def step_gpu(self, action: torch.Tensor):
            assert action.shape == (2, 2)
            self._t += 1
            rew = -torch.sum((action - 0.3) ** 2, dim=-1)
            obs = torch.cat((action, torch.zeros((2, 2))), dim=-1)
            term = torch.zeros(2, dtype=torch.bool)
            trunc = torch.full((2,), self._t % 4 == 0, dtype=torch.bool)
            info = {"final_obs_gpu": obs.clone()} if bool(trunc.any()) else {}
            return obs, rew, term, trunc, info

    refl_2d = ReflectionOp(
        np.array([0, 1, 2, 3], dtype=np.int64),
        np.array([-1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        action_perm=[0, 1],
        action_sign=[-1.0, 1.0],
    )
    for pol in ("mlp", "gru"):
        res = train_ppo_v2(
            _MockVec2DEnv(),
            PPOv2Config(
                policy=pol,  # type: ignore[arg-type]
                hidden_size=16, rollout_steps=4, total_timesteps=16,
                update_epochs=2, num_minibatches=2, clip_vloss=True, equivariant=True,
            ),
            reflection_op=refl_2d,
        )
        assert res["agent"].act_dim == 2
        assert np.isfinite(res["last_stats"]["approx_kl"])

    with pytest.raises(ValueError, match="rollout_steps"):
        train_ppo_v2(_MockVec2DEnv(), PPOv2Config(rollout_steps=0))

    sac_res = train_sac_batched(
        _MockVec2DEnv(),
        SACConfig(
            total_timesteps=20, buffer_size=64, batch_size=8, learning_starts=8,
            utd_ratio=1.0, hidden_size=16, equivariant=True,
        ),
        reflection_op=refl_2d,
    )
    assert sac_res["agent"].act_dim == 2
    assert sac_res["agent"].target_entropy == pytest.approx(-2.0)
    assert all(np.isfinite(v) for v in sac_res["last_stats"].values())
