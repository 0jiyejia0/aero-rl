"""Held-out evaluation, 13D CEM baseline, and GRU physics-reconstruction trace helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from _rl_core.era_lqg import ERALQGController
from _rl_core.models import AsymmetricActorCriticGRU, AsymmetricActorCriticMLP
from _rl_core.sac_batched import BatchedSACAgent
from demo_cylinder_afc import AntisymmetricProbePolicy
from numpy.typing import NDArray
from train_afc_recurrent import ActorCriticGRU as LegacyActorCriticGRU

from aero_rl import CylinderAFCEnv, VectorizedAirfoilStallAFCEnv, VectorizedCylinderAFCEnv


def _policy_step_batched(
    policy: Any,
    obs: torch.Tensor,
    state: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    """Compute deterministic batched actions ``(B, 1)`` using ONLY actor ``obs``."""
    n_envs = int(obs.shape[0])
    if policy is None:
        return torch.zeros((n_envs, 1), dtype=torch.float32, device=obs.device)
    if isinstance(policy, AsymmetricActorCriticGRU):
        h = state["h"]
        a_slots = policy.n_hidden_slots - 1
        o_pos, o_neg, ha_next = policy._run_actor_chunk(obs.unsqueeze(0), h[:a_slots])
        raw_pos = policy.actor_head(o_pos.squeeze(0))
        raw_neg = None if o_neg is None else policy.actor_head(o_neg.squeeze(0))
        from _rl_core.models import _make_distribution

        acts = _make_distribution(
            raw_pos, raw_neg, policy.dist_type, reflection_op=policy.reflection_op
        ).mode()
        state["h"] = torch.cat((ha_next, h[a_slots:]), dim=0)
        return acts
    if isinstance(policy, LegacyActorCriticGRU):
        h = state["h"]
        a_out, ha_next = policy.actor_gru(policy.actor_enc(obs).unsqueeze(0), h[0:1])
        acts = torch.clamp(policy.actor_head(a_out.squeeze(0)), -1.0, 1.0)
        state["h"] = torch.cat((ha_next, h[1:2]), dim=0)
        return acts
    if isinstance(policy, AsymmetricActorCriticMLP):
        return policy._actor_dist(obs).mode()
    if isinstance(policy, BatchedSACAgent):
        return policy.actor.dist(obs).mode()
    if isinstance(policy, list) and policy and isinstance(policy[0], ERALQGController):
        obs_np = obs.detach().cpu().numpy()
        acts_np = np.array(
            [[ctrl.act(obs_np[i])] for i, ctrl in enumerate(policy)], dtype=np.float32
        )
        return torch.as_tensor(acts_np, dtype=torch.float32, device=obs.device)
    if callable(policy):
        obs_np = obs.detach().cpu().numpy()
        t_idx = int(state.get("t", 0))
        acts_np = np.array(
            [[float(np.clip(policy(obs_np[i], t_idx), -1.0, 1.0))] for i in range(n_envs)],
            dtype=np.float32,
        )
        return torch.as_tensor(acts_np, dtype=torch.float32, device=obs.device)
    raise TypeError(f"Unsupported policy type for batched evaluation: {type(policy).__name__}")


def _init_policy_state(
    policy: Any, n_envs: int, device: torch.device
) -> tuple[Any, dict[str, Any]]:
    state: dict[str, Any] = {"t": 0}
    if isinstance(policy, (AsymmetricActorCriticGRU, LegacyActorCriticGRU)):
        state["h"] = policy.initial_hidden(n_envs, device)
        return policy, state
    if isinstance(policy, ERALQGController):
        # Clone independent Kalman filter states across the B parallel phase slots.
        clones = [
            ERALQGController(
                policy.model,
                policy.K,
                policy.L,
                y_mean=policy.y_mean,
                pod_basis=policy.pod_basis,
                n_frame_features=policy.n_frame_features,
                strip_prev_action=policy.strip_prev_action,
                action_limit=policy.action_limit,
            )
            for _ in range(n_envs)
        ]
        return clones, state
    return policy, state


@torch.no_grad()
def evaluate_cylinder_phases(
    eval_vec: VectorizedCylinderAFCEnv,
    policy: Any,
    device: torch.device,
    *,
    phases: tuple[int, ...],
    n_steps: int,
    unc_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically evaluate any controller across cylinder phases in parallel."""
    n_ph = len(phases)
    assert eval_vec.num_envs == n_ph
    obs, _ = eval_vec.reset_gpu(seed=0, options={"phase_steps": np.asarray(phases, dtype=np.int64)})
    pol_obj, state = _init_policy_state(policy, n_ph, device)

    cd_hist = np.zeros((n_steps, n_ph), dtype=np.float64)
    cl_hist = np.zeros((n_steps, n_ph), dtype=np.float64)
    act_hist = np.zeros((n_steps, n_ph), dtype=np.float64)
    tot_rew = np.zeros(n_ph, dtype=np.float64)
    div_any = np.zeros(n_ph, dtype=np.bool_)

    for t in range(n_steps):
        state["t"] = t
        acts = _policy_step_batched(pol_obj, obs, state, device)
        obs, rew, term, _, info = eval_vec.step_gpu(acts)
        tot_rew += rew.cpu().numpy()
        div_any |= term.cpu().numpy()
        cd_hist[t] = info["cd_mean"]
        cl_hist[t] = info["cl_mean"]
        act_hist[t] = acts[:, 0].cpu().numpy()

    half = max(1, n_steps // 2)
    per_phase: list[dict[str, float | int | bool]] = []
    for i, ph in enumerate(phases):
        cd_c = float(np.mean(cd_hist[half:, i]))
        cl_c = float(np.std(cl_hist[half:, i]))
        act_rms = float(np.sqrt(np.mean(act_hist[half:, i] ** 2)))
        if unc_ref is not None:
            u = unc_ref["per_phase"][i]
            cd_u, cl_u = float(u["cd_controlled"]), float(u["cl_rms_controlled"])
        else:
            cd_u, cl_u = cd_c, cl_c
        per_phase.append(
            {
                "phase_steps": int(ph),
                "episode_return": float(tot_rew[i]),
                "cd_uncontrolled": cd_u,
                "cd_controlled": cd_c,
                "drag_reduction_pct": float(100.0 * (cd_u - cd_c) / max(cd_u, 1e-12)),
                "cl_rms_uncontrolled": cl_u,
                "cl_rms_controlled": cl_c,
                "cl_rms_reduction_pct": float(100.0 * (cl_u - cl_c) / max(cl_u, 1e-12)),
                "act_rms": act_rms,
                "diverged": bool(div_any[i]),
            }
        )
    return {
        "mean_return": float(np.mean([p["episode_return"] for p in per_phase])),
        "mean_drag_reduction_pct": float(np.mean([p["drag_reduction_pct"] for p in per_phase])),
        "mean_cl_rms_reduction_pct": float(np.mean([p["cl_rms_reduction_pct"] for p in per_phase])),
        "mean_cd_controlled": float(np.mean([p["cd_controlled"] for p in per_phase])),
        "mean_cl_rms_controlled": float(np.mean([p["cl_rms_controlled"] for p in per_phase])),
        "mean_act_rms": float(np.mean([p["act_rms"] for p in per_phase])),
        "any_diverged": any(bool(p["diverged"]) for p in per_phase),
        "per_phase": per_phase,
    }


@torch.no_grad()
def evaluate_airfoil_phases(
    eval_vec: VectorizedAirfoilStallAFCEnv,
    policy: Any,
    device: torch.device,
    *,
    phases: tuple[int, ...],
    n_steps: int,
    unc_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically evaluate any controller across stalled airfoil phases in parallel."""
    n_ph = len(phases)
    assert eval_vec.num_envs == n_ph
    obs, _ = eval_vec.reset_gpu(seed=0, options={"phase_steps": np.asarray(phases, dtype=np.int64)})
    pol_obj, state = _init_policy_state(policy, n_ph, device)

    cl_hist = np.zeros((n_steps, n_ph), dtype=np.float64)
    cd_hist = np.zeros((n_steps, n_ph), dtype=np.float64)
    act_hist = np.zeros((n_steps, n_ph), dtype=np.float64)
    tot_rew = np.zeros(n_ph, dtype=np.float64)
    div_any = np.zeros(n_ph, dtype=np.bool_)

    for t in range(n_steps):
        state["t"] = t
        acts = _policy_step_batched(pol_obj, obs, state, device)
        obs, rew, term, _, info = eval_vec.step_gpu(acts)
        tot_rew += rew.cpu().numpy()
        div_any |= term.cpu().numpy()
        cl_hist[t] = info["cl_mean"]
        cd_hist[t] = info["cd_mean"]
        act_hist[t] = acts[:, 0].cpu().numpy()

    half = max(1, n_steps // 2)
    per_phase: list[dict[str, float | int | bool]] = []
    for i, ph in enumerate(phases):
        cl_c = float(np.mean(cl_hist[half:, i]))
        cd_c = float(np.mean(cd_hist[half:, i]))
        ld_c = 0.0 if div_any[i] else cl_c / max(cd_c, 1e-6)
        act_rms = float(np.sqrt(np.mean(act_hist[half:, i] ** 2)))
        if unc_ref is not None:
            u = unc_ref["per_phase"][i]
            cl_u, cd_u, ld_u = float(u["cl"]), float(u["cd"]), float(u["ld"])
        else:
            cl_u, cd_u, ld_u = cl_c, cd_c, ld_c
        per_phase.append(
            {
                "phase_steps": int(ph),
                "episode_return": float(tot_rew[i]),
                "cl": cl_c,
                "cd": cd_c,
                "ld": ld_c,
                "cl_rms": float(np.std(cl_hist[half:, i])),
                "cl_gain_pct": float(100.0 * (cl_c - cl_u) / max(abs(cl_u), 1e-6)),
                "drag_reduction_pct": float(100.0 * (cd_u - cd_c) / max(abs(cd_u), 1e-6)),
                "ld_gain_pct": float(100.0 * (ld_c - ld_u) / max(abs(ld_u), 1e-6)),
                "act_rms": act_rms,
                "diverged": bool(div_any[i]),
            }
        )
    return {
        "mean_return": float(np.mean([p["episode_return"] for p in per_phase])),
        "mean_cl": float(np.mean([p["cl"] for p in per_phase])),
        "mean_cd": float(np.mean([p["cd"] for p in per_phase])),
        "mean_ld": float(np.mean([p["ld"] for p in per_phase])),
        "mean_cl_gain_pct": float(np.mean([p["cl_gain_pct"] for p in per_phase])),
        "mean_drag_reduction_pct": float(np.mean([p["drag_reduction_pct"] for p in per_phase])),
        "mean_ld_gain_pct": float(np.mean([p["ld_gain_pct"] for p in per_phase])),
        "mean_act_rms": float(np.mean([p["act_rms"] for p in per_phase])),
        "any_diverged": any(bool(p["diverged"]) for p in per_phase),
        "per_phase": per_phase,
    }


def make_open_loop_sin_policy(f_plus: float, env: VectorizedAirfoilStallAFCEnv) -> Callable:
    """Create sinusoidal DSJA policy matching train_airfoil_stall_afc open-loop F+ convention."""
    conv_ratio = (env._n_substeps * env._u_inlet) / env._chord

    def _pol(_obs: NDArray[np.float32], step_idx: int) -> float:
        return float(np.sin(2.0 * np.pi * float(f_plus) * (step_idx + 0.5) * conv_ratio))

    return _pol


def fit_cem_13d_on_val(
    single_env: CylinderAFCEnv,
    val_vec: VectorizedCylinderAFCEnv,
    device: torch.device,
    *,
    val_phases: tuple[int, ...],
    n_steps: int,
    n_iters: int = 12,
    pop_size: int = 18,
    elite_k: int = 5,
    seed: int = 0,
) -> tuple[AntisymmetricProbePolicy, NDArray[np.float64]]:
    """Optimize 13D hand-crafted antisymmetric CEM ONLY on val_phases (zero test leakage)."""
    policy = AntisymmetricProbePolicy(single_env)
    rng = np.random.default_rng(int(seed))
    mean = np.zeros(policy.dim, dtype=np.float64)
    std = np.full(policy.dim, 1.2, dtype=np.float64)
    best_w = mean.copy()
    best_ret = -float("inf")

    for _ in range(int(n_iters)):
        cands = rng.normal(mean, std, size=(int(pop_size), policy.dim))
        cands[0] = best_w
        scores = np.empty(int(pop_size), dtype=np.float64)
        for i in range(int(pop_size)):
            w_i = cands[i]
            ev = evaluate_cylinder_phases(
                val_vec,
                lambda o, _t, _w=w_i: policy.act(_w, o),
                device,
                phases=val_phases,
                n_steps=n_steps,
            )
            scores[i] = float(ev["mean_return"]) if not ev["any_diverged"] else -1e6
            if scores[i] > best_ret:
                best_ret = scores[i]
                best_w = w_i.copy()
        elites = cands[np.argsort(scores)[-int(elite_k) :]]
        mean = np.mean(elites, axis=0)
        std = np.maximum(0.10, np.std(elites, axis=0))
    return policy, best_w


@torch.no_grad()
def trace_gru_physics_reconstruction(
    single_env: CylinderAFCEnv,
    agent: AsymmetricActorCriticGRU,
    device: torch.device,
    *,
    phase_steps: int,
    n_steps: int,
) -> dict[str, Any]:
    """Run pure surface-Cp single-env deployment and measure GRU hidden-state Cd/Cl R^2."""
    obs, _ = single_env.reset(seed=0, options={"phase_steps": int(phase_steps)})
    cd_base = float(single_env.cd_baseline)
    agent.actor_gru.flatten_parameters()
    h = agent.initial_hidden(1, device)

    cd_true: list[float] = []
    cl_true: list[float] = []
    cd_pred: list[float] = []
    cl_pred: list[float] = []

    for _ in range(int(n_steps)):
        act, h, _ = agent.act_deterministic_step(obs, h, device, return_aux=True)
        obs, _, term, trunc, info = single_env.step(np.array([act], dtype=np.float32))
        if term:
            break
        # Evaluate aux head on post-step surface obs (aligned with post-step forces info).
        _, _, aux_post = agent.act_deterministic_step(obs, h, device, return_aux=True)
        assert aux_post is not None
        cd_true.append(float(info["cd_mean"]))
        cl_true.append(float(info["cl_mean"]))
        cd_pred.append(float(aux_post[0]) + cd_base)
        cl_pred.append(float(aux_post[1]))
        if trunc:
            break

    def _r2(y_t: NDArray[np.float64], y_p: NDArray[np.float64]) -> float:
        ss_res = float(np.sum((y_t - y_p) ** 2))
        ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    def _corr(y_t: NDArray[np.float64], y_p: NDArray[np.float64]) -> float:
        if np.std(y_t) < 1e-12 or np.std(y_p) < 1e-12:
            return 0.0
        return float(np.corrcoef(y_t, y_p)[0, 1])

    cd_t = np.asarray(cd_true, dtype=np.float64)
    cl_t = np.asarray(cl_true, dtype=np.float64)
    cd_p = np.asarray(cd_pred, dtype=np.float64)
    cl_p = np.asarray(cl_pred, dtype=np.float64)
    return {
        "phase_steps": int(phase_steps),
        "cd_true": cd_t.tolist(),
        "cd_pred": cd_p.tolist(),
        "cl_true": cl_t.tolist(),
        "cl_pred": cl_p.tolist(),
        "r2_cd": _r2(cd_t, cd_p),
        "r2_cl": _r2(cl_t, cl_p),
        "corr_cd": _corr(cd_t, cd_p),
        "corr_cl": _corr(cl_t, cl_p),
    }


def aggregate_seed_evals(evals: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, Any]:
    """Compute cross-seed mean, std, and best-seed index over held-out evaluation dicts."""
    out: dict[str, Any] = {"n_seeds": len(evals)}
    for k in keys:
        vals = [float(e[k]) for e in evals if k in e]
        if vals:
            out[f"{k}_mean"] = float(np.mean(vals))
            out[f"{k}_std"] = float(np.std(vals))
    rets = [float(e["mean_return"]) for e in evals]
    best_i = int(np.argmax(rets)) if rets else 0
    out["best_seed_idx"] = best_i
    out["best_return"] = float(rets[best_i]) if rets else 0.0
    out["per_seed"] = evals
    return out
