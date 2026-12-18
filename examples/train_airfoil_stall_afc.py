"""GPU-Native Batched MLP-PPO & Wall-Surface Cp GRU-PPO for Stalled Airfoil DSJA AFC.

Pure PyTorch (zero SB3). Reuses the VRAM rollout, sequence-preserving BPTT, and PPO update
primitives from ``examples/train_afc_recurrent.py`` on top of ``VectorizedAirfoilStallAFCEnv``
with 2nd-order Bouzidi curved boundaries and exact discrete-ZNMF dual synthetic jets.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from aero_rl import (
    AirfoilParams,
    AirfoilStallAFCEnv,
    VectorizedAirfoilStallAFCEnv,
)
from aero_rl._airfoil_afc_utils import (
    DEFAULT_MAX_JET_SPEED_RATIO,
    DEFAULT_SLOT1_X_RANGE,
    DEFAULT_SLOT2_X_RANGE,
    DEFAULT_STALL_BASELINE_WINDOW,
    DEFAULT_STALL_CHORD,
    DEFAULT_STALL_MAX_PHASE,
    DEFAULT_STALL_MAX_STEPS,
    DEFAULT_STALL_NX,
    DEFAULT_STALL_NY,
    DEFAULT_STALL_PARAMS,
    DEFAULT_STALL_RAMP_CHUNKS,
    DEFAULT_STALL_REYNOLDS,
    DEFAULT_STALL_SMAGORINSKY_CS,
    DEFAULT_STALL_SPONGE_STRENGTH,
    DEFAULT_STALL_SPONGE_WIDTH,
    DEFAULT_STALL_SUBSTEPS,
    DEFAULT_STALL_U_INLET,
    DEFAULT_STALL_WARMUP,
)

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

try:
    import torch
except ImportError as exc:
    raise ImportError(
        "examples/train_airfoil_stall_afc.py requires PyTorch. "
        'Install with: pip install -e ".[rl]" (or install torch directly).'
    ) from exc

from _stall_viz import (  # noqa: E402
    export_stall_comparison_gif,
    export_stall_summary_figure,
)
from train_afc_recurrent import (  # noqa: E402
    ActorCriticGRU,
    ActorCriticMLP,
    PolicyType,
    _collect_rollout,
    _ppo_update_gru,
    _ppo_update_mlp,
    resolve_backend,
)

ProbeLayout = Literal["wake", "surface"]
DEFAULT_EVAL_PHASES: tuple[int, ...] = (0, 250, 500, 750)
DEFAULT_F_PLUS_GRID: tuple[float, ...] = (
    0.40, 0.50, 0.65, 0.80, 0.95, 1.10, 1.25, 1.50, 1.80, 2.00
)


def _resolve_backend_and_device(backend: str) -> tuple[str, torch.device]:
    resolved = resolve_backend(backend)
    device = torch.device("cuda" if resolved == "cuda" and torch.cuda.is_available() else "cpu")
    return resolved, device


def _rollout_stall_single(
    env: AirfoilStallAFCEnv,
    policy_fn: Callable[[NDArray[np.float32], int], float] | None,
    *,
    n_steps: int,
    phase_steps: int,
    capture_every: int = 0,
    record_mean_fields: bool = False,
) -> dict[str, Any]:
    """Run one deterministic episode on AirfoilStallAFCEnv for GIF/figure field capture."""
    obs, _ = env.reset(seed=0, options={"phase_steps": int(phase_steps)})
    cl_hist: list[float] = []
    cd_hist: list[float] = []
    act_hist: list[float] = []
    frames: list[tuple[NDArray[np.float32], NDArray[np.float32]]] = []
    frame_indices: list[int] = []

    burn = max(1, n_steps // 2)
    ux_sum = np.zeros_like(env.mask, dtype=np.float64) if record_mean_fields else None
    uy_sum = np.zeros_like(env.mask, dtype=np.float64) if record_mean_fields else None
    rho_sum = np.zeros_like(env.mask, dtype=np.float64) if record_mean_fields else None
    n_field = 0

    total_rew = 0.0
    diverged = False
    for step_idx in range(n_steps):
        act = 0.0 if policy_fn is None else float(np.clip(policy_fn(obs, step_idx), -1.0, 1.0))
        obs, rew, term, trunc, info = env.step(np.array([act], dtype=np.float32))
        total_rew += float(rew)
        cl_hist.append(float(info["cl_mean"]))
        cd_hist.append(float(info["cd_mean"]))
        act_hist.append(act)
        if capture_every > 0 and (step_idx % capture_every == 0 or step_idx == n_steps - 1):
            frames.append((env._solver.velocity_x().copy(), env._solver.velocity_y().copy()))
            frame_indices.append(step_idx)
        if record_mean_fields and step_idx >= burn and (step_idx % 2 == 0):
            assert ux_sum is not None and uy_sum is not None and rho_sum is not None
            ux_sum += env._solver.velocity_x()
            uy_sum += env._solver.velocity_y()
            rho_sum += env._solver.density()
            n_field += 1
        if term or trunc:
            diverged = bool(info["diverged"])
            break

    cl_arr = np.asarray(cl_hist, dtype=np.float64)
    cd_arr = np.asarray(cd_hist, dtype=np.float64)
    act_arr = np.asarray(act_hist, dtype=np.float64)
    late_sl = slice(min(burn, max(0, cl_arr.size - 1)), None)
    cl_late = float(np.mean(cl_arr[late_sl])) if cl_arr.size else 0.0
    cd_late = float(np.mean(cd_arr[late_sl])) if cd_arr.size else 0.0
    ld_late = 0.0 if diverged else cl_late / max(cd_late, 1e-6)

    out: dict[str, Any] = {
        "total_reward": float(total_rew),
        "cl_late": cl_late,
        "cd_late": cd_late,
        "ld_late": ld_late,
        "cl_rms_late": float(np.std(cl_arr[late_sl])) if cl_arr.size else 0.0,
        "act_rms_late": float(np.sqrt(np.mean(act_arr[late_sl] ** 2))) if act_arr.size else 0.0,
        "diverged": diverged,
        "cl_series": cl_arr,
        "cd_series": cd_arr,
        "action_series": act_arr,
        "frames": frames,
        "frame_indices": frame_indices,
    }
    if record_mean_fields and ux_sum is not None and uy_sum is not None and rho_sum is not None:
        denom = max(n_field, 1)
        out["mean_fields"] = (ux_sum / denom, uy_sum / denom, rho_sum / denom)
    return out


def _aggregate_phase_records(
    per_phase: list[dict[str, float | int | bool]],
) -> dict[str, Any]:
    return {
        "mean_return": float(np.mean([p["episode_return"] for p in per_phase])),
        "mean_cl": float(np.mean([p["cl"] for p in per_phase])),
        "mean_cd": float(np.mean([p["cd"] for p in per_phase])),
        "mean_ld": float(np.mean([p["ld"] for p in per_phase])),
        "mean_cl_rms": float(np.mean([p["cl_rms"] for p in per_phase])),
        "mean_cl_gain_pct": float(np.mean([p["cl_gain_pct"] for p in per_phase])),
        "mean_drag_reduction_pct": float(np.mean([p["drag_reduction_pct"] for p in per_phase])),
        "mean_ld_gain_pct": float(np.mean([p["ld_gain_pct"] for p in per_phase])),
        "mean_act_rms": float(np.mean([p["act_rms"] for p in per_phase])),
        "mean_act_mean": float(np.mean([p.get("act_mean", 0.0) for p in per_phase])),
        "mean_act_std": float(np.mean([p.get("act_std", 0.0) for p in per_phase])),
        "any_diverged": any(bool(p["diverged"]) for p in per_phase),
        "per_phase": per_phase,
    }


@torch.no_grad()
def evaluate_stall_multiphase_batched(
    eval_vec: VectorizedAirfoilStallAFCEnv,
    agent: ActorCriticGRU | ActorCriticMLP | None,
    device: torch.device,
    *,
    eval_phases: tuple[int, ...] = DEFAULT_EVAL_PHASES,
    n_steps: int = DEFAULT_STALL_MAX_STEPS,
    unc_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all deterministic shedding phases in parallel on a batched env."""
    n_ph = len(eval_phases)
    assert eval_vec.num_envs == n_ph
    phase_arr = np.asarray(eval_phases, dtype=np.int64)
    obs, _ = eval_vec.reset_gpu(seed=0, options={"phase_steps": phase_arr})
    hidden = agent.initial_hidden(n_ph, device) if isinstance(agent, ActorCriticGRU) else None

    cl_hist = np.zeros((n_steps, n_ph), dtype=np.float64)
    cd_hist = np.zeros((n_steps, n_ph), dtype=np.float64)
    act_hist = np.zeros((n_steps, n_ph), dtype=np.float64)
    tot_rew = np.zeros(n_ph, dtype=np.float64)
    div_any = np.zeros(n_ph, dtype=np.bool_)

    for t in range(n_steps):
        if agent is None:
            acts_t = torch.zeros((n_ph, 1), dtype=torch.float32, device=obs.device)
        elif isinstance(agent, ActorCriticGRU):
            assert hidden is not None
            a_out, ha_next = agent.actor_gru(agent.actor_enc(obs).unsqueeze(0), hidden[0:1])
            acts_t = torch.clamp(agent.actor_head(a_out.squeeze(0)), -1.0, 1.0)
            hidden = torch.cat([ha_next, hidden[1:2]], dim=0)
        else:
            acts_t = torch.clamp(agent.actor_mean(obs), -1.0, 1.0)

        obs, rew, term, _, info = eval_vec.step_gpu(acts_t)
        tot_rew += rew.cpu().numpy()
        div_any |= term.cpu().numpy()
        cl_hist[t] = info["cl_mean"]
        cd_hist[t] = info["cd_mean"]
        act_hist[t] = acts_t[:, 0].cpu().numpy()

    burn = max(1, n_steps // 2)
    late_sl = slice(min(burn, max(0, n_steps - 1)), None)
    per_phase: list[dict[str, float | int | bool]] = []
    for idx, ph in enumerate(eval_phases):
        cl_c = float(np.mean(cl_hist[late_sl, idx]))
        cd_c = float(np.mean(cd_hist[late_sl, idx]))
        cl_rms = float(np.std(cl_hist[late_sl, idx]))
        ld_c = 0.0 if div_any[idx] else cl_c / max(cd_c, 1e-6)
        act_rms = float(np.sqrt(np.mean(act_hist[late_sl, idx] ** 2)))
        if unc_ref is not None:
            u = unc_ref["per_phase"][idx]
            cl_u, cd_u, ld_u = float(u["cl"]), float(u["cd"]), float(u["ld"])
        else:
            cl_u, cd_u, ld_u = cl_c, cd_c, ld_c
        per_phase.append(
            {
                "phase_steps": int(ph),
                "episode_return": float(tot_rew[idx]),
                "cl": cl_c,
                "cd": cd_c,
                "ld": ld_c,
                "cl_rms": cl_rms,
                "cl_gain_pct": float(100.0 * (cl_c - cl_u) / max(abs(cl_u), 1e-6)),
                "drag_reduction_pct": float(100.0 * (cd_u - cd_c) / max(abs(cd_u), 1e-6)),
                "ld_gain_pct": float(100.0 * (ld_c - ld_u) / max(abs(ld_u), 1e-6)),
                "act_rms": act_rms,
                "act_mean": float(np.mean(act_hist[late_sl, idx])),
                "act_std": float(np.std(act_hist[late_sl, idx])),
                "diverged": bool(div_any[idx]),
            }
        )
    return _aggregate_phase_records(per_phase)


def _agent_policy_factory(
    agent: ActorCriticGRU | ActorCriticMLP, device: torch.device
) -> Callable[[], Callable[[NDArray[np.float32], int], float]]:
    def _factory() -> Callable[[NDArray[np.float32], int], float]:
        if isinstance(agent, ActorCriticMLP):
            return lambda obs_np, _step: agent.act_deterministic(obs_np, device)
        state = {"h": agent.initial_hidden(1, device)}

        def _predict(obs_np: NDArray[np.float32], _step: int) -> float:
            act, state["h"] = agent.act_deterministic_step(obs_np, state["h"], device)
            return act

        return _predict

    return _factory


def run_open_loop_scan_batched(
    env_kw: dict[str, Any],
    *,
    f_plus_grid: tuple[float, ...] = DEFAULT_F_PLUS_GRID,
    eval_phases: tuple[int, ...] = DEFAULT_EVAL_PHASES,
    n_steps: int = DEFAULT_STALL_MAX_STEPS,
    verbose: int = 1,
) -> dict[str, Any]:
    """Evaluate Uncontrolled, Static +/-1 anti-cheat, and all F+ frequencies in one batched env."""
    n_ctrl = 3 + len(f_plus_grid)
    scan_env = VectorizedAirfoilStallAFCEnv(
        num_envs=n_ctrl, randomize_phase=False, reset_phase_steps=0, **env_kw
    )
    conv_ratio = (scan_env._n_substeps * scan_env._u_inlet) / scan_env._chord
    burn = max(1, n_steps // 2)
    late_sl = slice(min(burn, max(0, n_steps - 1)), None)

    per_ctrl_phases: list[list[dict[str, float | int | bool]]] = [[] for _ in range(n_ctrl)]
    for ph in eval_phases:
        scan_env.reset_gpu(seed=0, options={"phase_steps": int(ph)})
        cl_h = np.zeros((n_steps, n_ctrl), dtype=np.float64)
        cd_h = np.zeros((n_steps, n_ctrl), dtype=np.float64)
        act_h = np.zeros((n_steps, n_ctrl), dtype=np.float64)
        tot_r = np.zeros(n_ctrl, dtype=np.float64)
        div_a = np.zeros(n_ctrl, dtype=np.bool_)

        for t in range(n_steps):
            acts = np.zeros(n_ctrl, dtype=np.float32)
            acts[1] = 1.0
            acts[2] = -1.0
            for k, fp in enumerate(f_plus_grid):
                acts[3 + k] = float(np.sin(2.0 * np.pi * float(fp) * (t + 0.5) * conv_ratio))
            _, rew, term, _, info = scan_env.step_gpu(acts[:, None])
            tot_r += rew.cpu().numpy()
            div_a |= term.cpu().numpy()
            cl_h[t] = info["cl_mean"]
            cd_h[t] = info["cd_mean"]
            act_h[t] = acts

        cl_u = float(np.mean(cl_h[late_sl, 0]))
        cd_u = float(np.mean(cd_h[late_sl, 0]))
        ld_u = cl_u / max(cd_u, 1e-6)
        for c_idx in range(n_ctrl):
            cl_c = float(np.mean(cl_h[late_sl, c_idx]))
            cd_c = float(np.mean(cd_h[late_sl, c_idx]))
            ld_c = 0.0 if div_a[c_idx] else cl_c / max(cd_c, 1e-6)
            per_ctrl_phases[c_idx].append(
                {
                    "phase_steps": int(ph),
                    "episode_return": float(tot_r[c_idx]),
                    "cl": cl_c,
                    "cd": cd_c,
                    "ld": ld_c,
                    "cl_rms": float(np.std(cl_h[late_sl, c_idx])),
                    "cl_gain_pct": float(100.0 * (cl_c - cl_u) / max(abs(cl_u), 1e-6)),
                    "drag_reduction_pct": float(100.0 * (cd_u - cd_c) / max(abs(cd_u), 1e-6)),
                    "ld_gain_pct": float(100.0 * (ld_c - ld_u) / max(abs(ld_u), 1e-6)),
                    "act_rms": float(np.sqrt(np.mean(act_h[late_sl, c_idx] ** 2))),
                    "act_mean": float(np.mean(act_h[late_sl, c_idx])),
                    "act_std": float(np.std(act_h[late_sl, c_idx])),
                    "diverged": bool(div_a[c_idx]),
                }
            )

    unc_eval = _aggregate_phase_records(per_ctrl_phases[0])
    static_pos = _aggregate_phase_records(per_ctrl_phases[1])
    static_neg = _aggregate_phase_records(per_ctrl_phases[2])
    sweep: list[dict[str, Any]] = []
    for k, fp in enumerate(f_plus_grid):
        rec = _aggregate_phase_records(per_ctrl_phases[3 + k])
        rec["f_plus"] = float(fp)
        sweep.append(rec)
    best_ol = max(sweep, key=lambda r: r["mean_return"])

    if verbose:
        print(
            f"[Baselines] Uncontrolled: Cl={unc_eval['mean_cl']:.3f} Cd={unc_eval['mean_cd']:.3f} "
            f"L/D={unc_eval['mean_ld']:.2f} Ret={unc_eval['mean_return']:+.1f}"
        )
        print(
            f"[Anti-Cheat] Static +1: Cl={static_pos['mean_cl']:.3f} "
            f"({static_pos['mean_cl_gain_pct']:+.1f}%) "
            f"L/D={static_pos['mean_ld']:.2f} Ret={static_pos['mean_return']:+.1f} | "
            f"Static -1: Cl={static_neg['mean_cl']:.3f} "
            f"({static_neg['mean_cl_gain_pct']:+.1f}%) "
            f"L/D={static_neg['mean_ld']:.2f} Ret={static_neg['mean_return']:+.1f}"
        )
        print(
            f"[Open-Loop Best] F+={best_ol['f_plus']:.2f}: Cl={best_ol['mean_cl']:.3f} "
            f"({best_ol['mean_cl_gain_pct']:+.1f}%) Cd={best_ol['mean_cd']:.3f} "
            f"({best_ol['mean_drag_reduction_pct']:+.1f}%) L/D={best_ol['mean_ld']:.2f} "
            f"({best_ol['mean_ld_gain_pct']:+.1f}%) Ret={best_ol['mean_return']:+.1f}"
        )
    return {
        "uncontrolled": unc_eval,
        "static_pos": static_pos,
        "static_neg": static_neg,
        "open_loop_sweep": sweep,
        "open_loop_best": best_ol,
    }


def _build_stall_env_kwargs(
    *,
    backend: str,
    grid: tuple[int, int, float],
    airfoil_params: AirfoilParams,
    reynolds: float,
    u_inlet: float,
    smagorinsky_cs: float,
    sponge: tuple[int, float],
    use_curved_boundary: bool,
    max_jet_speed_ratio: float,
    probe_layout: ProbeLayout,
    obs_noise_std: float,
    history_len: int,
    warmup_steps: int,
    n_substeps: int,
    ramp_chunks: int,
    max_steps: int,
    max_phase_steps: int,
) -> dict[str, Any]:
    nx, ny, chord = grid
    sponge_w, sponge_s = sponge
    return dict(
        backend=backend,
        nx=int(nx),
        ny=int(ny),
        chord=float(chord),
        airfoil_params=airfoil_params,
        reynolds=float(reynolds),
        u_inlet=float(u_inlet),
        smagorinsky_cs=float(smagorinsky_cs),
        sponge_width=int(sponge_w),
        sponge_strength=float(sponge_s),
        use_curved_boundary=bool(use_curved_boundary),
        max_jet_speed_ratio=float(max_jet_speed_ratio),
        slot1_x_range=DEFAULT_SLOT1_X_RANGE,
        slot2_x_range=DEFAULT_SLOT2_X_RANGE,
        probe_layout=probe_layout,
        obs_noise_std=float(obs_noise_std),
        history_len=int(history_len),
        include_prev_action=True,
        warmup_steps=int(warmup_steps),
        baseline_window=min(DEFAULT_STALL_BASELINE_WINDOW, int(warmup_steps)),
        n_substeps=int(n_substeps),
        ramp_chunks=int(ramp_chunks),
        force_sample_stride=5,
        max_steps=int(max_steps),
        max_phase_steps=int(max_phase_steps),
    )


def run_train_airfoil_stall(
    *,
    policy: PolicyType = "gru",
    probe_layout: ProbeLayout = "surface",
    history_len: int | None = None,
    obs_noise_std: float = 0.0,
    hidden_size: int = 64,
    num_envs: int = 16,
    rollout_steps: int = 80,
    total_timesteps: int = 38400,
    seed: int = 0,
    backend: str = "auto",
    use_curved_boundary: bool = True,
    grid: tuple[int, int, float] = (DEFAULT_STALL_NX, DEFAULT_STALL_NY, DEFAULT_STALL_CHORD),
    airfoil_params: AirfoilParams = DEFAULT_STALL_PARAMS,
    reynolds: float = DEFAULT_STALL_REYNOLDS,
    u_inlet: float = DEFAULT_STALL_U_INLET,
    smagorinsky_cs: float = DEFAULT_STALL_SMAGORINSKY_CS,
    sponge: tuple[int, float] = (DEFAULT_STALL_SPONGE_WIDTH, DEFAULT_STALL_SPONGE_STRENGTH),
    max_jet_speed_ratio: float = DEFAULT_MAX_JET_SPEED_RATIO,
    warmup_steps: int = DEFAULT_STALL_WARMUP,
    n_substeps: int = DEFAULT_STALL_SUBSTEPS,
    ramp_chunks: int = DEFAULT_STALL_RAMP_CHUNKS,
    max_steps: int = DEFAULT_STALL_MAX_STEPS,
    max_phase_steps: int = DEFAULT_STALL_MAX_PHASE,
    lr: float | None = None,
    anneal_lr: bool = True,
    update_epochs: int = 8,
    num_minibatches: int = 4,
    gamma: float = 0.99,
    gae_lambda: float = 0.96,
    clip_coef: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0,
    max_grad_norm: float = 0.5,
    eval_every_updates: int = 5,
    eval_phases: tuple[int, ...] = DEFAULT_EVAL_PHASES,
    shared_eval_vec: VectorizedAirfoilStallAFCEnv | None = None,
    unc_ref: dict[str, Any] | None = None,
    out_dir: str | Path = "outputs/airfoil_stall_afc",
    verbose: int = 1,
) -> dict[str, Any]:
    """Train one GPU-native batched MLP-PPO or GRU-PPO run on VectorizedAirfoilStallAFCEnv."""
    resolved_backend, device = _resolve_backend_and_device(backend)
    resolved_hist = (1 if policy == "gru" else 5) if history_len is None else int(history_len)
    resolved_lr = (5e-4 if policy == "gru" else 3e-4) if lr is None else float(lr)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    env_kw = _build_stall_env_kwargs(
        backend=resolved_backend,
        grid=grid,
        airfoil_params=airfoil_params,
        reynolds=reynolds,
        u_inlet=u_inlet,
        smagorinsky_cs=smagorinsky_cs,
        sponge=sponge,
        use_curved_boundary=use_curved_boundary,
        max_jet_speed_ratio=max_jet_speed_ratio,
        probe_layout=probe_layout,
        obs_noise_std=obs_noise_std,
        history_len=resolved_hist,
        warmup_steps=warmup_steps,
        n_substeps=n_substeps,
        ramp_chunks=ramp_chunks,
        max_steps=max_steps,
        max_phase_steps=max_phase_steps,
    )
    vec_env = VectorizedAirfoilStallAFCEnv(
        num_envs=num_envs,
        randomize_phase=True,
        reset_phase_steps=min(120, max_phase_steps),
        **env_kw,
    )
    eval_vec = (
        VectorizedAirfoilStallAFCEnv(
            num_envs=len(eval_phases), randomize_phase=False, reset_phase_steps=0, **env_kw
        )
        if shared_eval_vec is None
        else shared_eval_vec
    )
    if unc_ref is None:
        unc_ref = evaluate_stall_multiphase_batched(
            eval_vec, None, device, eval_phases=eval_phases, n_steps=max_steps
        )

    obs_dim = int(vec_env.single_observation_space.shape[0])
    agent: ActorCriticGRU | ActorCriticMLP = (
        ActorCriticGRU(obs_dim, hidden_size=hidden_size).to(device)
        if policy == "gru"
        else ActorCriticMLP(obs_dim, hidden=max(hidden_size, 128)).to(device)
    )
    optimizer = torch.optim.Adam(agent.parameters(), lr=resolved_lr, eps=1e-5)

    obs, _ = vec_env.reset_gpu(seed=seed)
    hidden = agent.initial_hidden(num_envs, device) if isinstance(agent, ActorCriticGRU) else None
    next_ep_start = torch.ones(num_envs, dtype=torch.float32, device=device)

    steps_per_update = num_envs * rollout_steps
    num_updates = max(1, total_timesteps // steps_per_update)
    buffers = {
        "obs": torch.zeros((rollout_steps, num_envs, obs_dim), dtype=torch.float32, device=device),
        "act": torch.zeros((rollout_steps, num_envs, 1), dtype=torch.float32, device=device),
        "logp": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "rew": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "done": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "val": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "ep_start": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
    }

    eval_timesteps: list[int] = []
    eval_returns: list[float] = []
    eval_lds: list[float] = []
    best_eval: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None

    t0 = time.perf_counter()
    train_env_time = 0.0
    for update in range(1, num_updates + 1):
        if anneal_lr:
            frac = 1.0 - (update - 1.0) / max(num_updates, 1)
            optimizer.param_groups[0]["lr"] = max(resolved_lr * frac, 0.1 * resolved_lr)

        init_h = hidden.clone() if hidden is not None else None
        t_roll = time.perf_counter()
        obs, hidden, next_ep_start, adv_buf, ret_buf = _collect_rollout(
            vec_env,  # type: ignore[arg-type]
            agent,
            obs,
            hidden,
            next_ep_start,
            buffers,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        if isinstance(agent, ActorCriticGRU):
            assert init_h is not None
            _ppo_update_gru(
                agent,
                optimizer,
                buffers["obs"],
                buffers["act"],
                buffers["logp"],
                adv_buf,
                ret_buf,
                buffers["ep_start"],
                init_h,
                num_minibatches=num_minibatches,
                update_epochs=update_epochs,
                clip_coef=clip_coef,
                vf_coef=vf_coef,
                ent_coef=ent_coef,
                max_grad_norm=max_grad_norm,
            )
        else:
            _ppo_update_mlp(
                agent,
                optimizer,
                buffers["obs"].reshape(-1, obs_dim),
                buffers["act"].reshape(-1, 1),
                buffers["logp"].reshape(-1),
                adv_buf.reshape(-1),
                ret_buf.reshape(-1),
                num_minibatches=num_minibatches,
                update_epochs=update_epochs,
                clip_coef=clip_coef,
                vf_coef=vf_coef,
                ent_coef=ent_coef,
                max_grad_norm=max_grad_norm,
            )
        train_env_time += time.perf_counter() - t_roll

        if update % eval_every_updates == 0 or update == num_updates:
            ev = evaluate_stall_multiphase_batched(
                eval_vec,
                agent,
                device,
                eval_phases=eval_phases,
                n_steps=max_steps,
                unc_ref=unc_ref,
            )
            step_now = update * steps_per_update
            eval_timesteps.append(step_now)
            eval_returns.append(float(ev["mean_return"]))
            eval_lds.append(float(ev["mean_ld"]))
            if best_eval is None or ev["mean_return"] > best_eval["mean_return"]:
                best_eval = ev
                best_state = copy.deepcopy(agent.state_dict())
            if verbose:
                sps_now = step_now / max(train_env_time, 1e-6)
                print(
                    f"[{policy.upper()}-{probe_layout} s={seed}] upd {update:3d}/{num_updates} "
                    f"({step_now:6d} steps, {sps_now:5.0f} sps) Ret={ev['mean_return']:+6.1f} "
                    f"Cl={ev['mean_cl']:.3f} ({ev['mean_cl_gain_pct']:+.1f}%) "
                    f"Cd={ev['mean_cd']:.3f} ({ev['mean_drag_reduction_pct']:+.1f}%) "
                    f"L/D={ev['mean_ld']:.2f} ({ev['mean_ld_gain_pct']:+.1f}%) "
                    f"a={ev['mean_act_mean']:+.2f}±{ev['mean_act_std']:.2f}"
                )

    total_time = time.perf_counter() - t0
    executed_steps = num_updates * steps_per_update
    env_sps = executed_steps / max(train_env_time, 1e-6)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / f"{policy}_{probe_layout}_seed{seed}.pt"
    assert best_state is not None and best_eval is not None
    torch.save(
        {
            "policy": policy,
            "probe_layout": probe_layout,
            "obs_dim": obs_dim,
            "hidden_size": hidden_size if policy == "gru" else max(hidden_size, 128),
            "history_len": resolved_hist,
            "state_dict": best_state,
            "best_eval": best_eval,
        },
        ckpt_path,
    )
    return {
        "policy": policy,
        "probe_layout": probe_layout,
        "seed": int(seed),
        "backend": resolved_backend,
        "num_envs": int(num_envs),
        "obs_dim": obs_dim,
        "n_probes": int(vec_env.probes.n_probes),
        "probe_fields": list(vec_env.probes.fields),
        "executed_timesteps": int(executed_steps),
        "train_seconds": float(train_env_time),
        "wall_seconds": float(total_time),
        "env_steps_per_sec": float(env_sps),
        "eval_timesteps": eval_timesteps,
        "eval_returns": eval_returns,
        "eval_lds": eval_lds,
        "best_eval": best_eval,
        "checkpoint_path": str(ckpt_path),
    }


def _load_agent_from_ckpt(
    ckpt_path: str | Path, device: torch.device
) -> ActorCriticGRU | ActorCriticMLP:
    data = torch.load(ckpt_path, map_location=device, weights_only=False)
    if data["policy"] == "gru":
        agent: ActorCriticGRU | ActorCriticMLP = ActorCriticGRU(
            int(data["obs_dim"]), hidden_size=int(data["hidden_size"])
        ).to(device)
    else:
        agent = ActorCriticMLP(int(data["obs_dim"]), hidden=int(data["hidden_size"])).to(device)
    agent.load_state_dict(data["state_dict"])
    agent.eval()
    return agent


def run_full_benchmark(
    *,
    backend: str = "auto",
    seeds: tuple[int, ...] = (0, 1, 2),
    num_envs: int = 16,
    rollout_steps: int = 80,
    total_timesteps: int = 38400,
    eval_every_updates: int = 5,
    eval_phases: tuple[int, ...] = DEFAULT_EVAL_PHASES,
    grid: tuple[int, int, float] = (DEFAULT_STALL_NX, DEFAULT_STALL_NY, DEFAULT_STALL_CHORD),
    sponge: tuple[int, float] = (DEFAULT_STALL_SPONGE_WIDTH, DEFAULT_STALL_SPONGE_STRENGTH),
    warmup_steps: int = DEFAULT_STALL_WARMUP,
    n_substeps: int = DEFAULT_STALL_SUBSTEPS,
    ramp_chunks: int = DEFAULT_STALL_RAMP_CHUNKS,
    max_steps: int = DEFAULT_STALL_MAX_STEPS,
    max_phase_steps: int = DEFAULT_STALL_MAX_PHASE,
    f_plus_grid: tuple[float, ...] = DEFAULT_F_PLUS_GRID,
    out_dir: str | Path = "outputs/airfoil_stall_benchmark",
    png_path: str | Path = "docs/assets/airfoil_stall_afc_summary.png",
    gif_path: str | Path = "docs/assets/airfoil_stall_afc.gif",
    verbose: int = 1,
) -> dict[str, Any]:
    """Run complete 4-way stalled airfoil Bouzidi AFC benchmark and export PNG + GIF."""
    resolved_backend, device = _resolve_backend_and_device(backend)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    surf_kw = _build_stall_env_kwargs(
        backend=resolved_backend,
        grid=grid,
        airfoil_params=DEFAULT_STALL_PARAMS,
        reynolds=DEFAULT_STALL_REYNOLDS,
        u_inlet=DEFAULT_STALL_U_INLET,
        smagorinsky_cs=DEFAULT_STALL_SMAGORINSKY_CS,
        sponge=sponge,
        use_curved_boundary=True,
        max_jet_speed_ratio=DEFAULT_MAX_JET_SPEED_RATIO,
        probe_layout="surface",
        obs_noise_std=0.0,
        history_len=1,
        warmup_steps=warmup_steps,
        n_substeps=n_substeps,
        ramp_chunks=ramp_chunks,
        max_steps=max_steps,
        max_phase_steps=max_phase_steps,
    )
    wake_kw = dict(surf_kw, probe_layout="wake", history_len=5)

    # 1. Batched 13-slot Open-Loop F+ & Static Anti-Cheat scan across all eval phases.
    ol_summary = run_open_loop_scan_batched(
        surf_kw,
        f_plus_grid=f_plus_grid,
        eval_phases=eval_phases,
        n_steps=max_steps,
        verbose=verbose,
    )
    unc_ref = ol_summary["uncontrolled"]

    # 2. Multi-seed GPU-Native Wake MLP-PPO and Surface Cp POMDP GRU-PPO (reusing B=4 eval envs).
    wake_eval_vec = VectorizedAirfoilStallAFCEnv(
        num_envs=len(eval_phases), randomize_phase=False, reset_phase_steps=0, **wake_kw
    )
    wake_mlp_runs: list[dict[str, Any]] = []
    for s in seeds:
        wake_mlp_runs.append(
            run_train_airfoil_stall(
                policy="mlp",
                probe_layout="wake",
                history_len=5,
                num_envs=num_envs,
                rollout_steps=rollout_steps,
                total_timesteps=total_timesteps,
                seed=s,
                backend=resolved_backend,
                grid=grid,
                sponge=sponge,
                warmup_steps=warmup_steps,
                n_substeps=n_substeps,
                ramp_chunks=ramp_chunks,
                max_steps=max_steps,
                max_phase_steps=max_phase_steps,
                eval_every_updates=eval_every_updates,
                eval_phases=eval_phases,
                shared_eval_vec=wake_eval_vec,
                unc_ref=unc_ref,
                out_dir=out_path / "checkpoints",
                verbose=verbose,
            )
        )
    del wake_eval_vec

    surf_eval_vec = VectorizedAirfoilStallAFCEnv(
        num_envs=len(eval_phases), randomize_phase=False, reset_phase_steps=0, **surf_kw
    )
    surface_gru_runs: list[dict[str, Any]] = []
    for s in seeds:
        surface_gru_runs.append(
            run_train_airfoil_stall(
                policy="gru",
                probe_layout="surface",
                history_len=1,
                num_envs=num_envs,
                rollout_steps=rollout_steps,
                total_timesteps=total_timesteps,
                seed=s,
                backend=resolved_backend,
                grid=grid,
                sponge=sponge,
                warmup_steps=warmup_steps,
                n_substeps=n_substeps,
                ramp_chunks=ramp_chunks,
                max_steps=max_steps,
                max_phase_steps=max_phase_steps,
                eval_every_updates=eval_every_updates,
                eval_phases=eval_phases,
                shared_eval_vec=surf_eval_vec,
                unc_ref=unc_ref,
                out_dir=out_path / "checkpoints",
                verbose=verbose,
            )
        )
    del surf_eval_vec

    summary: dict[str, Any] = {
        "backend": resolved_backend,
        "grid": list(grid),
        "reynolds": DEFAULT_STALL_REYNOLDS,
        "aoa_deg": DEFAULT_STALL_PARAMS.alpha_deg,
        "use_curved_boundary": True,
        **ol_summary,
        "wake_mlp": wake_mlp_runs,
        "surface_gru": surface_gru_runs,
    }

    # 3. Single-env synchronized flow-field capture using best Surface Cp POMDP GRU-PPO.
    best_gru_run = max(surface_gru_runs, key=lambda r: r["best_eval"]["mean_return"])
    best_agent = _load_agent_from_ckpt(best_gru_run["checkpoint_path"], device)
    viz_env = AirfoilStallAFCEnv(randomize_phase=False, use_snapshot=True, **surf_kw)
    capture_every = max(1, (max_steps + 59) // 60)
    unc_roll = _rollout_stall_single(
        viz_env,
        None,
        n_steps=max_steps,
        phase_steps=0,
        capture_every=capture_every,
        record_mean_fields=True,
    )
    ctl_roll = _rollout_stall_single(
        viz_env,
        _agent_policy_factory(best_agent, device)(),
        n_steps=max_steps,
        phase_steps=0,
        capture_every=capture_every,
        record_mean_fields=True,
    )

    ctl_title = "Closed-Loop Wall-Surface Cp GRU-PPO (14 Wall Taps, Zero Wake Probes, Bouzidi DSJA)"
    gif_out = export_stall_comparison_gif(
        unc_frames=unc_roll["frames"],
        ctl_frames=ctl_roll["frames"],
        unc_cl=unc_roll["cl_series"],
        unc_cd=unc_roll["cd_series"],
        ctl_cl=ctl_roll["cl_series"],
        ctl_cd=ctl_roll["cd_series"],
        ctl_actions=ctl_roll["action_series"],
        frame_step_indices=ctl_roll["frame_indices"],
        mask=viz_env.mask,
        chord=viz_env._chord,
        x_pivot=viz_env._x_pivot,
        y_pivot=viz_env._y_pivot,
        params=viz_env.airfoil_params,
        probe_coords=viz_env.probes.coords,
        slot1_coords=viz_env.slot1_coords,
        slot2_coords=viz_env.slot2_coords,
        slot1_normal=viz_env._jets.slot1_normal,
        slot2_normal=viz_env._jets.slot2_normal,
        ctl_title=ctl_title,
        gif_path=gif_path,
        fps=10,
    )
    png_out = export_stall_summary_figure(
        unc_mean_fields=unc_roll["mean_fields"],
        ctl_mean_fields=ctl_roll["mean_fields"],
        mask=viz_env.mask,
        chord=viz_env._chord,
        x_pivot=viz_env._x_pivot,
        y_pivot=viz_env._y_pivot,
        params=viz_env.airfoil_params,
        u_inlet=viz_env._u_inlet,
        slot1_range=DEFAULT_SLOT1_X_RANGE,
        slot2_range=DEFAULT_SLOT2_X_RANGE,
        benchmark_summary=summary,
        ctl_label="Surface Cp GRU-PPO",
        png_path=png_path,
    )

    summary["png_path"] = str(png_out)
    summary["gif_path"] = str(gif_out)
    summary["gif_size_mb"] = float(gif_out.stat().st_size / (1024 * 1024))
    (out_path / "stall_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if verbose:
        print("\n=== Stalled Airfoil Bouzidi DSJA 4-Phase Benchmark Summary ===")
        ol_lbl = f"Open-Loop Opt (F+={summary['open_loop_best']['f_plus']:.2f})"
        for label, entry in (
            ("Uncontrolled Stall", summary["uncontrolled"]),
            ("Static +1 (Anti-Cheat)", summary["static_pos"]),
            ("Static -1 (Anti-Cheat)", summary["static_neg"]),
            (ol_lbl, summary["open_loop_best"]),
            ("Wake MLP-PPO (B=16)", summary["wake_mlp"]),
            ("Surface Cp GRU-PPO (h=1, B=16)", summary["surface_gru"]),
        ):
            if isinstance(entry, list):
                ret_m = float(np.mean([r["best_eval"]["mean_return"] for r in entry]))
                ret_s = float(np.std([r["best_eval"]["mean_return"] for r in entry]))
                cl_m = float(np.mean([r["best_eval"]["mean_cl"] for r in entry]))
                cd_m = float(np.mean([r["best_eval"]["mean_cd"] for r in entry]))
                ld_m = float(np.mean([r["best_eval"]["mean_ld"] for r in entry]))
                ld_s = float(np.std([r["best_eval"]["mean_ld"] for r in entry]))
                sps_m = float(np.mean([r["env_steps_per_sec"] for r in entry]))
                print(
                    f"  {label:32s} | Ret={ret_m:+6.1f}±{ret_s:4.1f} | "
                    f"Cl={cl_m:.3f} Cd={cd_m:.3f} L/D={ld_m:.2f}±{ld_s:.2f} | {sps_m:.0f} sps"
                )
            else:
                print(
                    f"  {label:32s} | Ret={entry['mean_return']:+6.1f}      | "
                    f"Cl={entry['mean_cl']:.3f} Cd={entry['mean_cd']:.3f} "
                    f"L/D={entry['mean_ld']:.2f}"
                )
        print(f"Saved PNG: {png_out} | GIF: {gif_out} ({summary['gif_size_mb']:.2f} MB)")
    return summary


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stalled Airfoil DSJA Active Reattachment RL")
    p.add_argument("--benchmark", action="store_true", help="Run full 4-way benchmark + assets")
    p.add_argument("--open-loop-scan", action="store_true", help="Run open-loop F+ scan only")
    p.add_argument("--policy", choices=("gru", "mlp"), default="gru")
    p.add_argument("--probe-layout", choices=("wake", "surface"), default="surface")
    p.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=80)
    p.add_argument("--total-timesteps", type=int, default=38400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out-dir", type=str, default="outputs/airfoil_stall_afc")
    p.add_argument("--png", type=str, default="docs/assets/airfoil_stall_afc_summary.png")
    p.add_argument("--gif", type=str, default="docs/assets/airfoil_stall_afc.gif")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.benchmark:
        run_full_benchmark(
            backend=args.backend,
            seeds=tuple(args.seeds),
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            total_timesteps=args.total_timesteps,
            out_dir=args.out_dir,
            png_path=args.png,
            gif_path=args.gif,
        )
        return
    if args.open_loop_scan:
        resolved_backend, _ = _resolve_backend_and_device(args.backend)
        env_kw = _build_stall_env_kwargs(
            backend=resolved_backend,
            grid=(DEFAULT_STALL_NX, DEFAULT_STALL_NY, DEFAULT_STALL_CHORD),
            airfoil_params=DEFAULT_STALL_PARAMS,
            reynolds=DEFAULT_STALL_REYNOLDS,
            u_inlet=DEFAULT_STALL_U_INLET,
            smagorinsky_cs=DEFAULT_STALL_SMAGORINSKY_CS,
            sponge=(DEFAULT_STALL_SPONGE_WIDTH, DEFAULT_STALL_SPONGE_STRENGTH),
            use_curved_boundary=True,
            max_jet_speed_ratio=DEFAULT_MAX_JET_SPEED_RATIO,
            probe_layout="surface",
            obs_noise_std=0.0,
            history_len=1,
            warmup_steps=DEFAULT_STALL_WARMUP,
            n_substeps=DEFAULT_STALL_SUBSTEPS,
            ramp_chunks=DEFAULT_STALL_RAMP_CHUNKS,
            max_steps=DEFAULT_STALL_MAX_STEPS,
            max_phase_steps=DEFAULT_STALL_MAX_PHASE,
        )
        run_open_loop_scan_batched(env_kw)
        return
    run_train_airfoil_stall(
        policy=args.policy,
        probe_layout=args.probe_layout,
        backend=args.backend,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        total_timesteps=args.total_timesteps,
        seed=args.seed,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
