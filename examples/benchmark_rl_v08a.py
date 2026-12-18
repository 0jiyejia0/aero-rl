"""v0.8a 3-Benchmark GPU Suite with Strict Train / Validation / Held-Out Phase Separation.

Benchmarks (RTX 4070 Ti SUPER CUDA, 3-seed mean +- std reported ONLY on Held-Out Unseen Phases):
  A. Re=100 Laminar Cylinder AFC (Held-Out: 162, 487, 812, 1137)
  B. Re=800 Turbulent LES Wall-Surface Cp POMDP (12 taps, h=1, clean & sigma=0.50;
     Held-Out: 130, 390, 650, 910) + GRU hidden-state Cd/Cl reconstruction R^2
  C. AoA=20 deg Stalled Airfoil Bouzidi DSJA (14 wall Cp taps, h=1;
     Held-Out: 125, 375, 625, 875)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from _rl_core.distributions import build_cylinder_reflection_op  # noqa: E402
from _rl_core.era_lqg import identify_and_tune_era_lqg  # noqa: E402
from _rl_core.ppo_v2 import PPOv2Config, train_ppo_v2  # noqa: E402
from _rl_core.sac_batched import SACConfig, train_sac_batched  # noqa: E402
from _rl_v08a_eval import (  # noqa: E402
    aggregate_seed_evals,
    evaluate_airfoil_phases,
    evaluate_cylinder_phases,
    fit_cem_13d_on_val,
    make_open_loop_sin_policy,
    trace_gru_physics_reconstruction,
)
from _rl_v08a_viz import export_rl_v08a_figure  # noqa: E402
from train_afc_batched import resolve_backend  # noqa: E402
from train_afc_recurrent import (  # noqa: E402
    ActorCriticGRU as LegacyActorCriticGRU,
)
from train_afc_recurrent import (  # noqa: E402
    _collect_rollout as legacy_collect_rollout,
)
from train_afc_recurrent import (  # noqa: E402
    _ppo_update_gru as legacy_ppo_update_gru,
)

from aero_rl import (  # noqa: E402
    AirfoilStallAFCEnv,
    CylinderAFCEnv,
    VectorizedAirfoilStallAFCEnv,
    VectorizedCylinderAFCEnv,
)
from aero_rl._airfoil_afc_utils import (  # noqa: E402
    DEFAULT_MAX_JET_SPEED_RATIO,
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

CYL_KEYS = (
    "mean_return",
    "mean_drag_reduction_pct",
    "mean_cl_rms_reduction_pct",
    "mean_cd_controlled",
    "mean_cl_rms_controlled",
    "mean_act_rms",
    "env_steps_per_sec",
    "train_wall_time_s",
)
AIR_KEYS = (
    "mean_return",
    "mean_cl",
    "mean_cd",
    "mean_ld",
    "mean_cl_gain_pct",
    "mean_drag_reduction_pct",
    "mean_ld_gain_pct",
    "mean_act_rms",
    "env_steps_per_sec",
    "train_wall_time_s",
)


def _train_legacy_v06b_gru(
    vec_env: VectorizedCylinderAFCEnv,
    val_vec: VectorizedCylinderAFCEnv,
    *,
    val_phases: tuple[int, ...],
    unc_val: dict[str, Any],
    total_timesteps: int,
    rollout_steps: int,
    max_steps: int,
    seed: int,
) -> dict[str, Any]:
    """Train exact v0.6b vanilla Surface GRU-PPO baseline (unbounded Gaussian, symmetric critic)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    obs, _ = vec_env.reset_gpu(seed=seed)
    device = obs.device
    num_envs = int(vec_env.num_envs)
    obs_dim = int(obs.shape[1])
    agent = LegacyActorCriticGRU(obs_dim=obs_dim, hidden_size=64).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)

    buffers = {
        "obs": torch.zeros((rollout_steps, num_envs, obs_dim), dtype=torch.float32, device=device),
        "act": torch.zeros((rollout_steps, num_envs, 1), dtype=torch.float32, device=device),
        "logp": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "rew": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "done": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "val": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "ep_start": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
    }
    hidden = agent.initial_hidden(num_envs, device)
    next_ep_start = torch.ones(num_envs, dtype=torch.float32, device=device)
    batch_steps = num_envs * rollout_steps
    num_updates = max(1, (total_timesteps + batch_steps - 1) // batch_steps)
    actual_steps = num_updates * batch_steps

    best_ret = -float("inf")
    best_state = copy.deepcopy(agent.state_dict())
    train_s = 0.0
    for upd in range(1, num_updates + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        frac = 1.0 - (upd - 1.0) / max(1, num_updates)
        optimizer.param_groups[0]["lr"] = max(0.05 * 3e-4, frac * 3e-4)
        init_h = hidden.clone()
        obs, hidden, next_ep_start, adv_buf, ret_buf = legacy_collect_rollout(
            vec_env, agent, obs, hidden, next_ep_start, buffers, gamma=0.99, gae_lambda=0.95
        )
        legacy_ppo_update_gru(
            agent, optimizer, buffers["obs"], buffers["act"], buffers["logp"],
            adv_buf, ret_buf, buffers["ep_start"], init_h,
            num_minibatches=4, update_epochs=6, clip_coef=0.2,
            vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5, target_kl=0.03,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_s += time.perf_counter() - t0
        if upd == num_updates or upd % 5 == 0:
            ev = evaluate_cylinder_phases(
                val_vec, agent, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
            )
            if ev["mean_return"] >= best_ret:
                best_ret = float(ev["mean_return"])
                best_state = copy.deepcopy(agent.state_dict())

    agent.load_state_dict(best_state)
    return {
        "agent": agent,
        "train_wall_time_s": train_s,
        "env_steps_per_sec": float(actual_steps / max(train_s, 1e-9)),
    }


def _run_bench_a_re100(
    *,
    backend: str,
    device: torch.device,
    seeds: tuple[int, ...],
    num_envs: int,
    rollout_steps: int,
    ppo_steps: int,
    sac_steps: int,
    grid: tuple[int, int, float],
    sponge: tuple[int, float],
    warmup_steps: int,
    n_substeps: int,
    ramp_chunks: int,
    max_steps: int,
    val_phases: tuple[int, ...],
    test_phases: tuple[int, ...],
    cem_iters: int,
    cem_pop: int,
    sysid_steps: int,
    verbose: int,
) -> dict[str, Any]:
    nx, ny, d = grid
    sp_w, sp_s = sponge
    base_kw: dict[str, Any] = dict(
        nx=nx, ny=ny, diameter=d, u_inlet=0.08, reynolds=100.0, backend=backend,
        sponge_width=sp_w, sponge_strength=sp_s, smagorinsky_cs=0.0,
        include_prev_action=True, warmup_steps=warmup_steps,
        baseline_window=min(2000, warmup_steps), n_substeps=n_substeps,
        ramp_chunks=ramp_chunks, force_sample_stride=5, max_steps=max_steps,
    )
    wake_kw = dict(base_kw, probe_layout="wake", history_len=2)
    surf_kw = dict(base_kw, probe_layout="surface", history_len=1)

    eval_wake = VectorizedCylinderAFCEnv(
        num_envs=len(test_phases), randomize_phase=False, max_phase_steps=0, **wake_kw
    )
    eval_surf = VectorizedCylinderAFCEnv(
        num_envs=len(test_phases), randomize_phase=False, max_phase_steps=0, **surf_kw
    )
    unc_val = evaluate_cylinder_phases(
        eval_wake, None, device, phases=val_phases, n_steps=max_steps
    )
    unc_test = evaluate_cylinder_phases(
        eval_wake, None, device, phases=test_phases, n_steps=max_steps
    )
    if verbose:
        print(
            f"\n=== Benchmark A: Re=100 Cylinder (Held-Out {test_phases}) ===\n"
            f"  Uncontrolled: ret={unc_test['mean_return']:+.2f} "
            f"Cd={unc_test['mean_cd_controlled']:.4f} "
            f"Cl_rms={unc_test['mean_cl_rms_controlled']:.4f}"
        )

    # 1. Pure-NumPy ERA/OKID-LQG (Wake & Surface) tuned ONLY on val_phases.
    sysid_wake = CylinderAFCEnv(
        **dict(wake_kw, max_steps=max(max_steps, sysid_steps + 20)),
        randomize_phase=False, max_phase_steps=0,
    )
    lqg_w, meta_w = identify_and_tune_era_lqg(
        sysid_wake,
        lambda c: evaluate_cylinder_phases(
            eval_wake, c, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
        ),
        n_sysid_steps=sysid_steps, n_baseline_steps=min(100, sysid_steps // 2),
        orders=(6, 10, 14), r_weights=(0.05, 0.2, 1.0, 5.0, 20.0), r_sensors=(0.2, 2.0),
    )
    res_lqg_wake = evaluate_cylinder_phases(
        eval_wake, lqg_w, device, phases=test_phases, n_steps=max_steps, unc_ref=unc_test
    )
    res_lqg_wake["sysid_meta"] = meta_w

    sysid_surf = CylinderAFCEnv(
        **dict(surf_kw, max_steps=max(max_steps, sysid_steps + 20)),
        randomize_phase=False, max_phase_steps=0,
    )
    lqg_s, meta_s = identify_and_tune_era_lqg(
        sysid_surf,
        lambda c: evaluate_cylinder_phases(
            eval_surf, c, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
        ),
        n_sysid_steps=sysid_steps, n_baseline_steps=min(100, sysid_steps // 2),
        orders=(6, 10, 14), r_weights=(0.05, 0.2, 1.0, 5.0, 20.0), r_sensors=(0.2, 2.0),
    )
    res_lqg_surf = evaluate_cylinder_phases(
        eval_surf, lqg_s, device, phases=test_phases, n_steps=max_steps, unc_ref=unc_test
    )
    res_lqg_surf["sysid_meta"] = meta_s

    # 2. 13D Hand-Crafted Antisymmetric CEM (optimized on val_phases -> tested on held-out).
    cem_pol, cem_w = fit_cem_13d_on_val(
        sysid_wake, eval_wake, device, val_phases=val_phases, n_steps=max_steps,
        n_iters=cem_iters, pop_size=cem_pop, elite_k=max(2, cem_pop // 4), seed=0,
    )
    res_cem = evaluate_cylinder_phases(
        eval_wake, lambda o, _t: cem_pol.act(cem_w, o), device,
        phases=test_phases, n_steps=max_steps, unc_ref=unc_test,
    )

    # 3. Equivariant Tanh-PPO (Wake) & Equivariant Batched SAC (Wake).
    max_ph = max(test_phases) + 165 if max(test_phases) > 0 else 0
    refl_wake = build_cylinder_reflection_op(
        eval_wake.probes, ny=ny, history_len=2, include_prev_action=True
    )
    vec_env = VectorizedCylinderAFCEnv(
        num_envs=num_envs, randomize_phase=True, max_phase_steps=max_ph, **wake_kw
    )
    ppo_evals, sac_evals = [], []
    for s in seeds:
        out_p = train_ppo_v2(
            vec_env,
            PPOv2Config(
                policy="mlp", hidden_size=128, rollout_steps=rollout_steps,
                total_timesteps=ppo_steps, lr=3e-4, update_epochs=8, ent_coef=0.002,
                normalize_returns=True, asymmetric=False, equivariant=True,
                eval_every_updates=5, seed=s,
            ),
            reflection_op=refl_wake,
            val_eval_fn=lambda ag, _st: evaluate_cylinder_phases(
                eval_wake, ag, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
            ),
            verbose=verbose,
        )
        ev_p = evaluate_cylinder_phases(
            eval_wake, out_p["agent"], device, phases=test_phases,
            n_steps=max_steps, unc_ref=unc_test,
        )
        ev_p["env_steps_per_sec"] = out_p["env_steps_per_sec"]
        ev_p["train_wall_time_s"] = out_p["train_wall_time_s"]
        ppo_evals.append(ev_p)

        out_s = train_sac_batched(
            vec_env,
            SACConfig(
                total_timesteps=sac_steps, batch_size=min(256, max(16, sac_steps // 2)),
                learning_starts=min(1024, max(num_envs * 2, sac_steps // 8)),
                utd_ratio=0.5, hidden_size=256, asymmetric=False, equivariant=True,
                init_alpha=0.1, eval_every_steps=max(num_envs * 4, sac_steps // 6), seed=s,
            ),
            reflection_op=refl_wake,
            val_eval_fn=lambda ag, _st: evaluate_cylinder_phases(
                eval_wake, ag, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
            ),
            verbose=verbose,
        )
        ev_s = evaluate_cylinder_phases(
            eval_wake, out_s["agent"], device, phases=test_phases,
            n_steps=max_steps, unc_ref=unc_test,
        )
        ev_s["env_steps_per_sec"] = out_s["env_steps_per_sec"]
        ev_s["train_wall_time_s"] = out_s["train_wall_time_s"]
        sac_evals.append(ev_s)
    vec_env.close()

    eval_wake.close()
    eval_surf.close()
    sysid_wake.close()
    sysid_surf.close()
    res_a = {
        "val_phases": list(val_phases),
        "test_phases": list(test_phases),
        "uncontrolled": unc_test,
        "era_lqg_surface": res_lqg_surf,
        "era_lqg_wake": res_lqg_wake,
        "cem_13d": res_cem,
        "equiv_tanh_ppo": aggregate_seed_evals(ppo_evals, CYL_KEYS),
        "equiv_sac": aggregate_seed_evals(sac_evals, CYL_KEYS),
    }
    if verbose:
        _print_bench_a_summary(res_a)
    return res_a


def _run_bench_b_re800(
    *,
    backend: str,
    device: torch.device,
    seeds: tuple[int, ...],
    num_envs: int,
    rollout_steps: int,
    ppo_steps: int,
    sac_steps: int,
    grid: tuple[int, int, float],
    sponge: tuple[int, float],
    warmup_steps: int,
    n_substeps: int,
    ramp_chunks: int,
    max_steps: int,
    val_phases: tuple[int, ...],
    test_phases: tuple[int, ...],
    noise_std: float,
    sysid_steps: int,
    verbose: int,
) -> dict[str, Any]:
    nx, ny, d = grid
    sp_w, sp_s = sponge
    base_kw: dict[str, Any] = dict(
        nx=nx, ny=ny, diameter=d, u_inlet=0.08, reynolds=800.0, backend=backend,
        sponge_width=sp_w, sponge_strength=sp_s, smagorinsky_cs=0.14,
        include_prev_action=True, warmup_steps=warmup_steps,
        baseline_window=min(2000, warmup_steps), n_substeps=n_substeps,
        ramp_chunks=ramp_chunks, force_sample_stride=5, max_steps=max_steps,
    )
    max_ph = max(test_phases) + 130 if max(test_phases) > 0 else 0

    # Wake Oracle upper bound (Equivariant Tanh-PPO on full wake h=2).
    wake_kw = dict(base_kw, probe_layout="wake", history_len=2, obs_noise_std=0.0)
    eval_wake = VectorizedCylinderAFCEnv(
        num_envs=len(test_phases), randomize_phase=False, max_phase_steps=0, **wake_kw
    )
    unc_val = evaluate_cylinder_phases(
        eval_wake, None, device, phases=val_phases, n_steps=max_steps
    )
    unc_test = evaluate_cylinder_phases(
        eval_wake, None, device, phases=test_phases, n_steps=max_steps
    )
    refl_wake = build_cylinder_reflection_op(
        eval_wake.probes, ny=ny, history_len=2, include_prev_action=True
    )
    if verbose:
        print(f"\n=== Benchmark B: Re=800 LES Surface Cp POMDP (Held-Out {test_phases}) ===")
    vec_w = VectorizedCylinderAFCEnv(
        num_envs=num_envs, randomize_phase=True, max_phase_steps=max_ph, **wake_kw
    )
    oracle_evals = []
    for s in seeds:
        out_o = train_ppo_v2(
            vec_w,
            PPOv2Config(
                policy="mlp", hidden_size=128, rollout_steps=rollout_steps,
                total_timesteps=ppo_steps, lr=3e-4, update_epochs=6, ent_coef=0.002,
                normalize_returns=True, asymmetric=False, equivariant=True,
                eval_every_updates=5, seed=s,
            ),
            reflection_op=refl_wake,
            val_eval_fn=lambda ag, _st: evaluate_cylinder_phases(
                eval_wake, ag, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
            ),
            verbose=verbose,
        )
        ev_o = evaluate_cylinder_phases(
            eval_wake, out_o["agent"], device, phases=test_phases,
            n_steps=max_steps, unc_ref=unc_test,
        )
        ev_o["env_steps_per_sec"] = out_o["env_steps_per_sec"]
        ev_o["train_wall_time_s"] = out_o["train_wall_time_s"]
        oracle_evals.append(ev_o)
    vec_w.close()
    eval_wake.close()

    regimes: dict[str, Any] = {}
    best_clean_gru: Any = None
    best_clean_ret = -float("inf")

    for tag, sig in (("clean", 0.0), ("noisy", float(noise_std))):
        surf_kw = dict(base_kw, probe_layout="surface", history_len=1, obs_noise_std=sig)
        eval_s = VectorizedCylinderAFCEnv(
            num_envs=len(test_phases), randomize_phase=False, max_phase_steps=0, **surf_kw
        )
        refl_surf = build_cylinder_reflection_op(
            eval_s.probes, ny=ny, history_len=1, include_prev_action=True
        )
        sysid_s = CylinderAFCEnv(
            **dict(surf_kw, max_steps=max(max_steps, sysid_steps + 20)),
            randomize_phase=False, max_phase_steps=0,
        )
        lqg_c, lqg_meta = identify_and_tune_era_lqg(
            sysid_s,
            lambda c, _ev=eval_s: evaluate_cylinder_phases(
                _ev, c, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
            ),
            n_sysid_steps=sysid_steps, n_baseline_steps=min(100, sysid_steps // 2),
            orders=(6, 10, 14), r_weights=(0.1, 0.5, 2.0, 10.0), r_sensors=(0.5, 5.0),
        )
        ev_lqg = evaluate_cylinder_phases(
            eval_s, lqg_c, device, phases=test_phases, n_steps=max_steps, unc_ref=unc_test
        )
        ev_lqg["sysid_meta"] = lqg_meta
        sysid_s.close()

        vec_s = VectorizedCylinderAFCEnv(
            num_envs=num_envs, randomize_phase=True, max_phase_steps=max_ph,
            return_privileged_state=True, **surf_kw,
        )
        v06b_evals, asym_gru_evals, asym_sac_evals = [], [], []
        for s in seeds:
            # 1) v0.6b vanilla Surface GRU-PPO baseline.
            out_leg = _train_legacy_v06b_gru(
                vec_s, eval_s, val_phases=val_phases, unc_val=unc_val,
                total_timesteps=ppo_steps, rollout_steps=rollout_steps, max_steps=max_steps, seed=s,
            )
            ev_leg = evaluate_cylinder_phases(
                eval_s, out_leg["agent"], device, phases=test_phases,
                n_steps=max_steps, unc_ref=unc_test,
            )
            ev_leg["env_steps_per_sec"] = out_leg["env_steps_per_sec"]
            ev_leg["train_wall_time_s"] = out_leg["train_wall_time_s"]
            v06b_evals.append(ev_leg)

            # 2) Asymmetric Equivariant Tanh GRU-PPO + Aux Physics (full-episode BPTT T=max_steps).
            gru_rollout = min(max_steps, max(rollout_steps, max_steps))
            gru_steps = max(ppo_steps, (ppo_steps * 3) // 2)
            out_g = train_ppo_v2(
                vec_s,
                PPOv2Config(
                    policy="gru", hidden_size=96, rollout_steps=gru_rollout,
                    total_timesteps=gru_steps, lr=5e-4, update_epochs=8, ent_coef=0.002,
                    aux_coef=0.35, aux_force_weight=3.0, aux_wake_weight=0.25,
                    target_kl=0.05, init_log_std=0.0, normalize_returns=True,
                    asymmetric=True, use_aux_physics=True, equivariant=True,
                    eval_every_updates=5, seed=s,
                ),
                reflection_op=refl_surf,
                val_eval_fn=lambda ag, _st, _ev=eval_s: evaluate_cylinder_phases(
                    _ev, ag, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
                ),
                verbose=verbose,
            )
            ev_g = evaluate_cylinder_phases(
                eval_s, out_g["agent"], device, phases=test_phases,
                n_steps=max_steps, unc_ref=unc_test,
            )
            ev_g["env_steps_per_sec"] = out_g["env_steps_per_sec"]
            ev_g["train_wall_time_s"] = out_g["train_wall_time_s"]
            asym_gru_evals.append(ev_g)
            if tag == "clean" and ev_g["mean_return"] > best_clean_ret:
                best_clean_ret = float(ev_g["mean_return"])
                best_clean_gru = copy.deepcopy(out_g["agent"]).eval()

            # 3) Asymmetric Batched SAC (surface actor + privileged wake/force Twin-Q).
            out_sac = train_sac_batched(
                vec_s,
                SACConfig(
                    total_timesteps=sac_steps, batch_size=min(256, max(16, sac_steps // 2)),
                    learning_starts=min(1024, max(num_envs * 2, sac_steps // 8)),
                    utd_ratio=0.5, hidden_size=256, asymmetric=True, equivariant=True,
                    init_alpha=0.15, eval_every_steps=max(num_envs * 4, sac_steps // 6), seed=s,
                ),
                reflection_op=refl_surf,
                val_eval_fn=lambda ag, _st, _ev=eval_s: evaluate_cylinder_phases(
                    _ev, ag, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
                ),
                verbose=verbose,
            )
            ev_sac = evaluate_cylinder_phases(
                eval_s, out_sac["agent"], device, phases=test_phases,
                n_steps=max_steps, unc_ref=unc_test,
            )
            ev_sac["env_steps_per_sec"] = out_sac["env_steps_per_sec"]
            ev_sac["train_wall_time_s"] = out_sac["train_wall_time_s"]
            asym_sac_evals.append(ev_sac)

        vec_s.close()
        eval_s.close()
        regimes[tag] = {
            "obs_noise_std": sig,
            "era_lqg": ev_lqg,
            "v06b_gru": aggregate_seed_evals(v06b_evals, CYL_KEYS),
            "asym_gru_aux": aggregate_seed_evals(asym_gru_evals, CYL_KEYS),
            "asym_sac": aggregate_seed_evals(asym_sac_evals, CYL_KEYS),
        }

    # Trace pure surface-Cp GRU hidden-state reconstruction R^2 on first held-out test phase.
    assert best_clean_gru is not None
    recon_env = CylinderAFCEnv(
        **dict(base_kw, probe_layout="surface", history_len=1, obs_noise_std=0.0),
        randomize_phase=False, max_phase_steps=0,
    )
    recon = trace_gru_physics_reconstruction(
        recon_env, best_clean_gru, device, phase_steps=test_phases[0], n_steps=max_steps
    )
    recon_env.close()

    res_b = {
        "val_phases": list(val_phases),
        "test_phases": list(test_phases),
        "uncontrolled": unc_test,
        "wake_oracle": aggregate_seed_evals(oracle_evals, CYL_KEYS),
        "clean": regimes["clean"],
        "noisy": regimes["noisy"],
        "physics_recon": recon,
    }
    if verbose:
        _print_bench_b_summary(res_b)
    return res_b


def _run_bench_c_stall(
    *,
    backend: str,
    device: torch.device,
    seeds: tuple[int, ...],
    num_envs: int,
    rollout_steps: int,
    ppo_steps: int,
    sac_steps: int,
    grid: tuple[int, int, float],
    sponge: tuple[int, float],
    warmup_steps: int,
    n_substeps: int,
    ramp_chunks: int,
    max_steps: int,
    max_phase_steps: int,
    val_phases: tuple[int, ...],
    test_phases: tuple[int, ...],
    sysid_steps: int,
    verbose: int,
) -> dict[str, Any]:
    nx, ny, chord = grid
    sp_w, sp_s = sponge
    surf_kw: dict[str, Any] = dict(
        backend=backend, nx=nx, ny=ny, chord=chord, airfoil_params=DEFAULT_STALL_PARAMS,
        reynolds=DEFAULT_STALL_REYNOLDS, u_inlet=DEFAULT_STALL_U_INLET,
        smagorinsky_cs=DEFAULT_STALL_SMAGORINSKY_CS, sponge_width=sp_w, sponge_strength=sp_s,
        use_curved_boundary=True, max_jet_speed_ratio=DEFAULT_MAX_JET_SPEED_RATIO,
        probe_layout="surface", obs_noise_std=0.0, history_len=1, include_prev_action=True,
        warmup_steps=warmup_steps, baseline_window=min(DEFAULT_STALL_BASELINE_WINDOW, warmup_steps),
        n_substeps=n_substeps, ramp_chunks=ramp_chunks, force_sample_stride=5,
        max_steps=max_steps, max_phase_steps=max_phase_steps,
    )
    eval_s = VectorizedAirfoilStallAFCEnv(
        num_envs=len(test_phases), randomize_phase=False, reset_phase_steps=0, **surf_kw
    )
    unc_val = evaluate_airfoil_phases(eval_s, None, device, phases=val_phases, n_steps=max_steps)
    unc_test = evaluate_airfoil_phases(eval_s, None, device, phases=test_phases, n_steps=max_steps)
    ol_pol = make_open_loop_sin_policy(0.65, eval_s)
    ol_test = evaluate_airfoil_phases(
        eval_s, ol_pol, device, phases=test_phases, n_steps=max_steps, unc_ref=unc_test
    )
    if verbose:
        print(
            f"\n=== Benchmark C: AoA=20 Stalled Airfoil Bouzidi DSJA (Held-Out {test_phases}) ===\n"
            f"  Uncontrolled: ret={unc_test['mean_return']:+.1f} L/D={unc_test['mean_ld']:.2f} | "
            f"Open-Loop F+=0.65: ret={ol_test['mean_return']:+.1f} L/D={ol_test['mean_ld']:.2f}"
        )

    # Pure-NumPy ERA/OKID-LQG (Surface) tuned on val_phases -> held-out test_phases.
    sysid_air = AirfoilStallAFCEnv(
        **dict(surf_kw, max_steps=max(max_steps, sysid_steps + 20)),
        randomize_phase=False,
    )
    lqg_a, lqg_meta = identify_and_tune_era_lqg(
        sysid_air,
        lambda c: evaluate_airfoil_phases(
            eval_s, c, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
        ),
        n_sysid_steps=sysid_steps, n_baseline_steps=min(100, sysid_steps // 2),
        orders=(6, 10, 14), r_weights=(0.1, 0.5, 2.0, 10.0), r_sensors=(0.5, 5.0),
    )
    ev_lqg = evaluate_airfoil_phases(
        eval_s, lqg_a, device, phases=test_phases, n_steps=max_steps, unc_ref=unc_test
    )
    ev_lqg["sysid_meta"] = lqg_meta
    sysid_air.close()

    vec_s = VectorizedAirfoilStallAFCEnv(
        num_envs=num_envs, randomize_phase=True,
        reset_phase_steps=min(120, max_phase_steps),
        return_privileged_state=True, **surf_kw,
    )
    gru_evals, sac_evals = [], []
    for s in seeds:
        gru_steps_c = max(ppo_steps, (ppo_steps * 3) // 2)
        out_g = train_ppo_v2(
            vec_s,
            PPOv2Config(
                policy="gru", hidden_size=64, rollout_steps=rollout_steps,
                total_timesteps=gru_steps_c, lr=5e-4, update_epochs=8, gae_lambda=0.96,
                ent_coef=0.002, aux_coef=0.25, aux_force_weight=3.0, aux_wake_weight=0.25,
                target_kl=0.05, init_log_std=0.0, normalize_returns=True, asymmetric=True,
                use_aux_physics=True, equivariant=False, eval_every_updates=5, seed=s,
            ),
            val_eval_fn=lambda ag, _st: evaluate_airfoil_phases(
                eval_s, ag, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
            ),
            verbose=verbose,
        )
        ev_g = evaluate_airfoil_phases(
            eval_s, out_g["agent"], device, phases=test_phases, n_steps=max_steps, unc_ref=unc_test
        )
        ev_g["env_steps_per_sec"] = out_g["env_steps_per_sec"]
        ev_g["train_wall_time_s"] = out_g["train_wall_time_s"]
        gru_evals.append(ev_g)

        out_sac = train_sac_batched(
            vec_s,
            SACConfig(
                total_timesteps=sac_steps, batch_size=min(256, max(16, sac_steps // 2)),
                learning_starts=min(1024, max(num_envs * 2, sac_steps // 8)),
                utd_ratio=0.5, hidden_size=256, asymmetric=True, equivariant=False,
                init_alpha=0.2, eval_every_steps=max(num_envs * 4, sac_steps // 6), seed=s,
            ),
            val_eval_fn=lambda ag, _st: evaluate_airfoil_phases(
                eval_s, ag, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_val
            ),
            verbose=verbose,
        )
        ev_sac = evaluate_airfoil_phases(
            eval_s, out_sac["agent"], device, phases=test_phases,
            n_steps=max_steps, unc_ref=unc_test,
        )
        ev_sac["env_steps_per_sec"] = out_sac["env_steps_per_sec"]
        ev_sac["train_wall_time_s"] = out_sac["train_wall_time_s"]
        sac_evals.append(ev_sac)

    vec_s.close()
    eval_s.close()
    res_c = {
        "val_phases": list(val_phases),
        "test_phases": list(test_phases),
        "uncontrolled": unc_test,
        "open_loop_best": ol_test,
        "era_lqg_surface": ev_lqg,
        "asym_gru_aux": aggregate_seed_evals(gru_evals, AIR_KEYS),
        "asym_sac": aggregate_seed_evals(sac_evals, AIR_KEYS),
    }
    if verbose:
        _print_bench_c_summary(res_c)
    return res_c


def _fmt_ms(rec: dict[str, Any], key: str) -> str:
    if f"{key}_mean" in rec:
        return f"{rec[f'{key}_mean']:+.2f}±{rec[f'{key}_std']:.2f}"
    return f"{rec.get(key, 0.0):+.2f}"


def _print_bench_a_summary(res: dict[str, Any]) -> None:
    print("\n--- Benchmark A Held-Out Summary (Re=100 Cylinder) ---")
    for name, key in (
        ("ERA-LQG (Surf)", "era_lqg_surface"),
        ("ERA-LQG (Wake)", "era_lqg_wake"),
        ("13D Hand CEM", "cem_13d"),
        ("Equiv Tanh-PPO", "equiv_tanh_ppo"),
        ("Equiv Batched SAC", "equiv_sac"),
    ):
        r = res[key]
        print(
            f"  {name:18s} | Ret {_fmt_ms(r, 'mean_return'):>13s} | "
            f"Cd {_fmt_ms(r, 'mean_drag_reduction_pct'):>12s}% | "
            f"Cl_rms {_fmt_ms(r, 'mean_cl_rms_reduction_pct'):>12s}% | "
            f"|a| {_fmt_ms(r, 'mean_act_rms'):>10s}"
        )


def _print_bench_b_summary(res: dict[str, Any]) -> None:
    print("\n--- Benchmark B Held-Out Summary (Re=800 LES Surface Cp POMDP) ---")
    wo = res["wake_oracle"]
    print(
        f"  {'Wake Oracle':18s} | Ret {_fmt_ms(wo, 'mean_return'):>13s} | "
        f"Cd {_fmt_ms(wo, 'mean_drag_reduction_pct'):>12s}% | "
        f"Cl_rms {_fmt_ms(wo, 'mean_cl_rms_reduction_pct'):>12s}%"
    )
    for tag in ("clean", "noisy"):
        reg = res[tag]
        print(f"  [{tag.upper()} sigma={reg['obs_noise_std']:g}]")
        for name, key in (
            ("ERA-LQG (Surf)", "era_lqg"),
            ("v0.6b GRU-PPO", "v06b_gru"),
            ("Asym Batched SAC", "asym_sac"),
            ("Asym GRU+Aux", "asym_gru_aux"),
        ):
            r = reg[key]
            print(
                f"    {name:16s} | Ret {_fmt_ms(r, 'mean_return'):>13s} | "
                f"Cd {_fmt_ms(r, 'mean_drag_reduction_pct'):>12s}% | "
                f"Cl_rms {_fmt_ms(r, 'mean_cl_rms_reduction_pct'):>12s}%"
            )
    pr = res["physics_recon"]
    print(
        f"  [GRU Force Recon] R^2(Cd)={pr['r2_cd']:.3f} (r={pr['corr_cd']:.3f}), "
        f"R^2(Cl)={pr['r2_cl']:.3f} (r={pr['corr_cl']:.3f})"
    )


def _print_bench_c_summary(res: dict[str, Any]) -> None:
    print("\n--- Benchmark C Held-Out Summary (AoA=20 Stalled Airfoil) ---")
    for name, key in (
        ("Uncontrolled", "uncontrolled"),
        ("ERA-LQG (Surf)", "era_lqg_surface"),
        ("Open-Loop F+=0.65", "open_loop_best"),
        ("Asym Batched SAC", "asym_sac"),
        ("Asym GRU+Aux", "asym_gru_aux"),
    ):
        r = res[key]
        print(
            f"  {name:18s} | Ret {_fmt_ms(r, 'mean_return'):>13s} | "
            f"Cl {_fmt_ms(r, 'mean_cl'):>10s} | Cd {_fmt_ms(r, 'mean_cd'):>10s} | "
            f"L/D {_fmt_ms(r, 'mean_ld'):>10s}"
        )


def run_benchmark_v08a(
    *,
    backend: str = "auto",
    seeds: tuple[int, ...] = (0, 1, 2),
    num_envs: int = 16,
    cyl_grid: tuple[int, int, float] = (320, 128, 20.0),
    cyl_sponge: tuple[int, float] = (32, 0.5),
    cyl_warmup: int = 8000,
    cyl_substeps: int = 100,
    cyl_ramp: int = 5,
    cyl_max_steps: int = 80,
    cyl_rollout: int = 40,
    re100_ppo_steps: int = 38400,
    re100_sac_steps: int = 32000,
    re800_ppo_steps: int = 51200,
    re800_sac_steps: int = 38400,
    re800_noise: float = 0.50,
    air_grid: tuple[int, int, float] = (DEFAULT_STALL_NX, DEFAULT_STALL_NY, DEFAULT_STALL_CHORD),
    air_sponge: tuple[int, float] = (DEFAULT_STALL_SPONGE_WIDTH, DEFAULT_STALL_SPONGE_STRENGTH),
    air_warmup: int = DEFAULT_STALL_WARMUP,
    air_substeps: int = DEFAULT_STALL_SUBSTEPS,
    air_ramp: int = DEFAULT_STALL_RAMP_CHUNKS,
    air_max_steps: int = DEFAULT_STALL_MAX_STEPS,
    air_max_phase: int = DEFAULT_STALL_MAX_PHASE,
    air_rollout: int = 80,
    air_ppo_steps: int = 51200,
    air_sac_steps: int = 38400,
    re100_val_phases: tuple[int, ...] = (0, 325, 650, 975),
    re100_test_phases: tuple[int, ...] = (162, 487, 812, 1137),
    re800_val_phases: tuple[int, ...] = (0, 260, 520, 780),
    re800_test_phases: tuple[int, ...] = (130, 390, 650, 910),
    air_val_phases: tuple[int, ...] = (0, 250, 500, 750),
    air_test_phases: tuple[int, ...] = (125, 375, 625, 875),
    cem_iters: int = 12,
    cem_pop: int = 18,
    sysid_steps: int = 360,
    out_dir: str | Path = "outputs/rl_v08a",
    fig_path: str | Path = "docs/assets/rl_v08a_benchmark.png",
    only: str = "all",
    verbose: int = 1,
) -> dict[str, Any]:
    """Run v0.8a held-out benchmarks (or subset via only=a|b|c|merge|all) and export PNG."""
    resolved = resolve_backend(backend)
    device = torch.device("cuda" if resolved == "cuda" and torch.cuda.is_available() else "cpu")
    t_all = time.perf_counter()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    def _run_or_load(tag: str, fn: Any) -> dict[str, Any]:
        p = out_p / f"bench_{tag}.json"
        if only in ("all", tag):
            data = fn()
            p.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return data
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {}

    bench_a = _run_or_load(
        "a",
        lambda: _run_bench_a_re100(
            backend=resolved, device=device, seeds=seeds, num_envs=num_envs,
            rollout_steps=cyl_rollout, ppo_steps=re100_ppo_steps, sac_steps=re100_sac_steps,
            grid=cyl_grid, sponge=cyl_sponge, warmup_steps=cyl_warmup, n_substeps=cyl_substeps,
            ramp_chunks=cyl_ramp, max_steps=cyl_max_steps,
            val_phases=re100_val_phases, test_phases=re100_test_phases,
            cem_iters=cem_iters, cem_pop=cem_pop, sysid_steps=sysid_steps, verbose=verbose,
        ),
    )
    bench_b = _run_or_load(
        "b",
        lambda: _run_bench_b_re800(
            backend=resolved, device=device, seeds=seeds, num_envs=num_envs,
            rollout_steps=cyl_rollout, ppo_steps=re800_ppo_steps, sac_steps=re800_sac_steps,
            grid=cyl_grid, sponge=cyl_sponge, warmup_steps=cyl_warmup, n_substeps=cyl_substeps,
            ramp_chunks=cyl_ramp, max_steps=cyl_max_steps,
            val_phases=re800_val_phases, test_phases=re800_test_phases,
            noise_std=re800_noise, sysid_steps=sysid_steps, verbose=verbose,
        ),
    )
    bench_c = _run_or_load(
        "c",
        lambda: _run_bench_c_stall(
            backend=resolved, device=device, seeds=seeds, num_envs=num_envs,
            rollout_steps=air_rollout, ppo_steps=air_ppo_steps, sac_steps=air_sac_steps,
            grid=air_grid, sponge=air_sponge, warmup_steps=air_warmup, n_substeps=air_substeps,
            ramp_chunks=air_ramp, max_steps=air_max_steps, max_phase_steps=air_max_phase,
            val_phases=air_val_phases, test_phases=air_test_phases,
            sysid_steps=sysid_steps, verbose=verbose,
        ),
    )

    summary = {
        "backend": resolved,
        "device": str(device),
        "seeds": list(seeds),
        "wall_seconds": float(time.perf_counter() - t_all),
        "bench_a_re100": bench_a,
        "bench_b_re800": bench_b,
        "bench_c_stall": bench_c,
    }
    json_path = out_p / "rl_v08a_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if bench_a and bench_b and bench_c:
        saved_fig = export_rl_v08a_figure(summary, fig_path)
        if verbose:
            print(f"\nSaved summary -> {json_path}\nSaved 4-panel figure -> {saved_fig}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="v0.8a Held-Out 3-Benchmark GPU Suite.")
    p.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--only", choices=("all", "a", "b", "c", "merge"), default="all")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/rl_v08a"))
    p.add_argument("--fig-path", type=Path, default=Path("docs/assets/rl_v08a_benchmark.png"))
    args = p.parse_args()
    run_benchmark_v08a(
        backend=args.backend,
        seeds=tuple(args.seeds),
        num_envs=args.num_envs,
        only=args.only,
        out_dir=args.out_dir,
        fig_path=args.fig_path,
        verbose=1,
    )


if __name__ == "__main__":
    main()
