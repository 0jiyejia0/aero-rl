"""v0.8b Cross-Re & Unsteady-Gust GPU-Native Domain Randomization Generalization Benchmark.

Trains and evaluates 3 policies using ONLY 12 wall-mounted surface Cp taps (h=1, blind to Re_b
and gust phase) on RR + Smagorinsky LES (Cs=0.14) + East Sponge + Bouzidi curved cylinder:
  1. Single-Re Specialist (Re=200 fixed): Asymmetric Equivariant Tanh GRU-PPO + Aux Physics
  2. GPU-Native DR Asym. Equiv. GRU-PPO + Aux (Re in [100, 600] + +-15% sine gust, B=16)
  3. GPU-Native DR Asym. Equiv. Batched SAC (same DR distribution, B=16)

Strict Held-Out Evaluation (unseen phases (175, 425, 675, 925)):
  - 7 test Reynolds numbers: in-distribution {100, 150, 200, 300, 500} + OOD {80, 800}
  - Unseen bipolar +-25% step gust impulse at Re=200
  - Hot-start 2D airfoil & 3D wing neighborhood Refill vs. legacy zero-init pressure spike
"""

from __future__ import annotations

import argparse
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

from _dr_viz import export_dr_v08b_figure  # noqa: E402
from _refill_bench import run_refill_pressure_spike_benchmark  # noqa: E402
from _rl_core.distributions import build_cylinder_reflection_op  # noqa: E402
from _rl_core.ppo_v2 import PPOv2Config, train_ppo_v2  # noqa: E402
from _rl_core.sac_batched import SACConfig, train_sac_batched  # noqa: E402
from _rl_v08a_eval import (  # noqa: E402
    _init_policy_state,
    _policy_step_batched,
    aggregate_seed_evals,
    evaluate_cylinder_phases,
)
from train_afc_batched import resolve_backend  # noqa: E402

from aero_rl import CollisionModel, CylinderAFCEnv, VectorizedCylinderAFCEnv  # noqa: E402

METRIC_KEYS = (
    "mean_return",
    "mean_drag_reduction_pct",
    "mean_cl_rms_reduction_pct",
    "mean_cd_controlled",
    "mean_cl_rms_controlled",
    "mean_act_rms",
)


def _make_vec_env(
    *,
    num_envs: int,
    backend: str,
    grid: tuple[int, int, float],
    sponge: tuple[int, float],
    reynolds: float,
    reynolds_range: tuple[float, float] | None,
    gust_amp: float,
    gust_period_steps: int,
    gust_type: str,
    warmup_steps: int,
    baseline_window: int,
    n_substeps: int,
    ramp_chunks: int,
    max_steps: int,
    max_phase_steps: int,
    reset_phase_steps: int,
    return_privileged_state: bool,
) -> VectorizedCylinderAFCEnv:
    nx, ny, diameter = grid
    return VectorizedCylinderAFCEnv(
        num_envs=num_envs,
        nx=nx,
        ny=ny,
        diameter=diameter,
        u_inlet=0.08,
        reynolds=reynolds,
        backend=backend,
        sponge_width=sponge[0],
        sponge_strength=sponge[1],
        smagorinsky_cs=0.14,
        probe_layout="surface",
        history_len=1,
        include_prev_action=True,
        warmup_steps=warmup_steps,
        baseline_window=baseline_window,
        n_substeps=n_substeps,
        ramp_chunks=ramp_chunks,
        force_sample_stride=max(1, min(5, n_substeps // ramp_chunks)),
        max_steps=max_steps,
        randomize_phase=True,
        max_phase_steps=max_phase_steps,
        reset_phase_steps=reset_phase_steps,
        use_curved_boundary=True,
        collision=CollisionModel.RR,
        return_privileged_state=return_privileged_state,
        reynolds_range=reynolds_range,
        gust_amp=gust_amp,
        gust_period_steps=gust_period_steps,
        gust_type=gust_type,  # type: ignore[arg-type]
    )


@torch.no_grad()
def _eval_vec_options(
    eval_vec: VectorizedCylinderAFCEnv,
    policy: Any,
    device: torch.device,
    *,
    reset_options: dict[str, Any],
    n_steps: int,
    unc_ref: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Evaluate a deterministic policy on fixed (reynolds, phase_steps, gust_phase) options."""
    n_envs = int(eval_vec.num_envs)
    obs, _ = eval_vec.reset_gpu(seed=0, options=reset_options)
    pol, state = _init_policy_state(policy, n_envs, device)
    ep_ret = np.zeros(n_envs, dtype=np.float64)
    cd_hist = np.zeros((n_steps, n_envs), dtype=np.float64)
    cl_hist = np.zeros((n_steps, n_envs), dtype=np.float64)
    cl_step_rms_hist = np.zeros((n_steps, n_envs), dtype=np.float64)
    act_sq = np.zeros(n_envs, dtype=np.float64)
    for step_idx in range(n_steps):
        state["t"] = step_idx
        acts = _policy_step_batched(pol, obs, state, device)
        obs, rew, _, _, info = eval_vec.step_gpu(acts)
        ep_ret += rew.detach().cpu().numpy().astype(np.float64)
        cd_hist[step_idx] = np.asarray(info["cd_mean"], dtype=np.float64)
        cl_hist[step_idx] = np.asarray(info["cl_mean"], dtype=np.float64)
        cl_step_rms_hist[step_idx] = np.asarray(info["cl_rms"], dtype=np.float64)
        act_sq += acts.detach().cpu().numpy().reshape(-1).astype(np.float64) ** 2

    half = max(1, n_steps // 2)
    cd_mean = float(np.mean(cd_hist))
    # Match v0.8a evaluate_cylinder_phases: episode shedding lift RMS is std(cl_mean[half:]).
    cl_rms = float(np.mean(np.std(cl_hist[half:], axis=0)))
    cl_rms_step = float(np.mean(cl_step_rms_hist))
    if unc_ref is None:
        return {
            "mean_return": float(np.mean(ep_ret)),
            "mean_cd_controlled": cd_mean,
            "mean_cl_rms_controlled": cl_rms,
            "mean_cl_rms_step_controlled": cl_rms_step,
            "mean_drag_reduction_pct": 0.0,
            "mean_cl_rms_reduction_pct": 0.0,
            "mean_act_rms": 0.0,
        }
    u_cd = max(float(unc_ref["mean_cd_controlled"]), 1e-12)
    u_cl = max(float(unc_ref["mean_cl_rms_controlled"]), 1e-12)
    return {
        "mean_return": float(np.mean(ep_ret)),
        "mean_cd_controlled": cd_mean,
        "mean_cl_rms_controlled": cl_rms,
        "mean_cl_rms_step_controlled": cl_rms_step,
        "mean_drag_reduction_pct": 100.0 * (u_cd - cd_mean) / u_cd,
        "mean_cl_rms_reduction_pct": 100.0 * (u_cl - cl_rms) / u_cl,
        "mean_act_rms": float(np.mean(np.sqrt(act_sq / max(1, n_steps)))),
    }


@torch.no_grad()
def _trace_single_gust_episode(
    env: CylinderAFCEnv,
    policy: Any,
    device: torch.device,
    *,
    phase_step: int,
    n_steps: int,
) -> tuple[list[float], list[float], list[float]]:
    """Record step-by-step (u_inlet/u0, Cd(t), Cl(t)) on a single unseen step-gust episode."""
    obs_np, _ = env.reset(seed=0, options={"phase_steps": phase_step, "gust_phase": 0.0})
    pol, state = _init_policy_state(policy, 1, device)
    u0 = float(env._u_inlet)
    u_ratios: list[float] = []
    cd_trace: list[float] = []
    cl_trace: list[float] = []
    for step_idx in range(n_steps):
        state["t"] = step_idx
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        act = float(_policy_step_batched(pol, obs_t, state, device).item())
        obs_np, _, term, trunc, info = env.step(np.array([act], dtype=np.float32))
        u_ratios.append(float(info["u_inlet"]) / u0)
        cd_trace.append(float(info["cd_mean"]))
        cl_trace.append(float(info["cl_mean"]))
        if term or trunc:
            break
    return u_ratios, cd_trace, cl_trace


def run_benchmark_dr_v08b(
    *,
    backend: str = "auto",
    seeds: tuple[int, ...] = (0, 1, 2),
    num_envs: int = 16,
    grid: tuple[int, int, float] = (320, 128, 20.0),
    sponge: tuple[int, float] = (32, 0.5),
    reynolds_range: tuple[float, float] = (100.0, 600.0),
    test_reynolds: tuple[float, ...] = (80.0, 100.0, 150.0, 200.0, 300.0, 500.0, 800.0),
    gust_amp_train: float = 0.12,
    gust_period_train: int = 40,
    gust_amp_eval: float = 0.25,
    warmup_steps: int = 5000,
    baseline_window: int = 1500,
    n_substeps: int = 80,
    ramp_chunks: int = 4,
    max_steps: int = 80,
    rollout_steps: int = 80,
    max_phase_steps: int = 1000,
    reset_phase_steps: int = 400,
    total_timesteps: int = 64000,
    sac_timesteps: int | None = 38400,
    val_phases: tuple[int, ...] = (100, 350, 600, 850),
    test_phases: tuple[int, ...] = (175, 425, 675, 925),
    out_dir: Path = Path("outputs/benchmark_dr_v08b"),
    fig_path: Path = Path("docs/assets/dr_generalization_v08b.png"),
    smoke: bool = False,
    verbose: int = 1,
) -> dict[str, Any]:
    """Run the full v0.8b GPU-Native DR generalization + gust + Refill benchmark suite."""
    t_start = time.perf_counter()
    resolved = resolve_backend(backend)
    device = torch.device("cuda" if resolved == "cuda" and torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_val = len(val_phases)
    n_test = len(test_phases)
    val_res = tuple(
        float(v)
        for v in np.geomspace(reynolds_range[0] * 1.15, reynolds_range[1] * 0.92, n_val)
    )

    env_kw = dict(
        backend=resolved, grid=grid, sponge=sponge,
        warmup_steps=warmup_steps, baseline_window=baseline_window,
        n_substeps=n_substeps, ramp_chunks=ramp_chunks, max_steps=max_steps,
        max_phase_steps=max_phase_steps, reset_phase_steps=reset_phase_steps,
    )

    # --- 1. Build Training & Validation Environments ---
    spec_train = _make_vec_env(
        num_envs=num_envs, reynolds=200.0, reynolds_range=None,
        gust_amp=0.0, gust_period_steps=gust_period_train, gust_type="sine",
        return_privileged_state=True, **env_kw,
    )
    spec_val = _make_vec_env(
        num_envs=n_val, reynolds=200.0, reynolds_range=None,
        gust_amp=0.0, gust_period_steps=gust_period_train, gust_type="sine",
        return_privileged_state=False, **env_kw,
    )
    dr_train = _make_vec_env(
        num_envs=num_envs, reynolds=200.0, reynolds_range=reynolds_range,
        gust_amp=gust_amp_train, gust_period_steps=gust_period_train, gust_type="sine",
        return_privileged_state=True, **env_kw,
    )
    dr_val = _make_vec_env(
        num_envs=n_val, reynolds=200.0, reynolds_range=reynolds_range,
        gust_amp=0.10, gust_period_steps=gust_period_train, gust_type="sine",
        return_privileged_state=False, **env_kw,
    )

    refl_op = build_cylinder_reflection_op(
        dr_train.probes, grid[1], history_len=1, include_prev_action=True
    )
    unc_spec_val = evaluate_cylinder_phases(
        spec_val, None, device, phases=val_phases, n_steps=max_steps
    )
    dr_val_opts = {
        "reynolds": np.array(val_res, dtype=np.float64),
        "phase_steps": np.array(val_phases, dtype=np.int64),
        "gust_phase": np.linspace(0.0, 1.5 * np.pi, n_val, dtype=np.float64),
    }
    unc_dr_val = _eval_vec_options(
        dr_val, None, device, reset_options=dr_val_opts, n_steps=max_steps
    )

    def _val_spec(agent: Any, _step: int) -> dict[str, Any]:
        return evaluate_cylinder_phases(
            spec_val, agent, device, phases=val_phases, n_steps=max_steps, unc_ref=unc_spec_val
        )

    def _val_dr(agent: Any, _step: int) -> dict[str, Any]:
        return _eval_vec_options(
            dr_val, agent, device, reset_options=dr_val_opts, n_steps=max_steps, unc_ref=unc_dr_val
        )

    # --- 2. Train All 3 Method Families Across Seeds ---
    ppo_base = dict(
        policy="gru", dist_type="tanh_normal", hidden_size=64,
        rollout_steps=rollout_steps, total_timesteps=total_timesteps,
        lr=3e-4, update_epochs=6, num_minibatches=min(4, num_envs),
        ent_coef=0.005, aux_coef=0.25, aux_force_weight=3.0, aux_wake_weight=0.25,
        target_kl=0.05, normalize_returns=True, asymmetric=True,
        use_aux_physics=True, equivariant=True, eval_every_updates=5,
    )
    eff_sac_steps = total_timesteps if sac_timesteps is None else int(sac_timesteps)
    sac_base = dict(
        total_timesteps=eff_sac_steps,
        buffer_size=max(2048, eff_sac_steps),
        batch_size=min(256, max(16, num_envs * 4)),
        learning_starts=min(1024, max(num_envs * 2, eff_sac_steps // 8)),
        utd_ratio=0.5, hidden_size=256, asymmetric=True, equivariant=True,
        eval_every_steps=max(num_envs * 2, eff_sac_steps // 6),
    )

    trained: dict[str, list[Any]] = {"specialist_re200": [], "dr_gru_ppo": [], "dr_sac": []}
    throughput: dict[str, list[float]] = {"specialist_re200": [], "dr_gru_ppo": [], "dr_sac": []}
    wall_times: dict[str, list[float]] = {"specialist_re200": [], "dr_gru_ppo": [], "dr_sac": []}

    for s in seeds:
        if verbose:
            print(f"[v0.8b] Seed {s}: training Specialist (Re=200) GRU-PPO + Aux...")
        r_spec = train_ppo_v2(
            spec_train, PPOv2Config(**ppo_base, seed=s),
            reflection_op=refl_op, val_eval_fn=_val_spec, verbose=verbose,
        )
        trained["specialist_re200"].append(r_spec["agent"])
        throughput["specialist_re200"].append(float(r_spec["env_steps_per_sec"]))
        wall_times["specialist_re200"].append(float(r_spec["train_wall_time_s"]))

        if verbose:
            print(f"[v0.8b] Seed {s}: training GPU-Native DR GRU-PPO + Aux...")
        r_dr_ppo = train_ppo_v2(
            dr_train, PPOv2Config(**ppo_base, seed=s),
            reflection_op=refl_op, val_eval_fn=_val_dr, verbose=verbose,
        )
        trained["dr_gru_ppo"].append(r_dr_ppo["agent"])
        throughput["dr_gru_ppo"].append(float(r_dr_ppo["env_steps_per_sec"]))
        wall_times["dr_gru_ppo"].append(float(r_dr_ppo["train_wall_time_s"]))

        if verbose:
            print(f"[v0.8b] Seed {s}: training GPU-Native DR Batched SAC...")
        r_dr_sac = train_sac_batched(
            dr_train, SACConfig(**sac_base, seed=s),
            reflection_op=refl_op, val_eval_fn=_val_dr, verbose=verbose,
        )
        trained["dr_sac"].append(r_dr_sac["agent"])
        throughput["dr_sac"].append(float(r_dr_sac["env_steps_per_sec"]))
        wall_times["dr_sac"].append(float(r_dr_sac["train_wall_time_s"]))

    # --- 3. Strict Held-Out 7-Re Generalization Sweep ---
    re_results: dict[str, dict[str, Any]] = {
        "specialist_re200": {}, "dr_gru_ppo": {}, "dr_sac": {}
    }
    unc_by_re: dict[str, dict[str, float]] = {}
    for re_val in test_reynolds:
        re_key = str(int(re_val))
        eval_re_env = _make_vec_env(
            num_envs=n_test, reynolds=re_val, reynolds_range=None,
            gust_amp=0.0, gust_period_steps=gust_period_train, gust_type="sine",
            return_privileged_state=False, **env_kw,
        )
        unc_m = evaluate_cylinder_phases(
            eval_re_env, None, device, phases=test_phases, n_steps=max_steps
        )
        unc_by_re[re_key] = unc_m
        for mkey in ("specialist_re200", "dr_gru_ppo", "dr_sac"):
            seed_rows = [
                evaluate_cylinder_phases(
                    eval_re_env, ag, device, phases=test_phases, n_steps=max_steps, unc_ref=unc_m
                )
                for ag in trained[mkey]
            ]
            re_results[mkey][re_key] = aggregate_seed_evals(seed_rows, METRIC_KEYS)
        if verbose:
            g_dr = re_results["dr_gru_ppo"][re_key]["mean_drag_reduction_pct_mean"]
            s_dr = re_results["specialist_re200"][re_key]["mean_drag_reduction_pct_mean"]
            q_dr = re_results["dr_sac"][re_key]["mean_drag_reduction_pct_mean"]
            print(
                f"  Held-Out Re={re_key:>3s} | Spec={s_dr:+5.2f}% | "
                f"DR GRU={g_dr:+5.2f}% | DR SAC={q_dr:+5.2f}%"
            )

    # --- 4. Strict Held-Out Unseen +-25% Bipolar Step Gust Impulse ---
    gust_vec = _make_vec_env(
        num_envs=n_test, reynolds=200.0, reynolds_range=None,
        gust_amp=gust_amp_eval, gust_period_steps=max_steps, gust_type="step",
        return_privileged_state=False, **env_kw,
    )
    gust_opts = {
        "phase_steps": np.array(test_phases, dtype=np.int64),
        "gust_phase": np.zeros(n_test, dtype=np.float64),
    }
    unc_gust = _eval_vec_options(
        gust_vec, None, device, reset_options=gust_opts, n_steps=max_steps
    )
    gust_methods: dict[str, Any] = {}
    for mkey in ("specialist_re200", "dr_gru_ppo", "dr_sac"):
        seed_rows = [
            _eval_vec_options(
                gust_vec, ag, device, reset_options=gust_opts, n_steps=max_steps, unc_ref=unc_gust
            )
            for ag in trained[mkey]
        ]
        gust_methods[mkey] = aggregate_seed_evals(seed_rows, METRIC_KEYS)

    # Single-episode step-by-step gust trace via CylinderAFCEnv (seed 0, Held-Out phase 0).
    single_gust_env = CylinderAFCEnv(
        nx=grid[0], ny=grid[1], diameter=grid[2], u_inlet=0.08, reynolds=200.0,
        backend=resolved, sponge_width=sponge[0], sponge_strength=sponge[1],
        smagorinsky_cs=0.14, probe_layout="surface", history_len=1,
        include_prev_action=True, warmup_steps=warmup_steps, baseline_window=baseline_window,
        n_substeps=n_substeps, ramp_chunks=ramp_chunks,
        force_sample_stride=max(1, min(5, n_substeps // ramp_chunks)),
        max_steps=max_steps, max_phase_steps=max_phase_steps,
        use_curved_boundary=True, collision=CollisionModel.RR,
        gust_amp=gust_amp_eval, gust_period_steps=max_steps, gust_type="step",
    )
    u_trace, cd_unc_t, cl_unc_t = _trace_single_gust_episode(
        single_gust_env, None, device, phase_step=test_phases[0], n_steps=max_steps
    )
    cd_traces: dict[str, list[float]] = {"uncontrolled": cd_unc_t}
    cl_traces: dict[str, list[float]] = {"uncontrolled": cl_unc_t}
    for mkey in ("specialist_re200", "dr_gru_ppo", "dr_sac"):
        _, cd_t, cl_t = _trace_single_gust_episode(
            single_gust_env, trained[mkey][0], device, phase_step=test_phases[0], n_steps=max_steps
        )
        cd_traces[mkey] = cd_t
        cl_traces[mkey] = cl_t

    # --- 5. Hot-Start Neighborhood Refill vs. Legacy Zero-Init Benchmark ---
    refill_res = run_refill_pressure_spike_benchmark(backend=resolved, smoke=smoke)

    summary: dict[str, Any] = {
        "config": {
            "backend": resolved,
            "seeds": list(seeds),
            "num_envs": num_envs,
            "grid": list(grid),
            "reynolds_range": list(reynolds_range),
            "test_reynolds": list(test_reynolds),
            "gust_amp_train": gust_amp_train,
            "gust_amp_eval": gust_amp_eval,
            "total_timesteps": total_timesteps,
            "val_phases": list(val_phases),
            "test_phases": list(test_phases),
            "total_wall_time_s": float(time.perf_counter() - t_start),
        },
        "training_throughput": {
            k: {
                "env_steps_per_sec_mean": float(np.mean(throughput[k])),
                "env_steps_per_sec_std": float(np.std(throughput[k])),
                "train_wall_time_s_mean": float(np.mean(wall_times[k])),
            }
            for k in ("specialist_re200", "dr_gru_ppo", "dr_sac")
        },
        "re_sweep": {
            "reynolds_list": list(test_reynolds),
            "uncontrolled": unc_by_re,
            "methods": re_results,
        },
        "gust_eval": {
            "uncontrolled": unc_gust,
            "methods": gust_methods,
            "trace": {"u_inlet_ratio": u_trace, "cd": cd_traces, "cl": cl_traces},
        },
        "refill_bench": refill_res,
    }
    json_path = out_dir / "dr_v08b_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    export_dr_v08b_figure(summary, fig_path)
    if verbose:
        print(f"[v0.8b] Saved summary -> {json_path}")
        print(f"[v0.8b] Saved figure  -> {fig_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.8b GPU-Native DR & Refill Benchmark")
    parser.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--total-timesteps", type=int, default=64000)
    parser.add_argument("--sac-timesteps", type=int, default=38400)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/benchmark_dr_v08b"))
    parser.add_argument(
        "--fig-path", type=Path, default=Path("docs/assets/dr_generalization_v08b.png")
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        run_benchmark_dr_v08b(
            backend="cpu", seeds=(0,), num_envs=2, grid=(64, 32, 8.0), sponge=(6, 0.4),
            test_reynolds=(80.0, 200.0, 500.0), warmup_steps=16, baseline_window=8,
            n_substeps=8, ramp_chunks=2, max_steps=4, rollout_steps=4,
            max_phase_steps=4, reset_phase_steps=2, total_timesteps=8, sac_timesteps=8,
            val_phases=(0,), test_phases=(2,),
            out_dir=args.out_dir, fig_path=args.fig_path, smoke=True, verbose=1,
        )
        return

    run_benchmark_dr_v08b(
        backend=args.backend, seeds=tuple(args.seeds), num_envs=args.num_envs,
        total_timesteps=args.total_timesteps, sac_timesteps=args.sac_timesteps,
        out_dir=args.out_dir, fig_path=args.fig_path,
    )


if __name__ == "__main__":
    main()
