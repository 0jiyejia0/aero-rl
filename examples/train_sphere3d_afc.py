"""3D Sphere Four-Nozzle AFC Deep RL Trainer using generalized multi-dim examples/_rl_core/.

Demonstrates that the unified GPU-native RL core (`train_sac_batched` / `train_ppo_v2` with
exact multi-dim y-mirror ReflectionOp `(a_y, a_z) -> (-a_y, +a_z)`, auto `target_entropy = -2`,
and PPO Value Clipping) scales directly from 2D (`act_dim=1`) to 3D (`act_dim=2`) closed-loop
hairpin-vortex suppression on `Sphere3DAFCEnv`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from aero_rl import Sphere3DAFCEnv, available_backends

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from _rl_core.distributions import build_sphere3d_y_reflection_op  # noqa: E402
from _rl_core.models import AsymmetricActorCriticGRU  # noqa: E402
from _rl_core.ppo_v2 import PPOv2Config, train_ppo_v2  # noqa: E402
from _rl_core.sac_batched import SACConfig, train_sac_batched  # noqa: E402

AlgoKind = Literal["sac", "ppo"]


def _resolve_backend(requested: str) -> str:
    avail = available_backends()
    if requested == "auto":
        return "cuda" if "cuda" in avail else "cpu"
    if requested not in avail:
        raise ValueError(f"Requested backend {requested!r} not in available {avail}.")
    return requested


class SingleEnvGPUAdapter:
    """Thin `num_envs=1` GPU-tensor adapter with SAME_STEP auto-reset for 3D single-instance env."""

    def __init__(self, env: Sphere3DAFCEnv, device: torch.device) -> None:
        self.env = env
        self.device = device
        self.num_envs = 1
        self.single_action_space = env.action_space
        self.single_observation_space = env.observation_space

    def _to_tensor(self, obs: NDArray[np.float32]) -> torch.Tensor:
        return torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

    def reset_gpu(self, *, seed: int | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        obs, _ = self.env.reset(seed=seed)
        return self._to_tensor(obs), {}

    def step_gpu(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        act_np = action[0].detach().cpu().numpy().astype(np.float32)
        obs, rew, term, trunc, _ = self.env.step(act_np)
        info: dict[str, Any] = {}
        if term or trunc:
            info["final_obs_gpu"] = self._to_tensor(obs)
            obs, _ = self.env.reset()
        return (
            self._to_tensor(obs),
            torch.tensor([float(rew)], dtype=torch.float32, device=self.device),
            torch.tensor([bool(term)], dtype=torch.bool, device=self.device),
            torch.tensor([bool(trunc)], dtype=torch.bool, device=self.device),
            info,
        )


def evaluate_sphere3d_policy(
    env: Sphere3DAFCEnv,
    agent: Any | None,
    device: torch.device,
    *,
    phases: tuple[int, ...],
    eval_steps: int,
) -> dict[str, Any]:
    """Deterministic multi-phase evaluation of a 2D-action policy (or uncontrolled if None)."""
    per_phase: list[dict[str, float]] = []
    for ph in phases:
        obs, _ = env.reset(seed=0, options={"phase_steps": int(ph)})
        hidden = (
            agent.initial_hidden(1, device)
            if isinstance(agent, AsymmetricActorCriticGRU)
            else None
        )
        total_r = 0.0
        cds, cls_a, css_a, acts = [], [], [], []
        for _ in range(eval_steps):
            if agent is None:
                act = np.zeros(2, dtype=np.float32)
            elif isinstance(agent, AsymmetricActorCriticGRU):
                assert hidden is not None
                act_raw, hidden = agent.act_deterministic_step(obs, hidden, device)
                act = np.asarray(act_raw, dtype=np.float32).reshape(2)
            else:
                act_raw = agent.act_deterministic(obs, device)
                act = np.asarray(act_raw, dtype=np.float32).reshape(2)
            obs, rew, term, trunc, info = env.step(act)
            total_r += float(rew)
            cds.append(float(info["cd_mean"]))
            cls_a.append(float(info["cl_mean"]))
            css_a.append(float(info["cs_mean"]))
            acts.append(act.copy())
            if term or trunc:
                break
        half = max(1, len(cds) // 2)
        cl_l = np.asarray(cls_a[half:], dtype=np.float64)
        cs_l = np.asarray(css_a[half:], dtype=np.float64)
        act_arr = np.asarray(acts[half:], dtype=np.float64)
        per_phase.append({
            "phase_steps": float(ph),
            "total_reward": float(total_r),
            "cd_late": float(np.mean(cds[half:])),
            "transverse_mean_late": float(np.mean(np.hypot(cl_l, cs_l))),
            "transverse_rms_late": float(np.hypot(np.std(cl_l), np.std(cs_l))),
            "act_rms_late": float(np.sqrt(np.mean(np.sum(act_arr * act_arr, axis=1)))),
        })

    return {
        "mean_return": float(np.mean([p["total_reward"] for p in per_phase])),
        "cd_late": float(np.mean([p["cd_late"] for p in per_phase])),
        "transverse_mean_late": float(np.mean([p["transverse_mean_late"] for p in per_phase])),
        "transverse_rms_late": float(np.mean([p["transverse_rms_late"] for p in per_phase])),
        "act_rms_late": float(np.mean([p["act_rms_late"] for p in per_phase])),
        "per_phase": per_phase,
    }


def run_train_sphere3d_afc(
    *,
    algo: AlgoKind = "sac",
    ppo_policy: Literal["mlp", "gru"] = "mlp",
    backend: str = "auto",
    seed: int = 42,
    equivariant: bool = True,
    total_timesteps: int = 2400,
    hidden_size: int = 128,
    utd_ratio: float = 2.0,
    batch_size: int = 64,
    learning_starts: int = 120,
    rollout_steps: int = 60,
    eval_every_steps: int = 600,
    grid: tuple[int, int, int, float] = (144, 64, 64, 16.0),
    reynolds: float = 500.0,
    smagorinsky_cs: float = 0.18,
    sponge: tuple[int, float] = (24, 0.5),
    history_len: int = 2,
    warmup_steps: int = 6000,
    n_substeps: int = 100,
    ramp_chunks: int = 5,
    max_steps: int = 60,
    max_phase_steps: int = 1200,
    eval_phases: tuple[int, ...] = (0, 500, 1000),
    out_dir: str | Path = "outputs/sphere3d_rl",
    verbose: int = 1,
) -> dict[str, Any]:
    """Train a 2D-action deep RL controller on 3D Sphere3DAFCEnv via examples/_rl_core/."""
    resolved = _resolve_backend(backend)
    device = torch.device("cuda" if (resolved == "cuda" and torch.cuda.is_available()) else "cpu")
    nx, ny, nz, diameter = grid
    sponge_width, sponge_strength = sponge
    t0 = time.perf_counter()

    env_kw: dict[str, Any] = dict(
        nx=nx, ny=ny, nz=nz, diameter=diameter, u_inlet=0.08, reynolds=reynolds,
        backend=resolved, sponge_width=sponge_width, sponge_strength=sponge_strength,
        smagorinsky_cs=smagorinsky_cs, obs_mode="probes", history_len=history_len,
        include_prev_action=True, warmup_steps=warmup_steps,
        baseline_window=min(2000, warmup_steps), n_substeps=n_substeps,
        ramp_chunks=ramp_chunks, force_sample_stride=5, max_steps=max_steps,
    )
    train_env = Sphere3DAFCEnv(
        randomize_phase=(max_phase_steps > 0), max_phase_steps=max_phase_steps, **env_kw
    )
    eval_env = Sphere3DAFCEnv(randomize_phase=False, max_phase_steps=0, **env_kw)

    refl = (
        build_sphere3d_y_reflection_op(
            train_env.probes, ny=ny, history_len=history_len, include_prev_action=True
        )
        if equivariant
        else None
    )
    unc_eval = evaluate_sphere3d_policy(
        eval_env, None, device, phases=eval_phases, eval_steps=max_steps
    )
    if verbose:
        print(
            f"[Sphere3D RL | {algo.upper()} backend={resolved} device={device.type}] "
            f"grid={nx}x{ny}x{nz} D={diameter:g} Re={reynolds:g} "
            f"obs_dim={train_env.observation_space.shape[0]} act_dim=2 equiv={equivariant}"
        )
        print(
            f"  Uncontrolled ({len(eval_phases)} phases): ret={unc_eval['mean_return']:+.3f}, "
            f"Cd={unc_eval['cd_late']:.4f}, |C_perp|={unc_eval['transverse_mean_late']:.4f}, "
            f"C_perp_rms={unc_eval['transverse_rms_late']:.4f}"
        )

    adapter = SingleEnvGPUAdapter(train_env, device)

    def _val_eval(agent: Any, _step: int) -> dict[str, Any]:
        return evaluate_sphere3d_policy(
            eval_env, agent, device, phases=(eval_phases[0],), eval_steps=max_steps
        )

    if algo == "sac":
        cfg = SACConfig(
            total_timesteps=total_timesteps,
            buffer_size=max(20_000, total_timesteps * 2),
            batch_size=batch_size,
            learning_starts=learning_starts,
            utd_ratio=utd_ratio,
            hidden_size=hidden_size,
            target_entropy=None,  # Auto-resolves to -float(act_dim) = -2.0.
            equivariant=equivariant,
            eval_every_steps=eval_every_steps,
            seed=seed,
        )
        res = train_sac_batched(
            adapter, cfg, reflection_op=refl, val_eval_fn=_val_eval, verbose=verbose
        )
    else:
        eval_upd = max(1, eval_every_steps // max(1, rollout_steps))
        cfg_ppo = PPOv2Config(
            policy=ppo_policy,
            hidden_size=hidden_size,
            rollout_steps=rollout_steps,
            total_timesteps=total_timesteps,
            update_epochs=6,
            num_minibatches=2,
            clip_vloss=True,
            equivariant=equivariant,
            eval_every_updates=eval_upd,
            seed=seed,
        )
        res = train_ppo_v2(
            adapter, cfg_ppo, reflection_op=refl, val_eval_fn=_val_eval, verbose=verbose
        )

    ctl_eval = evaluate_sphere3d_policy(
        eval_env, res["agent"], device, phases=eval_phases, eval_steps=max_steps
    )
    cd_red = 100.0 * (unc_eval["cd_late"] - ctl_eval["cd_late"]) / max(unc_eval["cd_late"], 1e-12)
    ft_red = (
        100.0
        * (unc_eval["transverse_mean_late"] - ctl_eval["transverse_mean_late"])
        / max(unc_eval["transverse_mean_late"], 1e-12)
    )
    rms_red = (
        100.0
        * (unc_eval["transverse_rms_late"] - ctl_eval["transverse_rms_late"])
        / max(unc_eval["transverse_rms_late"], 1e-12)
    )
    wall_s = time.perf_counter() - t0
    if verbose:
        print(
            f"  Trained {algo.upper()} ({len(eval_phases)} phases): "
            f"ret={ctl_eval['mean_return']:+.3f} (unc {unc_eval['mean_return']:+.3f}), "
            f"Cd={ctl_eval['cd_late']:.4f} ({cd_red:+.2f}%), "
            f"|C_perp|={ctl_eval['transverse_mean_late']:.4f} ({ft_red:+.2f}%), "
            f"C_perp_rms={ctl_eval['transverse_rms_late']:.4f} ({rms_red:+.2f}%), "
            f"|a|_rms={ctl_eval['act_rms_late']:.3f}, "
            f"train={res['train_wall_time_s']:.1f}s ({res['env_steps_per_sec']:.1f} sps), "
            f"total={wall_s:.1f}s"
        )
        for u_p, c_p in zip(unc_eval["per_phase"], ctl_eval["per_phase"], strict=True):
            f_p = (
                100.0
                * (u_p["transverse_mean_late"] - c_p["transverse_mean_late"])
                / max(u_p["transverse_mean_late"], 1e-12)
            )
            r_p = (
                100.0
                * (u_p["transverse_rms_late"] - c_p["transverse_rms_late"])
                / max(u_p["transverse_rms_late"], 1e-12)
            )
            print(
                f"    Phase +{int(u_p['phase_steps']):4d}: "
                f"ret {u_p['total_reward']:+.2f} -> {c_p['total_reward']:+.2f}, "
                f"|C_perp| ({f_p:+.2f}%), C_perp_rms ({r_p:+.2f}%)"
            )

    summary = {
        "algo": algo,
        "ppo_policy": ppo_policy if algo == "ppo" else None,
        "backend": resolved,
        "device": device.type,
        "seed": int(seed),
        "equivariant": bool(equivariant),
        "act_dim": 2,
        "obs_dim": int(train_env.observation_space.shape[0]),
        "total_timesteps": int(res["total_timesteps"]),
        "train_wall_time_s": float(res["train_wall_time_s"]),
        "total_wall_time_s": float(wall_s),
        "env_steps_per_sec": float(res["env_steps_per_sec"]),
        "uncontrolled": unc_eval,
        "controlled": ctl_eval,
        "drag_reduction_pct": float(cd_red),
        "transverse_mean_reduction_pct": float(ft_red),
        "transverse_rms_reduction_pct": float(rms_red),
        "val_curve": [
            {"timesteps": int(v["timesteps"]), "mean_return": float(v["mean_return"])}
            for v in res["val_curve"]
        ],
    }
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / f"sphere3d_{algo}_seed{seed}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Sphere AFC Deep RL (multi-dim _rl_core)")
    parser.add_argument("--algo", default="sac", choices=("sac", "ppo"))
    parser.add_argument("--ppo-policy", default="mlp", choices=("mlp", "gru"))
    parser.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-equivariant", action="store_true")
    parser.add_argument("--total-timesteps", type=int, default=2400)
    parser.add_argument("--utd-ratio", type=float, default=2.0)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/sphere3d_rl"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        run_train_sphere3d_afc(
            algo=args.algo, ppo_policy=args.ppo_policy, backend=args.backend, seed=args.seed,
            equivariant=not args.no_equivariant, total_timesteps=8, hidden_size=16,
            utd_ratio=1.0, batch_size=4, learning_starts=4, rollout_steps=4, eval_every_steps=4,
            grid=(48, 24, 24, 6.0), reynolds=40.0, smagorinsky_cs=0.14, sponge=(6, 0.4),
            history_len=2, warmup_steps=15, n_substeps=8, ramp_chunks=2, max_steps=4,
            max_phase_steps=4, eval_phases=(0, 4), out_dir=args.out_dir, verbose=1,
        )
    else:
        run_train_sphere3d_afc(
            algo=args.algo, ppo_policy=args.ppo_policy, backend=args.backend, seed=args.seed,
            equivariant=not args.no_equivariant, total_timesteps=args.total_timesteps,
            utd_ratio=args.utd_ratio, out_dir=args.out_dir, verbose=1,
        )


if __name__ == "__main__":
    main()
