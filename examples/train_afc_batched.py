"""CleanRL-style GPU-Native Batched PPO for VectorizedCylinderAFCEnv (pure PyTorch, zero SB3).

Keeps observations (via 4D batched DLPack probes), rollout buffers, GAE, and Actor-Critic MLP
entirely in GPU VRAM with zero full-field PCIe copies, then evaluates on the standard 4-phase
single-environment CylinderAFCEnv protocol for direct comparison with v0.3d SB3 benchmarks.

Requires optional PyTorch dependency: `pip install -e ".[rl]"` (or install PyTorch directly).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import (
    CylinderAFCEnv,
    VectorizedCylinderAFCEnv,
    available_backends,
)

try:
    import torch
    from torch import nn
    from torch.distributions import Normal
except ImportError as exc:
    raise ImportError(
        "examples/train_afc_batched.py requires PyTorch. "
        'Install with: pip install -e ".[rl]" (or install torch directly).'
    ) from exc


def resolve_backend(requested: str) -> str:
    avail = available_backends()
    if requested == "auto":
        return "cuda" if "cuda" in avail else "cpu"
    if requested not in avail:
        raise ValueError(f"Requested backend {requested!r} not in available {avail}.")
    return requested


def _layer_init(layer: nn.Linear, std: float = float(np.sqrt(2.0)), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCriticMLP(nn.Module):
    """128x128 Tanh Actor-Critic MLP matching SB3 MlpPolicy capacity for fair comparison."""

    def __init__(self, obs_dim: int, hidden: int = 128, init_log_std: float = 0.0) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, 1), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, 1), float(init_log_std)))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(x)
        logstd = torch.clamp(self.actor_logstd, -4.0, 1.0).expand_as(mean)
        dist = Normal(mean, torch.exp(logstd))
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(x).squeeze(-1)
        return action, log_prob, entropy, value

    @torch.no_grad()
    def act_deterministic(self, obs_np: NDArray[np.float32], device: torch.device) -> float:
        t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        mean = self.actor_mean(t)
        return float(torch.clamp(mean, -1.0, 1.0).item())


def _rollout_single_env(
    env: CylinderAFCEnv,
    predict_fn: Callable[[NDArray[np.float32]], float] | None,
    *,
    n_steps: int,
    phase_steps: int,
) -> dict[str, Any]:
    """Deterministic single-env evaluation matching v0.3d train_afc.rollout_controller."""
    obs, _ = env.reset(seed=0, options={"phase_steps": phase_steps})
    total_r = 0.0
    cds: list[float] = []
    cls: list[float] = []
    acts: list[float] = []
    diverged = False

    for _ in range(n_steps):
        action = 0.0 if predict_fn is None else float(np.clip(predict_fn(obs), -1.0, 1.0))
        obs, reward, terminated, truncated, info = env.step(np.array([action], dtype=np.float32))
        total_r += float(reward)
        cds.append(float(info["cd_mean"]))
        cls.append(float(info["cl_mean"]))
        acts.append(action)
        if terminated:
            diverged = True
            break
        if truncated:
            break

    half = max(1, len(cds) // 2)
    return {
        "total_reward": float(total_r),
        "cd_late": float(np.mean(cds[half:])) if cds else 0.0,
        "cl_rms_late": float(np.std(cls[half:])) if cls else 0.0,
        "act_rms_late": float(np.sqrt(np.mean(np.square(acts[half:])))) if acts else 0.0,
        "diverged": diverged,
    }


def evaluate_multiphase_single(
    env: CylinderAFCEnv,
    predict_fn: Callable[[NDArray[np.float32]], float] | None,
    eval_phases: tuple[int, ...],
    n_steps: int,
    unc_cache: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a deterministic policy on single-env CylinderAFCEnv across 4 shedding phases."""
    per_phase: list[dict[str, float | int | bool]] = []
    for ph in eval_phases:
        if ph not in unc_cache:
            unc_cache[ph] = _rollout_single_env(env, None, n_steps=n_steps, phase_steps=ph)
        unc = unc_cache[ph]
        ctl = unc if predict_fn is None else _rollout_single_env(
            env, predict_fn, n_steps=n_steps, phase_steps=ph
        )
        cd_u, cd_c = unc["cd_late"], ctl["cd_late"]
        cl_u, cl_c = unc["cl_rms_late"], ctl["cl_rms_late"]
        per_phase.append({
            "phase_steps": int(ph),
            "episode_return": float(ctl["total_reward"]),
            "cd_uncontrolled": float(cd_u),
            "cd_controlled": float(cd_c),
            "drag_reduction_pct": float(100.0 * (cd_u - cd_c) / max(cd_u, 1e-12)),
            "cl_rms_uncontrolled": float(cl_u),
            "cl_rms_controlled": float(cl_c),
            "cl_rms_reduction_pct": float(100.0 * (cl_u - cl_c) / max(cl_u, 1e-12)),
            "act_rms": float(ctl["act_rms_late"]),
            "diverged": bool(ctl["diverged"]),
        })
    return {
        "mean_return": float(np.mean([p["episode_return"] for p in per_phase])),
        "mean_drag_reduction_pct": float(np.mean([p["drag_reduction_pct"] for p in per_phase])),
        "mean_cl_rms_reduction_pct": float(np.mean([p["cl_rms_reduction_pct"] for p in per_phase])),
        "mean_cd_uncontrolled": float(np.mean([p["cd_uncontrolled"] for p in per_phase])),
        "mean_cd_controlled": float(np.mean([p["cd_controlled"] for p in per_phase])),
        "mean_cl_rms_uncontrolled": float(np.mean([p["cl_rms_uncontrolled"] for p in per_phase])),
        "mean_cl_rms_controlled": float(np.mean([p["cl_rms_controlled"] for p in per_phase])),
        "mean_act_rms": float(np.mean([p["act_rms"] for p in per_phase])),
        "any_diverged": any(bool(p["diverged"]) for p in per_phase),
        "per_phase": per_phase,
    }


def _ppo_update_gpu(
    agent: ActorCriticMLP,
    optimizer: torch.optim.Optimizer,
    b_obs: torch.Tensor,
    b_act: torch.Tensor,
    b_logp: torch.Tensor,
    b_adv: torch.Tensor,
    b_ret: torch.Tensor,
    *,
    num_minibatches: int,
    update_epochs: int,
    clip_coef: float,
    vf_coef: float,
    ent_coef: float,
    max_grad_norm: float,
) -> None:
    batch_size = b_obs.shape[0]
    mb_size = max(1, batch_size // num_minibatches)
    device = b_obs.device
    for _ in range(update_epochs):
        perm = torch.randperm(batch_size, device=device)
        for start in range(0, batch_size, mb_size):
            idx = perm[start : start + mb_size]
            _, new_logp, entropy, new_val = agent.get_action_and_value(b_obs[idx], b_act[idx])
            ratio = torch.exp(new_logp - b_logp[idx])

            mb_adv = b_adv[idx]
            if mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()
            v_loss = 0.5 * ((new_val - b_ret[idx]) ** 2).mean()
            loss = pg_loss + vf_coef * v_loss - ent_coef * entropy.mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            optimizer.step()


def _export_single_run_figure(curve: list[dict[str, Any]], fig_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = [pt["train_wall_time_s"] for pt in curve]
    rets = [pt["episode_return"] for pt in curve]
    cds = [pt["drag_reduction_pct"] for pt in curve]
    cls = [pt["cl_rms_reduction_pct"] for pt in curve]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=140)
    ax1.plot(times, rets, "o-", color="#1d4ed8", linewidth=2.0)
    ax1.set_xlabel("Training Wall-Clock Time (s)")
    ax1.set_ylabel("4-Phase Eval Return")
    ax1.set_title(f"{title} — Return vs. Wall Time")
    ax1.grid(alpha=0.3)

    ax2.plot(times, cds, "s-", color="#059669", linewidth=2.0, label="Drag Reduction (%)")
    ax2.plot(times, cls, "^-", color="#d97706", linewidth=2.0, label="Lift RMS Reduction (%)")
    ax2.set_xlabel("Training Wall-Clock Time (s)")
    ax2.set_ylabel("Suppression (%)")
    ax2.set_title("4-Phase Aerodynamic Suppression")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)


def run_train_afc_batched(
    *,
    num_envs: int = 16,
    rollout_steps: int = 40,
    reynolds: float = 100.0,
    smagorinsky_cs: float = 0.0,
    backend: str = "auto",
    total_timesteps: int = 25600,
    seed: int = 0,
    history_len: int = 2,
    lr: float = 3e-4,
    anneal_lr: bool = True,
    update_epochs: int = 10,
    num_minibatches: int = 4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0,
    max_grad_norm: float = 0.5,
    eval_every_updates: int = 5,
    eval_phases: tuple[int, ...] = (0, 325, 650, 975),
    out_dir: str | Path = "outputs/afc_batched",
    export_fig: str | Path | None = None,
    grid: tuple[int, int, float] = (320, 128, 20.0),
    sponge: tuple[int, float] = (32, 0.5),
    warmup_steps: int = 8000,
    n_substeps: int = 100,
    ramp_chunks: int = 5,
    max_steps: int = 80,
    verbose: int = 1,
) -> dict[str, Any]:
    """Train GPU-Native Batched PPO on VectorizedCylinderAFCEnv and evaluate across 4 phases."""
    resolved_backend = resolve_backend(backend)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    nx, ny, diameter = grid
    sponge_w, sponge_s = sponge
    max_phase = max(eval_phases) + (eval_phases[1] - eval_phases[0] if len(eval_phases) > 1 else 0)
    common_kw: dict[str, Any] = dict(
        nx=nx, ny=ny, diameter=diameter, u_inlet=0.08, reynolds=reynolds,
        backend=resolved_backend, sponge_width=sponge_w, sponge_strength=sponge_s,
        smagorinsky_cs=smagorinsky_cs, history_len=history_len, include_prev_action=True,
        warmup_steps=warmup_steps, baseline_window=min(2000, warmup_steps),
        n_substeps=n_substeps, ramp_chunks=ramp_chunks, force_sample_stride=5,
        max_steps=max_steps,
    )

    vec_env = VectorizedCylinderAFCEnv(
        num_envs=num_envs, randomize_phase=True, max_phase_steps=max(0, max_phase), **common_kw
    )
    eval_env = CylinderAFCEnv(
        obs_mode="probes", randomize_phase=False, max_phase_steps=0, **common_kw
    )

    obs, _ = vec_env.reset_gpu(seed=seed)
    eval_env.reset(seed=0, options={"phase_steps": 0})
    device = obs.device
    obs_dim = int(obs.shape[1])

    agent = ActorCriticMLP(obs_dim=obs_dim, hidden=128).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)

    unc_cache: dict[int, dict[str, Any]] = {}
    unc_summary = evaluate_multiphase_single(eval_env, None, eval_phases, max_steps, unc_cache)

    # Pre-allocated GPU rollout buffers (zero host transfer during rollouts and PPO updates).
    obs_buf = torch.zeros((rollout_steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    act_buf = torch.zeros((rollout_steps, num_envs, 1), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)

    batch_steps = num_envs * rollout_steps
    num_updates = max(1, (total_timesteps + batch_steps - 1) // batch_steps)
    actual_timesteps = num_updates * batch_steps

    curve: list[dict[str, float | int]] = []
    train_time_s = 0.0

    def _record_eval(step_num: int) -> dict[str, Any]:
        res = evaluate_multiphase_single(
            eval_env, lambda o: agent.act_deterministic(o, device),
            eval_phases, max_steps, unc_cache,
        )
        entry = {
            "timesteps": int(step_num),
            "train_wall_time_s": float(train_time_s),
            "episode_return": float(res["mean_return"]),
            "drag_reduction_pct": float(res["mean_drag_reduction_pct"]),
            "cl_rms_reduction_pct": float(res["mean_cl_rms_reduction_pct"]),
            "act_rms": float(res["mean_act_rms"]),
        }
        curve.append(entry)
        if verbose:
            print(
                f"  [step {step_num:6d} | {train_time_s:5.1f}s] "
                f"ret={entry['episode_return']:+6.2f} "
                f"Cd={entry['drag_reduction_pct']:+6.2f}% "
                f"Cl_rms={entry['cl_rms_reduction_pct']:+6.2f}% |a|={entry['act_rms']:.3f}"
            )
        return res

    if verbose:
        print(
            f"=== GPU-Native Batched PPO (B={num_envs}, T={rollout_steps}) seed={seed} | "
            f"Re={reynolds:g} Cs={smagorinsky_cs:g} | LBM={resolved_backend} NN={device} | "
            f"steps={actual_timesteps} ({num_updates} updates) ==="
        )
    _record_eval(0)

    global_step = 0
    for update in range(1, num_updates + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        if anneal_lr:
            frac = 1.0 - (update - 1.0) / max(1, num_updates)
            optimizer.param_groups[0]["lr"] = max(0.1 * lr, frac * lr)

        for t in range(rollout_steps):
            obs_buf[t] = obs
            with torch.no_grad():
                raw_act, logp, _, val = agent.get_action_and_value(obs)
            act_buf[t] = raw_act
            logp_buf[t] = logp
            val_buf[t] = val

            next_obs, rew, term, trunc, info = vec_env.step_gpu(torch.clamp(raw_act, -1.0, 1.0))
            rew_buf[t] = rew
            done_buf[t] = (term | trunc).float()

            # Exact time-limit bootstrapping using pre-reset final_obs_gpu on truncated slots.
            trunc_only = trunc & (~term)
            if bool(trunc_only.any()):
                with torch.no_grad():
                    v_final = agent.get_value(info["final_obs_gpu"][trunc_only])
                rew_buf[t, trunc_only] += gamma * v_final

            obs = next_obs
            global_step += num_envs

        with torch.no_grad():
            next_val = agent.get_value(obs)
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(num_envs, dtype=torch.float32, device=device)
            for t in reversed(range(rollout_steps)):
                next_nonterm = 1.0 - done_buf[t]
                next_v = next_val if t == rollout_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_v * next_nonterm - val_buf[t]
                last_gae = delta + gamma * gae_lambda * next_nonterm * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        _ppo_update_gpu(
            agent, optimizer,
            obs_buf.reshape(-1, obs_dim), act_buf.reshape(-1, 1),
            logp_buf.reshape(-1), adv_buf.reshape(-1), ret_buf.reshape(-1),
            num_minibatches=num_minibatches, update_epochs=update_epochs,
            clip_coef=clip_coef, vf_coef=vf_coef, ent_coef=ent_coef,
            max_grad_norm=max_grad_norm,
        )

        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time_s += time.perf_counter() - t_start

        if update == num_updates or (eval_every_updates > 0 and update % eval_every_updates == 0):
            final_eval = _record_eval(global_step)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / f"batched_ppo_seed{seed}.pt"
    torch.save({"state_dict": agent.state_dict(), "obs_dim": obs_dim}, ckpt_path)

    if export_fig is not None:
        _export_single_run_figure(
            curve, Path(export_fig), f"Batched PPO (B={num_envs}, Re={reynolds:g})"
        )

    vec_env.close()
    eval_env.close()

    env_steps_per_sec = float(actual_timesteps / max(train_time_s, 1e-9))
    result: dict[str, Any] = {
        "algo": "batched_ppo_gpu",
        "seed": int(seed),
        "num_envs": int(num_envs),
        "rollout_steps": int(rollout_steps),
        "reynolds": float(reynolds),
        "smagorinsky_cs": float(smagorinsky_cs),
        "backend": resolved_backend,
        "device": str(device),
        "total_timesteps": int(actual_timesteps),
        "train_wall_time_s": float(train_time_s),
        "env_steps_per_sec": env_steps_per_sec,
        "uncontrolled": {
            "mean_return": unc_summary["mean_return"],
            "mean_cd": unc_summary["mean_cd_uncontrolled"],
            "mean_cl_rms": unc_summary["mean_cl_rms_uncontrolled"],
        },
        "learning_curve": curve,
        "eval_4phase": final_eval,
        "checkpoint": str(ckpt_path),
    }
    json_path = out_path / f"batched_ppo_seed{seed}.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"Done Batched PPO seed={seed} in {train_time_s:.2f}s ({env_steps_per_sec:,.0f} "
            f"env steps/s) | 4-phase: ret={final_eval['mean_return']:+.2f}, "
            f"Cd={final_eval['mean_drag_reduction_pct']:+.2f}%, "
            f"Cl_rms={final_eval['mean_cl_rms_reduction_pct']:+.2f}%, "
            f"|a|_rms={final_eval['mean_act_rms']:.3f} -> {json_path}"
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPU-Native Batched PPO on VectorizedCylinderAFCEnv."
    )
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--rollout-steps", type=int, default=40)
    parser.add_argument("--reynolds", type=float, default=100.0)
    parser.add_argument("--smagorinsky-cs", type=float, default=0.0)
    parser.add_argument("--total-timesteps", type=int, default=25600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=8000)
    parser.add_argument("--eval-every-updates", type=int, default=5)
    parser.add_argument("--eval-phases", type=int, nargs="+", default=[0, 325, 650, 975])
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/afc_batched"))
    parser.add_argument("--export-fig", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_train_afc_batched(
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        reynolds=args.reynolds,
        smagorinsky_cs=args.smagorinsky_cs,
        backend=args.backend,
        total_timesteps=args.total_timesteps,
        seed=args.seed,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        eval_every_updates=args.eval_every_updates,
        eval_phases=tuple(args.eval_phases),
        out_dir=args.out_dir,
        export_fig=args.export_fig,
    )


if __name__ == "__main__":
    main()
