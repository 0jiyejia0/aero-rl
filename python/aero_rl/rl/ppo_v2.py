"""GPU-Native Asymmetric Tanh-PPO / GRU-PPO with Aux Physics Loss and Odd Equivariance."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from aero_rl.rl._ppo_rollout import (  # noqa: F401
    alloc_rollout_buffers,
    collect_rollout_v2,
    compute_gae,
)
from aero_rl.rl.distributions import ReflectionOp, RunningReturnNormalizer
from aero_rl.rl.models import (
    AsymmetricActorCriticGRU,
    AsymmetricActorCriticMLP,
    DistType,
)

PolicyKind = Literal["gru", "mlp"]


@dataclass
class PPOv2Config:
    """Hyperparameters for GPU-Native Asymmetric Tanh-PPO / GRU-PPO.

    Note: for recurrent policies (`policy="gru"`), setting `rollout_steps < episode_length`
    performs truncated BPTT across rollout boundaries while preserving live hidden state
    (`init_h`) and bootstrapping GAE with `V(s_next, h_next)`.
    """

    policy: PolicyKind = "gru"
    dist_type: DistType = "tanh_normal"
    hidden_size: int = 64
    rollout_steps: int = 40
    total_timesteps: int = 25600
    lr: float = 3e-4
    min_lr_frac: float = 0.05
    anneal_lr: bool = True
    update_epochs: int = 6
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = True
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    aux_coef: float = 0.25
    aux_force_weight: float = 3.0
    aux_wake_weight: float = 0.25
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    normalize_returns: bool = True
    asymmetric: bool = False
    use_aux_physics: bool = False
    equivariant: bool = False
    init_log_std: float = -0.3
    eval_every_updates: int = 5
    seed: int = 0


def _ppo_minibatch_step(
    agent: nn.Module,
    optimizer: torch.optim.Optimizer,
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    entropy: torch.Tensor,
    new_val: torch.Tensor,
    mb_adv: torch.Tensor,
    mb_ret: torch.Tensor,
    cfg: PPOv2Config,
    *,
    old_val: torch.Tensor | None = None,
    aux_pred: torch.Tensor | None = None,
    aux_target: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Compute clipped PPO + value (with optional Value Clipping) + entropy + aux MSE loss."""
    log_ratio = new_logp - old_logp
    ratio = torch.exp(log_ratio)
    with torch.no_grad():
        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())

    if mb_adv.numel() > 1:
        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

    pg1 = -mb_adv * ratio
    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
    pg_loss = torch.max(pg1, pg2).mean()
    if cfg.clip_vloss and old_val is not None:
        v_unclipped = (new_val - mb_ret) ** 2
        v_clipped = old_val + torch.clamp(new_val - old_val, -cfg.clip_coef, cfg.clip_coef)
        v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - mb_ret) ** 2).mean()
    else:
        v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()
    loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy.mean()
    aux_val = 0.0
    if aux_pred is not None and aux_target is not None and cfg.aux_coef > 0.0:
        sq_err = (aux_pred - aux_target) ** 2
        if sq_err.shape[-1] > 3:
            # Emphasize global force targets [cd-cd_base, cl, cl_rms] over noisy wake probes.
            f_loss = sq_err[..., :3].mean()
            w_loss = sq_err[..., 3:].mean()
            aux_loss = (
                cfg.aux_force_weight * f_loss + cfg.aux_wake_weight * w_loss
            ) / max(cfg.aux_force_weight + cfg.aux_wake_weight, 1e-6)
        else:
            aux_loss = sq_err.mean()
        loss = loss + cfg.aux_coef * aux_loss
        aux_val = float(aux_loss.item())

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
    optimizer.step()
    return approx_kl, aux_val


def _ppo_update_gru_v2(
    agent: AsymmetricActorCriticGRU,
    optimizer: torch.optim.Optimizer,
    buffers: dict[str, torch.Tensor],
    adv_buf: torch.Tensor,
    ret_buf: torch.Tensor,
    init_h: torch.Tensor,
    cfg: PPOv2Config,
) -> dict[str, float]:
    """Sequence-preserving Recurrent PPO update slicing ONLY along env dim B."""
    obs_buf, priv_buf = buffers["obs"], buffers["priv_obs"]
    raw_act_buf, logp_buf, ep_start_buf = buffers["raw_act"], buffers["logp"], buffers["ep_start"]
    aux_buf = buffers.get("aux")
    num_envs = obs_buf.shape[1]
    mb_envs = max(1, num_envs // cfg.num_minibatches)
    device = obs_buf.device

    last_kl = last_aux = 0.0
    for _ in range(cfg.update_epochs):
        env_perm = torch.randperm(num_envs, device=device)
        kl_sum, n_mb = 0.0, 0
        for start in range(0, num_envs, mb_envs):
            mb = env_perm[start : start + mb_envs]
            new_logp, entropy, new_val, aux_pred, _ = agent.evaluate_sequence(
                obs_buf[:, mb], priv_buf[:, mb], raw_act_buf[:, mb],
                ep_start_buf[:, mb], init_h[:, mb],
            )
            kl_mb, aux_mb = _ppo_minibatch_step(
                agent, optimizer, new_logp, logp_buf[:, mb], entropy, new_val,
                adv_buf[:, mb], ret_buf[:, mb], cfg,
                old_val=buffers["val"][:, mb],
                aux_pred=aux_pred, aux_target=None if aux_buf is None else aux_buf[:, mb],
            )
            kl_sum += kl_mb
            last_aux = aux_mb
            n_mb += 1
        last_kl = kl_sum / max(1, n_mb)
        if cfg.target_kl is not None and n_mb > 0 and last_kl > cfg.target_kl:
            break
    return {"approx_kl": last_kl, "aux_loss": last_aux}


def _ppo_update_mlp_v2(
    agent: AsymmetricActorCriticMLP,
    optimizer: torch.optim.Optimizer,
    buffers: dict[str, torch.Tensor],
    adv_buf: torch.Tensor,
    ret_buf: torch.Tensor,
    cfg: PPOv2Config,
) -> dict[str, float]:
    b_obs = buffers["obs"].reshape(-1, agent.actor_obs_dim)
    b_priv = buffers["priv_obs"].reshape(-1, agent.critic_obs_dim)
    b_raw_act = buffers["raw_act"].reshape(-1, agent.act_dim)
    b_logp = buffers["logp"].reshape(-1)
    b_val = buffers["val"].reshape(-1)
    b_adv = adv_buf.reshape(-1)
    b_ret = ret_buf.reshape(-1)
    batch_size = b_obs.shape[0]
    mb_size = max(1, batch_size // cfg.num_minibatches)
    device = b_obs.device

    last_kl = 0.0
    for _ in range(cfg.update_epochs):
        perm = torch.randperm(batch_size, device=device)
        kl_sum, n_mb = 0.0, 0
        for start in range(0, batch_size, mb_size):
            idx = perm[start : start + mb_size]
            _, _, new_logp, entropy, new_val = agent.get_action_and_value(
                b_obs[idx], b_priv[idx], b_raw_act[idx]
            )
            kl_mb, _ = _ppo_minibatch_step(
                agent, optimizer, new_logp, b_logp[idx], entropy, new_val,
                b_adv[idx], b_ret[idx], cfg, old_val=b_val[idx],
            )
            kl_sum += kl_mb
            n_mb += 1
        last_kl = kl_sum / max(1, n_mb)
        if cfg.target_kl is not None and n_mb > 0 and last_kl > cfg.target_kl:
            break
    return {"approx_kl": last_kl, "aux_loss": 0.0}


def train_ppo_v2(
    vec_env: Any,
    cfg: PPOv2Config,
    *,
    reflection_op: ReflectionOp | None = None,
    val_eval_fn: Callable[[Any, int], dict[str, Any]] | None = None,
    verbose: int = 0,
) -> dict[str, Any]:
    """Train GPU-Native Asymmetric Tanh-PPO / GRU-PPO with optional Aux Physics & Equivariance."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    if int(cfg.rollout_steps) < 1:
        raise ValueError(f"rollout_steps must be >= 1, got {cfg.rollout_steps}.")

    obs, info = vec_env.reset_gpu(seed=cfg.seed)
    device = obs.device
    num_envs = int(vec_env.num_envs)
    actor_obs_dim = int(obs.shape[1])
    act_space = getattr(vec_env, "single_action_space", None)
    act_dim = int(np.prod(act_space.shape)) if (act_space is not None and act_space.shape) else 1

    if cfg.asymmetric and "privileged_obs_gpu" not in info:
        raise ValueError("asymmetric=True requires vec_env with return_privileged_state=True.")
    priv_obs = info["privileged_obs_gpu"] if cfg.asymmetric else obs
    critic_obs_dim = int(priv_obs.shape[1])

    aux_target = info.get("aux_physics_gpu") if cfg.use_aux_physics else None
    if cfg.use_aux_physics and aux_target is None:
        raise ValueError("use_aux_physics=True requires vec_env with return_privileged_state=True.")
    aux_dim = 0 if aux_target is None else int(aux_target.shape[1])

    refl = reflection_op if cfg.equivariant else None
    if cfg.policy == "gru":
        agent: AsymmetricActorCriticGRU | AsymmetricActorCriticMLP = AsymmetricActorCriticGRU(
            actor_obs_dim=actor_obs_dim,
            critic_obs_dim=critic_obs_dim,
            act_dim=act_dim,
            hidden_size=cfg.hidden_size,
            aux_dim=aux_dim,
            dist_type=cfg.dist_type,
            reflection_op=refl,
            init_log_std=cfg.init_log_std,
        ).to(device)
    else:
        agent = AsymmetricActorCriticMLP(
            actor_obs_dim=actor_obs_dim,
            critic_obs_dim=critic_obs_dim,
            act_dim=act_dim,
            hidden_size=cfg.hidden_size,
            dist_type=cfg.dist_type,
            reflection_op=refl,
            init_log_std=cfg.init_log_std,
        ).to(device)

    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    normalizer = (
        RunningReturnNormalizer(num_envs, gamma=cfg.gamma, device=device)
        if cfg.normalize_returns
        else None
    )
    buffers = alloc_rollout_buffers(
        cfg.rollout_steps, num_envs, actor_obs_dim, critic_obs_dim, aux_dim, device, act_dim=act_dim
    )
    hidden = (
        agent.initial_hidden(num_envs, device)
        if isinstance(agent, AsymmetricActorCriticGRU)
        else None
    )
    next_ep_start = torch.ones(num_envs, dtype=torch.float32, device=device)
    batch_steps = num_envs * int(cfg.rollout_steps)
    num_updates = max(1, (cfg.total_timesteps + batch_steps - 1) // batch_steps)
    actual_timesteps = num_updates * batch_steps

    best_val_ret = -float("inf")
    best_state = copy.deepcopy(agent.state_dict())
    val_curve: list[dict[str, Any]] = []
    train_time_s = 0.0
    last_stats: dict[str, float] = {"approx_kl": 0.0, "aux_loss": 0.0}

    for update in range(1, num_updates + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        if cfg.anneal_lr:
            frac = 1.0 - (update - 1.0) / max(1, num_updates)
            optimizer.param_groups[0]["lr"] = max(cfg.min_lr_frac * cfg.lr, frac * cfg.lr)

        init_h = hidden.clone() if hidden is not None else None
        obs, priv_obs, aux_target, hidden, next_ep_start, adv_buf, ret_buf = collect_rollout_v2(
            vec_env, agent, obs, priv_obs, aux_target, hidden, next_ep_start, buffers,
            normalizer=normalizer, asymmetric=cfg.asymmetric,
            gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
        )
        if isinstance(agent, AsymmetricActorCriticGRU):
            assert init_h is not None
            last_stats = _ppo_update_gru_v2(
                agent, optimizer, buffers, adv_buf, ret_buf, init_h, cfg
            )
        else:
            last_stats = _ppo_update_mlp_v2(agent, optimizer, buffers, adv_buf, ret_buf, cfg)

        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time_s += time.perf_counter() - t0

        step_now = update * batch_steps
        if val_eval_fn is not None and (
            update == num_updates
            or (cfg.eval_every_updates > 0 and update % cfg.eval_every_updates == 0)
        ):
            ev = val_eval_fn(agent, step_now)
            val_ret = float(ev["mean_return"])
            val_curve.append({"timesteps": step_now, "train_time_s": train_time_s, **ev})
            if val_ret >= best_val_ret:
                best_val_ret = val_ret
                best_state = copy.deepcopy(agent.state_dict())
            if verbose:
                print(
                    f"  [PPOv2-{cfg.policy.upper()} s={cfg.seed} upd {update:3d}/{num_updates} "
                    f"| {train_time_s:5.1f}s] val_ret={val_ret:+6.2f} "
                    f"aux={last_stats['aux_loss']:.4f}"
                )

    if val_eval_fn is not None:
        agent.load_state_dict(best_state)
    return {
        "agent": agent,
        "best_state_dict": best_state,
        "device": device,
        "total_timesteps": actual_timesteps,
        "train_wall_time_s": train_time_s,
        "env_steps_per_sec": float(actual_timesteps / max(train_time_s, 1e-9)),
        "val_curve": val_curve,
        "last_stats": last_stats,
    }
