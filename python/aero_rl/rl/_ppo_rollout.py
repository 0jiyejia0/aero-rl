"""VRAM rollout collection and GAE computation with SAME_STEP privileged truncation bootstrap."""

from __future__ import annotations

from typing import Any

import torch

from aero_rl.rl.distributions import RunningReturnNormalizer
from aero_rl.rl.models import AsymmetricActorCriticGRU, AsymmetricActorCriticMLP


def compute_gae(
    rew_buf: torch.Tensor,
    done_buf: torch.Tensor,
    val_buf: torch.Tensor,
    next_val: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation and value targets in VRAM."""
    rollout_steps, num_envs = rew_buf.shape
    adv_buf = torch.zeros_like(rew_buf)
    last_gae = torch.zeros(num_envs, dtype=torch.float32, device=rew_buf.device)
    for t in reversed(range(rollout_steps)):
        next_nonterm = 1.0 - done_buf[t]
        next_v = next_val if t == rollout_steps - 1 else val_buf[t + 1]
        delta = rew_buf[t] + gamma * next_v * next_nonterm - val_buf[t]
        last_gae = delta + gamma * gae_lambda * next_nonterm * last_gae
        adv_buf[t] = last_gae
    return adv_buf, adv_buf + val_buf


def alloc_rollout_buffers(
    t_steps: int,
    num_envs: int,
    actor_obs_dim: int,
    critic_obs_dim: int,
    aux_dim: int,
    device: torch.device,
    *,
    act_dim: int = 1,
) -> dict[str, torch.Tensor]:
    """Pre-allocate GPU rollout buffers for Asymmetric Tanh-PPO / GRU-PPO."""
    buffers: dict[str, torch.Tensor] = {
        "obs": torch.zeros((t_steps, num_envs, actor_obs_dim), dtype=torch.float32, device=device),
        "priv_obs": torch.zeros(
            (t_steps, num_envs, critic_obs_dim), dtype=torch.float32, device=device
        ),
        "raw_act": torch.zeros(
            (t_steps, num_envs, int(act_dim)), dtype=torch.float32, device=device
        ),
        "logp": torch.zeros((t_steps, num_envs), dtype=torch.float32, device=device),
        "rew": torch.zeros((t_steps, num_envs), dtype=torch.float32, device=device),
        "done": torch.zeros((t_steps, num_envs), dtype=torch.float32, device=device),
        "val": torch.zeros((t_steps, num_envs), dtype=torch.float32, device=device),
        "ep_start": torch.zeros((t_steps, num_envs), dtype=torch.float32, device=device),
    }
    if aux_dim > 0:
        buffers["aux"] = torch.zeros(
            (t_steps, num_envs, aux_dim), dtype=torch.float32, device=device
        )
    return buffers


def collect_rollout_v2(
    vec_env: Any,
    agent: AsymmetricActorCriticGRU | AsymmetricActorCriticMLP,
    obs: torch.Tensor,
    priv_obs: torch.Tensor,
    aux_target: torch.Tensor | None,
    hidden: torch.Tensor | None,
    next_ep_start: torch.Tensor,
    buffers: dict[str, torch.Tensor],
    *,
    normalizer: RunningReturnNormalizer | None,
    asymmetric: bool,
    gamma: float,
    gae_lambda: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Collect one VRAM rollout chunk with exact SAME_STEP privileged truncation bootstrap."""
    obs_buf, priv_buf = buffers["obs"], buffers["priv_obs"]
    raw_act_buf, logp_buf = buffers["raw_act"], buffers["logp"]
    rew_buf, done_buf, val_buf = buffers["rew"], buffers["done"], buffers["val"]
    ep_start_buf = buffers["ep_start"]
    aux_buf = buffers.get("aux")
    rollout_steps, num_envs = rew_buf.shape

    for t in range(rollout_steps):
        ep_start_buf[t] = next_ep_start
        obs_buf[t] = obs
        priv_buf[t] = priv_obs
        if aux_buf is not None and aux_target is not None:
            aux_buf[t] = aux_target

        with torch.no_grad():
            if isinstance(agent, AsymmetricActorCriticGRU):
                assert hidden is not None
                action, raw_act, logp, _, val, h_next = agent.step(obs, hidden, priv_obs)
            else:
                action, raw_act, logp, _, val = agent.get_action_and_value(obs, priv_obs)
                h_next = None

        raw_act_buf[t] = raw_act
        logp_buf[t] = logp
        val_buf[t] = val

        next_obs, rew, term, trunc, info = vec_env.step_gpu(action)
        next_priv = info["privileged_obs_gpu"] if asymmetric else next_obs
        next_aux = info.get("aux_physics_gpu") if aux_buf is not None else None
        done = term | trunc
        done_f = done.float()

        rew_scaled = rew if normalizer is None else normalizer.normalize(rew, done_f)
        rew_buf[t] = rew_scaled
        done_buf[t] = done_f

        # Unbiased truncation bootstrap BEFORE resetting hidden state, using pre-reset state.
        trunc_only = trunc & (~term)
        if bool(trunc_only.any()):
            final_c = info["final_privileged_obs_gpu"] if asymmetric else info["final_obs_gpu"]
            with torch.no_grad():
                if isinstance(agent, AsymmetricActorCriticGRU):
                    assert h_next is not None
                    v_final = agent.value_step(final_c[trunc_only], h_next[:, trunc_only])
                else:
                    v_final = agent.get_value(final_c[trunc_only])
            rew_buf[t, trunc_only] += gamma * v_final

        next_ep_start = done_f
        if h_next is not None:
            hidden = h_next * (1.0 - next_ep_start).view(1, num_envs, 1)
        obs = next_obs
        priv_obs = next_priv
        aux_target = next_aux

    with torch.no_grad():
        if isinstance(agent, AsymmetricActorCriticGRU):
            assert hidden is not None
            next_val = agent.value_step(priv_obs, hidden)
        else:
            next_val = agent.get_value(priv_obs)
        adv_buf, ret_buf = compute_gae(
            rew_buf, done_buf, val_buf, next_val, gamma=gamma, gae_lambda=gae_lambda
        )
    return obs, priv_obs, aux_target, hidden, next_ep_start, adv_buf, ret_buf
