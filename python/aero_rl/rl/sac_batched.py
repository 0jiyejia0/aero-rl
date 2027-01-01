"""Full-VRAM GPU-Native Batched SAC with Asymmetric Twin-Q, Odd Equivariance & Auto-Alpha."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from aero_rl.rl.distributions import ReflectionOp, TanhNormal
from aero_rl.rl.models import _make_distribution, _ortho_linear
from aero_rl.rl.replay_buffer import VRAMReplayBuffer, resolve_real_next


class SquashedGaussianActor(nn.Module):
    """Tanh-squashed Gaussian Actor for GPU-Native Batched SAC with optional odd equivariance."""

    def __init__(
        self,
        obs_dim: int,
        *,
        act_dim: int = 1,
        hidden_size: int = 256,
        reflection_op: ReflectionOp | None = None,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        if int(act_dim) < 1:
            raise ValueError(f"act_dim must be >= 1, got {act_dim}.")
        if reflection_op is not None and reflection_op.action_dim != int(act_dim):
            raise ValueError(
                f"reflection_op.action_dim ({reflection_op.action_dim}) must match "
                f"act_dim ({act_dim})."
            )
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.reflection_op = reflection_op
        layers: list[nn.Module] = [_ortho_linear(self.obs_dim, hidden_size)]
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_size))
        layers.append(nn.SiLU())
        layers.append(_ortho_linear(hidden_size, hidden_size))
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_size))
        layers.append(nn.SiLU())
        self.trunk = nn.Sequential(*layers)
        self.head = _ortho_linear(hidden_size, 2 * self.act_dim, gain=0.01)

    def dist(self, obs: torch.Tensor) -> TanhNormal:
        if self.reflection_op is None:
            raw = self.head(self.trunk(obs))
            return _make_distribution(raw, None, "tanh_normal", -5.0, 2.0)  # type: ignore[return-value]
        obs_ref = self.reflection_op.apply(obs)
        raw_both = self.head(self.trunk(torch.cat((obs, obs_ref), dim=0)))
        raw_pos, raw_neg = torch.chunk(raw_both, 2, dim=0)
        return _make_distribution(
            raw_pos, raw_neg, "tanh_normal", -5.0, 2.0, reflection_op=self.reflection_op
        )  # type: ignore[return-value]

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.dist(obs)
        action, u = d.rsample_with_pre_tanh()
        return action, d.log_prob_from_pre_tanh(u)

    @torch.no_grad()
    def act_deterministic(
        self, obs_np: NDArray[np.float32], device: torch.device
    ) -> float | NDArray[np.float32]:
        t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        mode = self.dist(t).mode()
        if self.act_dim == 1:
            return float(mode.item())
        return mode.squeeze(0).cpu().numpy().astype(np.float32)


class TwinQCritic(nn.Module):
    """Clipped double-Q critic accepting either standard or privileged state tensors."""

    def __init__(
        self,
        critic_obs_dim: int,
        act_dim: int = 1,
        *,
        hidden_size: int = 256,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        in_dim = int(critic_obs_dim) + int(act_dim)

        def _make_q() -> nn.Sequential:
            layers: list[nn.Module] = [_ortho_linear(in_dim, hidden_size)]
            if use_layernorm:
                layers.append(nn.LayerNorm(hidden_size))
            layers.append(nn.SiLU())
            layers.append(_ortho_linear(hidden_size, hidden_size))
            if use_layernorm:
                layers.append(nn.LayerNorm(hidden_size))
            layers.append(nn.SiLU())
            layers.append(_ortho_linear(hidden_size, 1, gain=1.0))
            return nn.Sequential(*layers)

        self.q1 = _make_q()
        self.q2 = _make_q()

    def forward(
        self, critic_obs: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat((critic_obs, action), dim=-1)
        return self.q1(sa).squeeze(-1), self.q2(sa).squeeze(-1)


@dataclass
class SACConfig:
    """Hyperparameters for GPU-Native Batched SAC."""

    total_timesteps: int = 25600
    buffer_size: int = 100_000
    batch_size: int = 256
    learning_starts: int = 1024
    utd_ratio: float = 0.5
    hidden_size: int = 256
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    target_entropy: float | None = None
    init_alpha: float = 0.2
    max_grad_norm: float = 10.0
    asymmetric: bool = False
    equivariant: bool = False
    eval_every_steps: int = 3200
    seed: int = 0


class BatchedSACAgent:
    """Self-contained GPU-Native SAC agent with Twin-Q, Polyak target, and auto entropy alpha."""

    def __init__(
        self,
        obs_dim: int,
        critic_obs_dim: int,
        cfg: SACConfig,
        *,
        act_dim: int = 1,
        reflection_op: ReflectionOp | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.cfg = cfg
        self.act_dim = int(act_dim)
        self.target_entropy = (
            -float(self.act_dim) if cfg.target_entropy is None else float(cfg.target_entropy)
        )
        refl = reflection_op if cfg.equivariant else None

        self.actor = SquashedGaussianActor(
            obs_dim=obs_dim, act_dim=self.act_dim, hidden_size=cfg.hidden_size, reflection_op=refl
        ).to(self.device)
        self.critic = TwinQCritic(
            critic_obs_dim=critic_obs_dim, act_dim=self.act_dim, hidden_size=cfg.hidden_size
        ).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.log_alpha = torch.tensor(
            float(np.log(max(cfg.init_alpha, 1e-6))),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Run one Twin-Q + Actor + Auto-Alpha + Polyak target gradient step in VRAM."""
        obs, act, rew = batch["obs"], batch["act"], batch["rew"]
        next_obs, term = batch["next_obs"], batch["term"]
        c_obs = batch.get("priv_obs", obs)
        next_c_obs = batch.get("next_priv_obs", next_obs)

        with torch.no_grad():
            next_act, next_logp = self.actor.sample(next_obs)
            tq1, tq2 = self.critic_target(next_c_obs, next_act)
            min_tq = torch.minimum(tq1, tq2) - self.alpha.detach() * next_logp
            # ONLY true terminal (divergence) masks future Q; truncated episodes keep bootstrapping!
            target_q = rew + self.cfg.gamma * (1.0 - term) * min_tq

        q1, q2 = self.critic(c_obs, act)
        q_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
        self.critic_opt.step()

        new_act, logp = self.actor.sample(obs)
        q1_pi, q2_pi = self.critic(c_obs, new_act)
        actor_loss = (self.alpha.detach() * logp - torch.minimum(q1_pi, q2_pi)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            self.log_alpha.clamp_(-7.0, 2.0)

        with torch.no_grad():
            for p_tgt, p_src in zip(
                self.critic_target.parameters(), self.critic.parameters(), strict=True
            ):
                p_tgt.lerp_(p_src, self.cfg.tau)

        return {
            "q_loss": float(q_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha.item()),
        }

    def act_deterministic(
        self, obs_np: Any, device: torch.device | None = None
    ) -> float | NDArray[np.float32]:
        dev = self.device if device is None else device
        return self.actor.act_deterministic(obs_np, dev)


def train_sac_batched(
    vec_env: Any,
    cfg: SACConfig,
    *,
    reflection_op: ReflectionOp | None = None,
    val_eval_fn: Callable[[BatchedSACAgent, int], dict[str, Any]] | None = None,
    verbose: int = 0,
) -> dict[str, Any]:
    """Train full-VRAM GPU-Native Batched SAC with SAME_STEP final-state preservation."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    obs, info = vec_env.reset_gpu(seed=cfg.seed)
    device = obs.device
    num_envs = int(vec_env.num_envs)
    obs_dim = int(obs.shape[1])
    act_space = getattr(vec_env, "single_action_space", None)
    act_dim = int(np.prod(act_space.shape)) if (act_space is not None and act_space.shape) else 1

    if cfg.asymmetric and "privileged_obs_gpu" not in info:
        raise ValueError("asymmetric=True requires vec_env with return_privileged_state=True.")
    priv_obs = info["privileged_obs_gpu"] if cfg.asymmetric else None
    critic_obs_dim = int(priv_obs.shape[1]) if priv_obs is not None else obs_dim

    agent = BatchedSACAgent(
        obs_dim=obs_dim, critic_obs_dim=critic_obs_dim, cfg=cfg,
        act_dim=act_dim, reflection_op=reflection_op, device=device,
    )
    buf = VRAMReplayBuffer(
        capacity=cfg.buffer_size, obs_dim=obs_dim,
        priv_dim=critic_obs_dim if cfg.asymmetric else 0, act_dim=act_dim, device=device,
    )

    num_iters = max(1, (cfg.total_timesteps + num_envs - 1) // num_envs)
    actual_timesteps = num_iters * num_envs
    best_val_ret = -float("inf")
    best_actor_state = copy.deepcopy(agent.actor.state_dict())
    val_curve: list[dict[str, Any]] = []
    train_time_s = 0.0
    grad_accum = 0.0
    last_eval_step = 0
    last_stats = {"q_loss": 0.0, "actor_loss": 0.0, "alpha": cfg.init_alpha}

    for it in range(1, num_iters + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        step_now = it * num_envs
        if step_now <= cfg.learning_starts:
            action = torch.empty(
                (num_envs, act_dim), dtype=torch.float32, device=device
            ).uniform_(-1.0, 1.0)
        else:
            with torch.no_grad():
                action, _ = agent.actor.sample(obs)

        next_obs, rew, term, trunc, info = vec_env.step_gpu(action)
        done = term | trunc
        real_next_obs = resolve_real_next(next_obs, info.get("final_obs_gpu"), done)

        if cfg.asymmetric:
            next_priv = info["privileged_obs_gpu"]
            real_next_priv = resolve_real_next(
                next_priv, info.get("final_privileged_obs_gpu"), done
            )
            buf.add_batch(
                obs, action, rew, real_next_obs, term,
                priv_obs=priv_obs, next_priv_obs=real_next_priv,
            )
            priv_obs = next_priv
        else:
            buf.add_batch(obs, action, rew, real_next_obs, term)
        obs = next_obs

        if buf.size >= max(cfg.batch_size, cfg.learning_starts):
            grad_accum += cfg.utd_ratio * num_envs
            n_updates = int(grad_accum)
            grad_accum -= n_updates
            for _ in range(n_updates):
                last_stats = agent.update(buf.sample(cfg.batch_size))

        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time_s += time.perf_counter() - t0

        if val_eval_fn is not None and (
            it == num_iters
            or (cfg.eval_every_steps > 0 and step_now - last_eval_step >= cfg.eval_every_steps)
        ):
            last_eval_step = step_now
            ev = val_eval_fn(agent, step_now)
            val_ret = float(ev["mean_return"])
            val_curve.append({"timesteps": step_now, "train_time_s": train_time_s, **ev})
            if val_ret >= best_val_ret:
                best_val_ret = val_ret
                best_actor_state = copy.deepcopy(agent.actor.state_dict())
            if verbose:
                print(
                    f"  [SAC s={cfg.seed} step {step_now:6d}/{actual_timesteps} "
                    f"| {train_time_s:5.1f}s] val_ret={val_ret:+6.2f} "
                    f"alpha={last_stats['alpha']:.3f} q_loss={last_stats['q_loss']:.4f}"
                )

    if val_eval_fn is not None:
        agent.actor.load_state_dict(best_actor_state)
    return {
        "agent": agent,
        "best_actor_state_dict": best_actor_state,
        "device": device,
        "total_timesteps": actual_timesteps,
        "train_wall_time_s": train_time_s,
        "env_steps_per_sec": float(actual_timesteps / max(train_time_s, 1e-9)),
        "val_curve": val_curve,
        "last_stats": last_stats,
    }
