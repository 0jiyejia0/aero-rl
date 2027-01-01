"""Asymmetric, odd-equivariant, and auxiliary-physics neural architectures (pure PyTorch)."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from aero_rl.rl.distributions import ReflectionOp, ScaledBeta, TanhNormal

DistType = Literal["tanh_normal", "beta"]


def _ortho_linear(
    in_dim: int, out_dim: int, *, gain: float = math.sqrt(2.0), bias: float = 0.0
) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, bias)
    return layer


def _init_gru(gru: nn.GRU) -> nn.GRU:
    for name, param in gru.named_parameters():
        if "weight_ih" in name or "weight_hh" in name:
            nn.init.orthogonal_(param, gain=1.0)
        elif "bias" in name:
            nn.init.zeros_(param)
    return gru


def _make_distribution(
    raw_pos: torch.Tensor,
    raw_neg: torch.Tensor | None,
    dist_type: DistType,
    log_std_min: float = -4.0,
    log_std_max: float = 1.0,
    reflection_op: ReflectionOp | None = None,
) -> TanhNormal | ScaledBeta:
    """Build bounded multi-dim action distribution with optional involutive equivariance."""
    p0, p1 = torch.chunk(raw_pos, 2, dim=-1)
    if dist_type == "tanh_normal":
        if raw_neg is None:
            mean, log_std = p0, p1
        else:
            n0, n1 = torch.chunk(raw_neg, 2, dim=-1)
            if reflection_op is not None:
                # Exact T_a-equivariant mean + permuted even log-std: pi(T_a a | P s) == pi(a | s).
                mean = 0.5 * (p0 + reflection_op.apply_action(n0))
                log_std = 0.5 * (p1 + reflection_op.apply_action_perm(n1))
            else:
                mean = 0.5 * (p0 - n0)
                log_std = 0.5 * (p1 + n1)
        std = torch.exp(torch.clamp(log_std, log_std_min, log_std_max))
        return TanhNormal(mean, std)
    if dist_type == "beta":
        if raw_neg is None:
            return ScaledBeta(p0, p1)
        n0, n1 = torch.chunk(raw_neg, 2, dim=-1)
        if reflection_op is not None:
            a_ref, b_ref = reflection_op.apply_beta_action(n0, n1)
            return ScaledBeta(0.5 * (p0 + a_ref), 0.5 * (p1 + b_ref))
        return ScaledBeta(0.5 * (p0 + n1), 0.5 * (p1 + n0))
    raise ValueError(f"Unknown dist_type {dist_type!r}; expected 'tanh_normal' or 'beta'.")


class AsymmetricActorCriticMLP(nn.Module):
    """Decoupled Asymmetric MLP Actor-Critic with TanhNormal/Beta and optional odd equivariance."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int | None = None,
        *,
        act_dim: int = 1,
        hidden_size: int = 128,
        dist_type: DistType = "tanh_normal",
        reflection_op: ReflectionOp | None = None,
        init_log_std: float = -0.3,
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
        self.actor_obs_dim = int(actor_obs_dim)
        self.critic_obs_dim = (
            self.actor_obs_dim if critic_obs_dim is None else int(critic_obs_dim)
        )
        self.act_dim = int(act_dim)
        self.dist_type: DistType = dist_type
        self.reflection_op = reflection_op

        def _block(in_d: int, out_d: int) -> list[nn.Module]:
            layers: list[nn.Module] = [_ortho_linear(in_d, out_d)]
            if use_layernorm:
                layers.append(nn.LayerNorm(out_d))
            layers.append(nn.Tanh())
            return layers

        self.actor_trunk = nn.Sequential(
            *_block(self.actor_obs_dim, hidden_size),
            *_block(hidden_size, hidden_size),
        )
        self.actor_head = _ortho_linear(hidden_size, 2 * self.act_dim, gain=0.01, bias=0.0)
        with torch.no_grad():
            if dist_type == "tanh_normal":
                self.actor_head.bias[self.act_dim :] = float(init_log_std)

        self.critic = nn.Sequential(
            *_block(self.critic_obs_dim, hidden_size),
            *_block(hidden_size, hidden_size),
            _ortho_linear(hidden_size, 1, gain=1.0),
        )

    def _actor_dist(self, actor_obs: torch.Tensor) -> TanhNormal | ScaledBeta:
        if self.reflection_op is None:
            raw = self.actor_head(self.actor_trunk(actor_obs))
            return _make_distribution(raw, None, self.dist_type)
        # Single fused 2B forward pass for exact involutive equivariance.
        obs_ref = self.reflection_op.apply(actor_obs)
        raw_both = self.actor_head(self.actor_trunk(torch.cat((actor_obs, obs_ref), dim=0)))
        raw_pos, raw_neg = torch.chunk(raw_both, 2, dim=0)
        return _make_distribution(
            raw_pos, raw_neg, self.dist_type, reflection_op=self.reflection_op
        )

    def get_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)

    def get_action_and_value(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
        raw_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_obs = actor_obs if critic_obs is None else critic_obs
        dist = self._actor_dist(actor_obs)
        if raw_action is None:
            action, raw_action = dist.sample_with_pre_tanh()
        else:
            action = (
                torch.tanh(raw_action)
                if self.dist_type == "tanh_normal"
                else 2.0 * raw_action - 1.0
            )
        log_prob = dist.log_prob_from_pre_tanh(raw_action)
        entropy = dist.entropy_estimate()
        value = self.critic(c_obs).squeeze(-1)
        return action, raw_action, log_prob, entropy, value

    @torch.no_grad()
    def act_deterministic(
        self, obs_np: NDArray[np.float32], device: torch.device
    ) -> float | NDArray[np.float32]:
        t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        mode = self._actor_dist(t).mode()
        if self.act_dim == 1:
            return float(mode.item())
        return mode.squeeze(0).cpu().numpy().astype(np.float32)


class AsymmetricActorCriticGRU(nn.Module):
    """Decoupled Asymmetric GRU Actor-Critic with Aux Physics head & fused 2B odd equivariance.

    Hidden state tensor has shape ``(2, B, H)`` in standard mode ``[h_actor, h_critic]`` and
    ``(3, B, H)`` in equivariant mode ``[h_actor_pos, h_actor_neg, h_critic]`` so reflected
    trajectories execute in a single fused ``2B`` cuDNN GRU call.
    """

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int | None = None,
        *,
        act_dim: int = 1,
        hidden_size: int = 64,
        aux_dim: int = 0,
        dist_type: DistType = "tanh_normal",
        reflection_op: ReflectionOp | None = None,
        init_log_std: float = -0.3,
    ) -> None:
        super().__init__()
        if int(act_dim) < 1:
            raise ValueError(f"act_dim must be >= 1, got {act_dim}.")
        if reflection_op is not None and reflection_op.action_dim != int(act_dim):
            raise ValueError(
                f"reflection_op.action_dim ({reflection_op.action_dim}) must match "
                f"act_dim ({act_dim})."
            )
        self.actor_obs_dim = int(actor_obs_dim)
        self.critic_obs_dim = (
            self.actor_obs_dim if critic_obs_dim is None else int(critic_obs_dim)
        )
        self.act_dim = int(act_dim)
        self.hidden_size = int(hidden_size)
        self.aux_dim = int(aux_dim)
        self.dist_type: DistType = dist_type
        self.reflection_op = reflection_op
        self.n_hidden_slots = 3 if reflection_op is not None else 2

        self.actor_enc = nn.Sequential(
            _ortho_linear(self.actor_obs_dim, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.Tanh(),
        )
        self.actor_gru = _init_gru(nn.GRU(self.hidden_size, self.hidden_size, batch_first=False))
        self.actor_head = _ortho_linear(self.hidden_size, 2 * self.act_dim, gain=0.01, bias=0.0)
        with torch.no_grad():
            if dist_type == "tanh_normal":
                self.actor_head.bias[self.act_dim :] = float(init_log_std)

        self.aux_head: nn.Module | None = None
        if self.aux_dim > 0:
            self.aux_head = nn.Sequential(
                _ortho_linear(self.hidden_size, self.hidden_size),
                nn.Tanh(),
                _ortho_linear(self.hidden_size, self.aux_dim, gain=1.0),
            )

        self.critic_enc = nn.Sequential(
            _ortho_linear(self.critic_obs_dim, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.Tanh(),
        )
        self.critic_gru = _init_gru(nn.GRU(self.hidden_size, self.hidden_size, batch_first=False))
        self.critic_head = _ortho_linear(self.hidden_size, 1, gain=1.0)

    def initial_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(
            (self.n_hidden_slots, batch_size, self.hidden_size),
            dtype=torch.float32,
            device=device,
        )

    def _run_actor_chunk(
        self, actor_obs_seq: torch.Tensor, h_actor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Run actor encoder + GRU over ``(L, B, D)`` (fused 2B batch when equivariant)."""
        if self.reflection_op is None:
            oa, ha_next = self.actor_gru(self.actor_enc(actor_obs_seq), h_actor)
            return oa, None, ha_next
        obs_cat = torch.cat((actor_obs_seq, self.reflection_op.apply(actor_obs_seq)), dim=1)
        h_cat = torch.cat((h_actor[0:1], h_actor[1:2]), dim=1)
        o_cat, h_cat_next = self.actor_gru(self.actor_enc(obs_cat), h_cat)
        o_pos, o_neg = torch.chunk(o_cat, 2, dim=1)
        hp_next, hn_next = torch.chunk(h_cat_next, 2, dim=1)
        return o_pos, o_neg, torch.cat((hp_next, hn_next), dim=0)

    def step(
        self,
        actor_obs: torch.Tensor,
        hidden: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
        raw_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single rollout step returning (action, raw_action, log_prob, entropy, value, h_next)."""
        c_obs = actor_obs if critic_obs is None else critic_obs
        a_slots = self.n_hidden_slots - 1
        o_pos, o_neg, ha_next = self._run_actor_chunk(
            actor_obs.unsqueeze(0), hidden[:a_slots]
        )
        c_out, hc_next = self.critic_gru(self.critic_enc(c_obs).unsqueeze(0), hidden[a_slots:])

        raw_pos = self.actor_head(o_pos.squeeze(0))
        raw_neg = None if o_neg is None else self.actor_head(o_neg.squeeze(0))
        dist = _make_distribution(
            raw_pos, raw_neg, self.dist_type, reflection_op=self.reflection_op
        )
        if raw_action is None:
            action, raw_action = dist.sample_with_pre_tanh()
        else:
            action = (
                torch.tanh(raw_action)
                if self.dist_type == "tanh_normal"
                else 2.0 * raw_action - 1.0
            )
        log_prob = dist.log_prob_from_pre_tanh(raw_action)
        entropy = dist.entropy_estimate()
        value = self.critic_head(c_out.squeeze(0)).squeeze(-1)
        return action, raw_action, log_prob, entropy, value, torch.cat((ha_next, hc_next), dim=0)

    def value_step(self, critic_obs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Critic-only single step for truncation/rollout value bootstrapping."""
        c_out, _ = self.critic_gru(self.critic_enc(critic_obs).unsqueeze(0), hidden[-1:])
        return self.critic_head(c_out.squeeze(0)).squeeze(-1)

    def evaluate_sequence(
        self,
        actor_obs_seq: torch.Tensor,
        critic_obs_seq: torch.Tensor,
        raw_act_seq: torch.Tensor,
        episode_starts: torch.Tensor,
        init_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Unroll fused cuDNN BPTT over ``(T, B, ...)`` masking hidden states on episode starts."""
        n_steps = actor_obs_seq.shape[0]
        a_slots = self.n_hidden_slots - 1
        if self.reflection_op is None:
            a_emb = self.actor_enc(actor_obs_seq)
        else:
            obs_cat = torch.cat((actor_obs_seq, self.reflection_op.apply(actor_obs_seq)), dim=1)
            a_emb = self.actor_enc(obs_cat)
        c_emb = self.critic_enc(critic_obs_seq)

        reset_rows = torch.nonzero((episode_starts > 0.5).any(dim=1), as_tuple=False)
        cuts = sorted({0, *reset_rows.flatten().tolist(), n_steps})

        ha = (
            init_hidden[:1]
            if self.reflection_op is None
            else torch.cat((init_hidden[0:1], init_hidden[1:2]), dim=1)
        )
        hc = init_hidden[a_slots:]
        a_outs: list[torch.Tensor] = []
        c_outs: list[torch.Tensor] = []
        for start, end in zip(cuts[:-1], cuts[1:], strict=True):
            if start == end:
                continue
            keep = (1.0 - episode_starts[start]).view(1, -1, 1)
            keep_a = keep if self.reflection_op is None else torch.cat((keep, keep), dim=1)
            ha = ha * keep_a
            hc = hc * keep
            oa, ha = self.actor_gru(a_emb[start:end], ha)
            oc, hc = self.critic_gru(c_emb[start:end], hc)
            a_outs.append(oa)
            c_outs.append(oc)

        a_cat = torch.cat(a_outs, dim=0)
        if self.reflection_op is None:
            o_pos, o_neg = a_cat, None
            ha_final = ha
        else:
            o_pos, o_neg = torch.chunk(a_cat, 2, dim=1)
            hp_f, hn_f = torch.chunk(ha, 2, dim=1)
            ha_final = torch.cat((hp_f, hn_f), dim=0)

        raw_pos = self.actor_head(o_pos)
        raw_neg = None if o_neg is None else self.actor_head(o_neg)
        dist = _make_distribution(
            raw_pos, raw_neg, self.dist_type, reflection_op=self.reflection_op
        )
        log_prob = dist.log_prob_from_pre_tanh(raw_act_seq)
        entropy = dist.entropy_estimate()
        value = self.critic_head(torch.cat(c_outs, dim=0)).squeeze(-1)
        aux_pred = None if self.aux_head is None else self.aux_head(o_pos)
        return log_prob, entropy, value, aux_pred, torch.cat((ha_final, hc), dim=0)

    @torch.no_grad()
    def act_deterministic_step(
        self,
        obs_np: NDArray[np.float32],
        hidden: torch.Tensor,
        device: torch.device,
        *,
        return_aux: bool = False,
    ) -> (
        tuple[float | NDArray[np.float32], torch.Tensor]
        | tuple[float | NDArray[np.float32], torch.Tensor, NDArray[np.float32] | None]
    ):
        """Deployment-only single-env control step (uses ONLY actor obs, zero privileged data)."""
        t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).view(1, 1, -1)
        a_slots = self.n_hidden_slots - 1
        o_pos, o_neg, ha_next = self._run_actor_chunk(t, hidden[:a_slots])
        raw_pos = self.actor_head(o_pos.squeeze(0))
        raw_neg = None if o_neg is None else self.actor_head(o_neg.squeeze(0))
        mode = _make_distribution(
            raw_pos, raw_neg, self.dist_type, reflection_op=self.reflection_op
        ).mode()
        action: float | NDArray[np.float32] = (
            float(mode.item())
            if self.act_dim == 1
            else mode.squeeze(0).cpu().numpy().astype(np.float32)
        )
        h_next = torch.cat((ha_next, hidden[a_slots:]), dim=0)
        if not return_aux:
            return action, h_next
        aux_np = (
            None
            if self.aux_head is None
            else self.aux_head(o_pos.squeeze(0)).squeeze(0).cpu().numpy().astype(np.float32)
        )
        return action, h_next, aux_np
