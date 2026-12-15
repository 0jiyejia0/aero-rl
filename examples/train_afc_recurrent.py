"""GPU-Native Batched Recurrent PPO (GRU-PPO) & MLP-PPO for Surface/Wake Cylinder AFC.

Pure PyTorch (zero SB3). Keeps batched DLPack observations, rollout buffers, GAE, and
sequence-preserving BPTT entirely in GPU VRAM. Supports both wall-mounted surface pressure
POMDP (`probe_layout="surface"`) and full-wake observation (`probe_layout="wake"`), plus
optional Gaussian sensor noise (`obs_noise_std`) for fair MLP vs. GRU ablations.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from aero_rl import (
    CylinderAFCEnv,
    VectorizedCylinderAFCEnv,
    cylinder_mask,
    cylinder_surface_probes,
)

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

try:
    import torch
    from torch import nn
    from torch.distributions import Normal
except ImportError as exc:
    raise ImportError(
        "examples/train_afc_recurrent.py requires PyTorch. "
        'Install with: pip install -e ".[rl]" (or install torch directly).'
    ) from exc

from train_afc_batched import (  # noqa: E402
    ActorCriticMLP,
    _export_single_run_figure,
    _layer_init,
    _ppo_update_gpu,
    _rollout_single_env,
    evaluate_multiphase_single,
    resolve_backend,
)

PolicyType = Literal["gru", "mlp"]


def _init_gru(gru: nn.GRU) -> nn.GRU:
    for name, param in gru.named_parameters():
        if "weight_ih" in name or "weight_hh" in name:
            nn.init.orthogonal_(param, gain=1.0)
        elif "bias" in name:
            nn.init.zeros_(param)
    return gru


class ActorCriticGRU(nn.Module):
    """Decoupled Actor-Critic GRU policy with stacked hidden state shape `(2, B, H)`.

    Decoupling actor and critic GRUs prevents value-function gradients from interfering with
    policy phase tracking in continuous fluid control, while keeping parameter count comparable
    to the 128x128 MLP baseline (~50k parameters at hidden_size=64).
    """

    def __init__(self, obs_dim: int, hidden_size: int = 64, init_log_std: float = 0.0) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_size = int(hidden_size)

        self.actor_enc = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_size)),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
        )
        self.actor_gru = _init_gru(nn.GRU(hidden_size, hidden_size, batch_first=False))
        self.actor_head = _layer_init(nn.Linear(hidden_size, 1), std=0.01)
        self.actor_logstd = nn.Parameter(torch.full((1, 1), float(init_log_std)))

        self.critic_enc = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_size)),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
        )
        self.critic_gru = _init_gru(nn.GRU(hidden_size, hidden_size, batch_first=False))
        self.critic_head = _layer_init(nn.Linear(hidden_size, 1), std=1.0)

    def initial_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((2, batch_size, self.hidden_size), dtype=torch.float32, device=device)

    def _dist(self, mean: torch.Tensor) -> Normal:
        logstd = torch.clamp(self.actor_logstd, -4.0, 1.0).expand_as(mean)
        return Normal(mean, torch.exp(logstd))

    def step(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single rollout step for batch `(B, obs_dim)` and hidden `(2, B, H)`."""
        a_out, ha_next = self.actor_gru(self.actor_enc(obs).unsqueeze(0), hidden[0:1])
        c_out, hc_next = self.critic_gru(self.critic_enc(obs).unsqueeze(0), hidden[1:2])

        mean = self.actor_head(a_out.squeeze(0))
        dist = self._dist(mean)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic_head(c_out.squeeze(0)).squeeze(-1)
        return action, log_prob, entropy, value, torch.cat([ha_next, hc_next], dim=0)

    def value_step(self, obs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Critic-only single step for truncation/rollout value bootstrapping."""
        c_out, _ = self.critic_gru(self.critic_enc(obs).unsqueeze(0), hidden[1:2])
        return self.critic_head(c_out.squeeze(0)).squeeze(-1)

    def evaluate_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        episode_starts: torch.Tensor,
        init_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unroll BPTT over `(T, B, ...)` masking hidden state wherever `episode_starts[t] == 1`.

        Splits along time only at rows containing an episode boundary so uninterrupted chunks
        execute as single fused cuDNN GRU calls while remaining numerically identical to a
        step-by-step recurrence.
        """
        n_steps = obs_seq.shape[0]
        a_emb = self.actor_enc(obs_seq)
        c_emb = self.critic_enc(obs_seq)

        reset_rows = torch.nonzero((episode_starts > 0.5).any(dim=1), as_tuple=False)
        cuts = sorted({0, *reset_rows.flatten().tolist(), n_steps})

        ha, hc = init_hidden[0:1], init_hidden[1:2]
        a_outs: list[torch.Tensor] = []
        c_outs: list[torch.Tensor] = []
        for start, end in zip(cuts[:-1], cuts[1:], strict=True):
            if start == end:
                continue
            keep = (1.0 - episode_starts[start]).view(1, -1, 1)
            ha = ha * keep
            hc = hc * keep
            oa, ha = self.actor_gru(a_emb[start:end], ha)
            oc, hc = self.critic_gru(c_emb[start:end], hc)
            a_outs.append(oa)
            c_outs.append(oc)

        mean = self.actor_head(torch.cat(a_outs, dim=0))
        dist = self._dist(mean)
        log_prob = dist.log_prob(act_seq).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic_head(torch.cat(c_outs, dim=0)).squeeze(-1)
        return log_prob, entropy, value, torch.cat([ha, hc], dim=0)

    @torch.no_grad()
    def act_deterministic_step(
        self,
        obs_np: NDArray[np.float32],
        hidden: torch.Tensor,
        device: torch.device,
    ) -> tuple[float, torch.Tensor]:
        """Deterministic single-environment control step advancing actor hidden state."""
        t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).view(1, 1, -1)
        a_out, ha_next = self.actor_gru(self.actor_enc(t), hidden[0:1])
        action = float(torch.clamp(self.actor_head(a_out.squeeze(0)), -1.0, 1.0).item())
        return action, torch.cat([ha_next, hidden[1:2]], dim=0)


def evaluate_multiphase_policy(
    env: CylinderAFCEnv,
    agent: ActorCriticGRU | ActorCriticMLP,
    device: torch.device,
    eval_phases: tuple[int, ...],
    n_steps: int,
    unc_cache: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate GRU or MLP across shedding phases, resetting GRU hidden state per phase."""
    if isinstance(agent, ActorCriticMLP):
        return evaluate_multiphase_single(
            env, lambda o: agent.act_deterministic(o, device), eval_phases, n_steps, unc_cache
        )

    per_phase: list[dict[str, float | int | bool]] = []
    for ph in eval_phases:
        if ph not in unc_cache:
            unc_cache[ph] = _rollout_single_env(env, None, n_steps=n_steps, phase_steps=ph)
        unc = unc_cache[ph]
        state = {"h": agent.initial_hidden(1, device)}

        def _predict(obs_np: NDArray[np.float32], _s: dict[str, torch.Tensor] = state) -> float:
            act, _s["h"] = agent.act_deterministic_step(obs_np, _s["h"], device)
            return act

        ctl = _rollout_single_env(env, _predict, n_steps=n_steps, phase_steps=ph)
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


def _compute_gae(
    rew_buf: torch.Tensor,
    done_buf: torch.Tensor,
    val_buf: torch.Tensor,
    next_val: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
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


def _ppo_update_gru(
    agent: ActorCriticGRU,
    optimizer: torch.optim.Optimizer,
    obs_buf: torch.Tensor,
    act_buf: torch.Tensor,
    logp_buf: torch.Tensor,
    adv_buf: torch.Tensor,
    ret_buf: torch.Tensor,
    ep_start_buf: torch.Tensor,
    init_h: torch.Tensor,
    *,
    num_minibatches: int,
    update_epochs: int,
    clip_coef: float,
    vf_coef: float,
    ent_coef: float,
    max_grad_norm: float,
    target_kl: float | None = 0.03,
) -> None:
    """Sequence-preserving Recurrent PPO update slicing minibatches ONLY along env dim B."""
    num_envs = obs_buf.shape[1]
    mb_envs = max(1, num_envs // num_minibatches)
    device = obs_buf.device
    for _ in range(update_epochs):
        env_perm = torch.randperm(num_envs, device=device)
        approx_kl_val = 0.0
        n_mb = 0
        for start in range(0, num_envs, mb_envs):
            mb = env_perm[start : start + mb_envs]
            new_logp, entropy, new_val, _ = agent.evaluate_sequence(
                obs_buf[:, mb], act_buf[:, mb], ep_start_buf[:, mb], init_h[:, mb]
            )
            log_ratio = new_logp - logp_buf[:, mb]
            ratio = torch.exp(log_ratio)
            with torch.no_grad():
                approx_kl_val += float(((ratio - 1.0) - log_ratio).mean().item())
                n_mb += 1

            mb_adv = adv_buf[:, mb]
            if mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()
            v_loss = 0.5 * ((new_val - ret_buf[:, mb]) ** 2).mean()
            loss = pg_loss + vf_coef * v_loss - ent_coef * entropy.mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            optimizer.step()
        if target_kl is not None and n_mb > 0 and (approx_kl_val / n_mb) > target_kl:
            break


def _ppo_update_mlp(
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
    target_kl: float | None = 0.03,
) -> None:
    """Flat-batch MLP PPO update with the same optional KL early-stopping guard as GRU-PPO."""
    if target_kl is None:
        _ppo_update_gpu(
            agent, optimizer, b_obs, b_act, b_logp, b_adv, b_ret,
            num_minibatches=num_minibatches, update_epochs=update_epochs,
            clip_coef=clip_coef, vf_coef=vf_coef, ent_coef=ent_coef,
            max_grad_norm=max_grad_norm,
        )
        return
    batch_size = b_obs.shape[0]
    mb_size = max(1, batch_size // num_minibatches)
    device = b_obs.device
    for _ in range(update_epochs):
        perm = torch.randperm(batch_size, device=device)
        approx_kl_val = 0.0
        n_mb = 0
        for start in range(0, batch_size, mb_size):
            idx = perm[start : start + mb_size]
            _, new_logp, entropy, new_val = agent.get_action_and_value(b_obs[idx], b_act[idx])
            log_ratio = new_logp - b_logp[idx]
            ratio = torch.exp(log_ratio)
            with torch.no_grad():
                approx_kl_val += float(((ratio - 1.0) - log_ratio).mean().item())
                n_mb += 1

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
        if n_mb > 0 and (approx_kl_val / n_mb) > target_kl:
            break


def _collect_rollout(
    vec_env: VectorizedCylinderAFCEnv,
    agent: ActorCriticGRU | ActorCriticMLP,
    obs: torch.Tensor,
    hidden: torch.Tensor | None,
    next_ep_start: torch.Tensor,
    buffers: dict[str, torch.Tensor],
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect one VRAM rollout chunk with exact SAME_STEP truncation bootstrapping and GAE."""
    obs_buf, act_buf, logp_buf = buffers["obs"], buffers["act"], buffers["logp"]
    rew_buf, done_buf, val_buf = buffers["rew"], buffers["done"], buffers["val"]
    ep_start_buf = buffers["ep_start"]
    rollout_steps, num_envs = rew_buf.shape

    for t in range(rollout_steps):
        ep_start_buf[t] = next_ep_start
        obs_buf[t] = obs
        with torch.no_grad():
            if isinstance(agent, ActorCriticGRU):
                assert hidden is not None
                raw_act, logp, _, val, h_next = agent.step(obs, hidden)
            else:
                raw_act, logp, _, val = agent.get_action_and_value(obs)
                h_next = None
        act_buf[t], logp_buf[t], val_buf[t] = raw_act, logp, val

        next_obs, rew, term, trunc, info = vec_env.step_gpu(torch.clamp(raw_act, -1.0, 1.0))
        rew_buf[t] = rew
        done = term | trunc
        done_buf[t] = done.float()

        # Truncation bootstrap MUST use pre-reset final_obs_gpu and pre-reset hidden state h_next.
        trunc_only = trunc & (~term)
        if bool(trunc_only.any()):
            with torch.no_grad():
                if isinstance(agent, ActorCriticGRU):
                    assert h_next is not None
                    v_final = agent.value_step(
                        info["final_obs_gpu"][trunc_only], h_next[:, trunc_only]
                    )
                else:
                    v_final = agent.get_value(info["final_obs_gpu"][trunc_only])
            rew_buf[t, trunc_only] += gamma * v_final

        next_ep_start = done.float()
        if h_next is not None:
            hidden = h_next * (1.0 - next_ep_start).view(1, num_envs, 1)
        obs = next_obs

    with torch.no_grad():
        if isinstance(agent, ActorCriticGRU):
            assert hidden is not None
            next_val = agent.value_step(obs, hidden)
        else:
            next_val = agent.get_value(obs)
        adv_buf, ret_buf = _compute_gae(
            rew_buf, done_buf, val_buf, next_val, gamma=gamma, gae_lambda=gae_lambda
        )
    return obs, hidden, next_ep_start, adv_buf, ret_buf


def _build_env_kwargs(
    *,
    grid: tuple[int, int, float],
    sponge: tuple[int, float],
    reynolds: float,
    smagorinsky_cs: float,
    backend: str,
    probe_layout: Literal["wake", "surface"],
    surface_angles_deg: tuple[float, ...] | None,
    history_len: int,
    obs_noise_std: float,
    warmup_steps: int,
    n_substeps: int,
    ramp_chunks: int,
    max_steps: int,
) -> dict[str, Any]:
    nx, ny, diameter = grid
    sponge_w, sponge_s = sponge
    probe_coords = None
    probe_fields = None
    if surface_angles_deg is not None and probe_layout == "surface":
        cx, cy = 0.20 * nx, 0.5 * (ny - 1)
        mask = cylinder_mask(nx, ny, cx, cy, 0.5 * diameter)
        x_max = nx - sponge_w - 2 if sponge_w > 0 else nx - 2
        probe_coords = cylinder_surface_probes(
            nx, ny, cx, cy, diameter, mask, angles_deg=surface_angles_deg, margin=1, x_max=x_max
        )
        probe_fields = ("pressure",)

    return dict(
        nx=nx, ny=ny, diameter=diameter, u_inlet=0.08, reynolds=reynolds,
        backend=backend, sponge_width=sponge_w, sponge_strength=sponge_s,
        smagorinsky_cs=smagorinsky_cs, probe_coords=probe_coords, probe_fields=probe_fields,
        probe_layout=probe_layout, history_len=history_len, include_prev_action=True,
        obs_noise_std=obs_noise_std, warmup_steps=warmup_steps,
        baseline_window=min(2000, warmup_steps), n_substeps=n_substeps,
        ramp_chunks=ramp_chunks, force_sample_stride=5, max_steps=max_steps,
    )


def run_train_afc_recurrent(
    *,
    policy: PolicyType = "gru",
    probe_layout: Literal["wake", "surface"] = "surface",
    surface_angles_deg: tuple[float, ...] | None = None,
    history_len: int = 1,
    obs_noise_std: float = 0.0,
    hidden_size: int = 64,
    num_envs: int = 16,
    rollout_steps: int = 40,
    reynolds: float = 100.0,
    smagorinsky_cs: float = 0.0,
    backend: str = "auto",
    total_timesteps: int = 25600,
    seed: int = 0,
    lr: float = 3e-4,
    anneal_lr: bool = True,
    update_epochs: int = 6,
    num_minibatches: int = 4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0,
    max_grad_norm: float = 0.5,
    target_kl: float | None = 0.03,
    eval_every_updates: int = 5,
    eval_phases: tuple[int, ...] = (0, 325, 650, 975),
    out_dir: str | Path = "outputs/afc_recurrent",
    export_fig: str | Path | None = None,
    grid: tuple[int, int, float] = (320, 128, 20.0),
    sponge: tuple[int, float] = (32, 0.5),
    warmup_steps: int = 8000,
    n_substeps: int = 100,
    ramp_chunks: int = 5,
    max_steps: int = 80,
    verbose: int = 1,
) -> dict[str, Any]:
    """Train GPU-Native Batched GRU-PPO or MLP-PPO and evaluate across shedding phases."""
    if policy not in ("gru", "mlp"):
        raise ValueError(f"policy must be 'gru' or 'mlp', got {policy!r}.")

    resolved_backend = resolve_backend(backend)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    max_phase = max(eval_phases) + (eval_phases[1] - eval_phases[0] if len(eval_phases) > 1 else 0)
    common_kw = _build_env_kwargs(
        grid=grid, sponge=sponge, reynolds=reynolds, smagorinsky_cs=smagorinsky_cs,
        backend=resolved_backend, probe_layout=probe_layout,
        surface_angles_deg=surface_angles_deg, history_len=history_len,
        obs_noise_std=obs_noise_std, warmup_steps=warmup_steps, n_substeps=n_substeps,
        ramp_chunks=ramp_chunks, max_steps=max_steps,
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

    agent: ActorCriticGRU | ActorCriticMLP = (
        ActorCriticGRU(obs_dim=obs_dim, hidden_size=hidden_size).to(device)
        if policy == "gru"
        else ActorCriticMLP(obs_dim=obs_dim, hidden=128).to(device)
    )
    optimizer = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)

    unc_cache: dict[int, dict[str, Any]] = {}
    unc_summary = evaluate_multiphase_single(eval_env, None, eval_phases, max_steps, unc_cache)

    buffers = {
        "obs": torch.zeros((rollout_steps, num_envs, obs_dim), dtype=torch.float32, device=device),
        "act": torch.zeros((rollout_steps, num_envs, 1), dtype=torch.float32, device=device),
        "logp": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "rew": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "done": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "val": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
        "ep_start": torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device),
    }
    hidden = agent.initial_hidden(num_envs, device) if isinstance(agent, ActorCriticGRU) else None
    next_ep_start = torch.ones(num_envs, dtype=torch.float32, device=device)

    batch_steps = num_envs * rollout_steps
    num_updates = max(1, (total_timesteps + batch_steps - 1) // batch_steps)
    actual_timesteps = num_updates * batch_steps
    curve: list[dict[str, float | int]] = []
    train_time_s = 0.0

    def _record_eval(step_num: int) -> dict[str, Any]:
        res = evaluate_multiphase_policy(eval_env, agent, device, eval_phases, max_steps, unc_cache)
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
            f"=== Batched {policy.upper()}-PPO ({probe_layout}, "
            f"n_probes={vec_env.probes.n_probes}, "
            f"h={history_len}, noise={obs_noise_std:g}) seed={seed} | Re={reynolds:g} "
            f"Cs={smagorinsky_cs:g} | B={num_envs} T={rollout_steps} steps={actual_timesteps} ==="
        )
    final_eval = _record_eval(0)

    global_step = 0
    for update in range(1, num_updates + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        if anneal_lr:
            frac = 1.0 - (update - 1.0) / max(1, num_updates)
            optimizer.param_groups[0]["lr"] = max(0.05 * lr, frac * lr)

        init_h = hidden.clone() if hidden is not None else None
        obs, hidden, next_ep_start, adv_buf, ret_buf = _collect_rollout(
            vec_env, agent, obs, hidden, next_ep_start, buffers,
            gamma=gamma, gae_lambda=gae_lambda,
        )
        global_step += batch_steps

        if isinstance(agent, ActorCriticGRU):
            assert init_h is not None
            _ppo_update_gru(
                agent, optimizer, buffers["obs"], buffers["act"], buffers["logp"],
                adv_buf, ret_buf, buffers["ep_start"], init_h,
                num_minibatches=num_minibatches, update_epochs=update_epochs,
                clip_coef=clip_coef, vf_coef=vf_coef, ent_coef=ent_coef,
                max_grad_norm=max_grad_norm, target_kl=target_kl,
            )
        else:
            _ppo_update_mlp(
                agent, optimizer, buffers["obs"].reshape(-1, obs_dim),
                buffers["act"].reshape(-1, 1), buffers["logp"].reshape(-1),
                adv_buf.reshape(-1), ret_buf.reshape(-1),
                num_minibatches=num_minibatches, update_epochs=update_epochs,
                clip_coef=clip_coef, vf_coef=vf_coef, ent_coef=ent_coef,
                max_grad_norm=max_grad_norm, target_kl=target_kl,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time_s += time.perf_counter() - t_start

        if update == num_updates or (eval_every_updates > 0 and update % eval_every_updates == 0):
            final_eval = _record_eval(global_step)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tag = f"{policy}_{probe_layout}_re{int(reynolds)}_n{obs_noise_std:g}_seed{seed}"
    ckpt_path = out_path / f"{tag}.pt"
    torch.save({
        "state_dict": agent.state_dict(), "policy": policy, "obs_dim": obs_dim,
        "hidden_size": hidden_size if policy == "gru" else 128,
        "probe_layout": probe_layout, "probe_fields": vec_env.probes.fields,
        "history_len": history_len, "obs_noise_std": obs_noise_std,
        "reynolds": reynolds, "smagorinsky_cs": smagorinsky_cs,
        "surface_angles_deg": surface_angles_deg,
    }, ckpt_path)

    if export_fig is not None:
        _export_single_run_figure(
            curve, Path(export_fig), f"{policy.upper()}-PPO ({probe_layout}, Re={reynolds:g})"
        )

    n_probes = int(vec_env.probes.n_probes)
    probe_fields_out = list(vec_env.probes.fields)
    vec_env.close()
    eval_env.close()

    result: dict[str, Any] = {
        "policy": policy, "probe_layout": probe_layout, "probe_fields": probe_fields_out,
        "n_probes": n_probes, "obs_dim": obs_dim, "history_len": int(history_len),
        "obs_noise_std": float(obs_noise_std), "seed": int(seed), "num_envs": int(num_envs),
        "rollout_steps": int(rollout_steps), "reynolds": float(reynolds),
        "smagorinsky_cs": float(smagorinsky_cs), "backend": resolved_backend,
        "device": str(device), "total_timesteps": int(actual_timesteps),
        "train_wall_time_s": float(train_time_s),
        "env_steps_per_sec": float(actual_timesteps / max(train_time_s, 1e-9)),
        "checkpoint_path": str(ckpt_path),
        "uncontrolled": unc_summary, "final_eval": final_eval, "curve": curve,
    }
    (out_path / f"{tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GPU-Native Batched GRU-PPO / MLP-PPO for Cylinder AFC."
    )
    p.add_argument("--policy", choices=("gru", "mlp"), default="gru")
    p.add_argument("--probe-layout", choices=("surface", "wake"), default="surface")
    p.add_argument("--history-len", type=int, default=1)
    p.add_argument("--obs-noise-std", type=float, default=0.0)
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=40)
    p.add_argument("--reynolds", type=float, default=100.0)
    p.add_argument("--smagorinsky-cs", type=float, default=0.0)
    p.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--total-timesteps", type=int, default=25600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--update-epochs", type=int, default=6)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--eval-every-updates", type=int, default=5)
    p.add_argument("--eval-phases", type=str, default="0,325,650,975")
    p.add_argument("--out-dir", type=str, default="outputs/afc_recurrent")
    p.add_argument("--export-fig", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    eval_phases = tuple(int(s) for s in args.eval_phases.split(",") if s.strip())
    res = run_train_afc_recurrent(
        policy=args.policy, probe_layout=args.probe_layout, history_len=args.history_len,
        obs_noise_std=args.obs_noise_std, hidden_size=args.hidden_size, num_envs=args.num_envs,
        rollout_steps=args.rollout_steps, reynolds=args.reynolds,
        smagorinsky_cs=args.smagorinsky_cs, backend=args.backend,
        total_timesteps=args.total_timesteps, seed=args.seed, lr=args.lr,
        update_epochs=args.update_epochs, num_minibatches=args.num_minibatches,
        target_kl=args.target_kl if args.target_kl > 0 else None,
        eval_every_updates=args.eval_every_updates, eval_phases=eval_phases,
        out_dir=args.out_dir, export_fig=args.export_fig,
    )
    fe = res["final_eval"]
    print(
        f"Done ({res['policy'].upper()} {res['probe_layout']}): "
        f"{res['train_wall_time_s']:.2f}s ({res['env_steps_per_sec']:.1f} env-steps/s) | "
        f"ret={fe['mean_return']:+.2f} Cd={fe['mean_drag_reduction_pct']:+.2f}% "
        f"Cl_rms={fe['mean_cl_rms_reduction_pct']:+.2f}% |a|={fe['mean_act_rms']:.3f}"
    )


if __name__ == "__main__":
    main()
