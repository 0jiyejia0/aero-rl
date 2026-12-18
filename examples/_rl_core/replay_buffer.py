"""Full-VRAM circular replay buffer for GPU-Native Batched off-policy RL."""

from __future__ import annotations

import torch


def resolve_real_next(
    next_tensor: torch.Tensor,
    final_tensor: torch.Tensor | None,
    done: torch.Tensor,
) -> torch.Tensor:
    """Replace SAME_STEP auto-reset slots with pre-reset final state for off-policy transitions."""
    if final_tensor is None or not bool(done.any()):
        return next_tensor
    return torch.where(done.unsqueeze(-1), final_tensor, next_tensor)


class VRAMReplayBuffer:
    """Pre-allocated GPU-resident circular replay buffer supporting standard & asymmetric critics.

    Stores ONLY ``terminated`` (never ``truncated``) in ``term`` so time-limit truncations
    continue bootstrapping future Q-values via ``final_obs_gpu`` / ``final_privileged_obs_gpu``.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        priv_dim: int = 0,
        act_dim: int = 1,
        device: torch.device | str = "cpu",
    ) -> None:
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.priv_dim = int(priv_dim)
        self.act_dim = int(act_dim)
        self.device = torch.device(device)

        dev = self.device
        self.obs = torch.zeros((self.capacity, self.obs_dim), dtype=torch.float32, device=dev)
        self.next_obs = torch.zeros_like(self.obs)
        self.act = torch.zeros((self.capacity, self.act_dim), dtype=torch.float32, device=dev)
        self.rew = torch.zeros(self.capacity, dtype=torch.float32, device=self.device)
        self.term = torch.zeros(self.capacity, dtype=torch.float32, device=self.device)

        self.priv_obs: torch.Tensor | None = None
        self.next_priv_obs: torch.Tensor | None = None
        if self.priv_dim > 0:
            self.priv_obs = torch.zeros(
                (self.capacity, self.priv_dim), dtype=torch.float32, device=self.device
            )
            self.next_priv_obs = torch.zeros_like(self.priv_obs)

        self.ptr = 0
        self.size = 0

    def add_batch(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        terminated: torch.Tensor,
        *,
        priv_obs: torch.Tensor | None = None,
        next_priv_obs: torch.Tensor | None = None,
    ) -> None:
        """Insert a batch of B transitions in O(1) tensor slices (handles ring wrap-around)."""
        b = int(obs.shape[0])
        if b == 0:
            return
        if b >= self.capacity:
            obs = obs[-self.capacity :]
            act = act[-self.capacity :]
            rew = rew[-self.capacity :]
            next_obs = next_obs[-self.capacity :]
            terminated = terminated[-self.capacity :]
            if priv_obs is not None and next_priv_obs is not None:
                priv_obs = priv_obs[-self.capacity :]
                next_priv_obs = next_priv_obs[-self.capacity :]
            b = self.capacity

        first = min(b, self.capacity - self.ptr)
        end = self.ptr + first
        self.obs[self.ptr : end] = obs[:first]
        self.act[self.ptr : end] = act[:first]
        self.rew[self.ptr : end] = rew[:first]
        self.next_obs[self.ptr : end] = next_obs[:first]
        self.term[self.ptr : end] = terminated[:first].to(dtype=torch.float32)
        if self.priv_obs is not None and self.next_priv_obs is not None:
            assert priv_obs is not None and next_priv_obs is not None
            self.priv_obs[self.ptr : end] = priv_obs[:first]
            self.next_priv_obs[self.ptr : end] = next_priv_obs[:first]

        rem = b - first
        if rem > 0:
            self.obs[:rem] = obs[first:]
            self.act[:rem] = act[first:]
            self.rew[:rem] = rew[first:]
            self.next_obs[:rem] = next_obs[first:]
            self.term[:rem] = terminated[first:].to(dtype=torch.float32)
            if self.priv_obs is not None and self.next_priv_obs is not None:
                assert priv_obs is not None and next_priv_obs is not None
                self.priv_obs[:rem] = priv_obs[first:]
                self.next_priv_obs[:rem] = next_priv_obs[first:]

        self.ptr = (self.ptr + b) % self.capacity
        self.size = min(self.capacity, self.size + b)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (int(batch_size),), device=self.device)
        batch: dict[str, torch.Tensor] = {
            "obs": self.obs[idx],
            "act": self.act[idx],
            "rew": self.rew[idx],
            "next_obs": self.next_obs[idx],
            "term": self.term[idx],
        }
        if self.priv_obs is not None and self.next_priv_obs is not None:
            batch["priv_obs"] = self.priv_obs[idx]
            batch["next_priv_obs"] = self.next_priv_obs[idx]
        return batch
