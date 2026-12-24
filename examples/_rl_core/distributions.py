"""Bounded action distributions, VRAM return normalization, and exact reflection operators."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch.distributions import Beta, Normal

_PARITY_BY_FIELD: dict[str, float] = {
    "pressure": 1.0,
    "ux": 1.0,
    "uy": -1.0,
    "uz": 1.0,
    "vorticity": -1.0,
}


class TanhNormal:
    """Tanh-squashed Gaussian with numerically stable Jacobian log-probability.

    Avoids inverse-tanh (`atanh(+-1)`) numerical blowup by computing log-probabilities directly
    from pre-tanh samples ``u``:
        log pi(a|s) = log N(u; mu, sigma) - sum_d 2 * (log(2) - u_d - softplus(-2 * u_d)).
    """

    def __init__(self, loc: torch.Tensor, scale: torch.Tensor) -> None:
        self.loc = loc
        self.scale = scale
        self._base = Normal(loc, scale)

    def sample_with_pre_tanh(self) -> tuple[torch.Tensor, torch.Tensor]:
        u = self._base.sample()
        return torch.tanh(u), u

    def rsample_with_pre_tanh(self) -> tuple[torch.Tensor, torch.Tensor]:
        u = self._base.rsample()
        return torch.tanh(u), u

    def log_prob_from_pre_tanh(self, u: torch.Tensor) -> torch.Tensor:
        base_lp = self._base.log_prob(u)
        # Exact identity: log(1 - tanh(u)^2) = 2 * (log(2) - u - softplus(-2u)).
        log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        return (base_lp - log_det).sum(dim=-1)

    def log_prob(self, action: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        clamped = torch.clamp(action, -1.0 + eps, 1.0 - eps)
        return self.log_prob_from_pre_tanh(torch.atanh(clamped))

    def entropy_estimate(self) -> torch.Tensor:
        """Differentiable unbiased Monte-Carlo entropy estimate H(pi) = E[-log pi(a|s)]."""
        _, u = self.rsample_with_pre_tanh()
        return -self.log_prob_from_pre_tanh(u)

    def mode(self) -> torch.Tensor:
        return torch.tanh(self.loc)


class ScaledBeta:
    """Bounded Beta distribution linearly mapped from (0, 1) to [-1, 1].

    Uses concentrations alpha, beta = softplus(raw) + 1 >= 1 so density stays finite at +-1.
    Rollout buffers store the pre-affine sample z in (0, 1) to avoid boundary clamping drift.
    """

    def __init__(self, raw_alpha: torch.Tensor, raw_beta: torch.Tensor) -> None:
        self.alpha = F.softplus(raw_alpha) + 1.0
        self.beta = F.softplus(raw_beta) + 1.0
        self._base = Beta(self.alpha, self.beta)

    def sample_with_pre_tanh(self) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.clamp(self._base.sample(), 1e-6, 1.0 - 1e-6)
        return 2.0 * z - 1.0, z

    def rsample_with_pre_tanh(self) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.clamp(self._base.rsample(), 1e-6, 1.0 - 1e-6)
        return 2.0 * z - 1.0, z

    def log_prob_from_pre_tanh(self, z: torch.Tensor) -> torch.Tensor:
        z_safe = torch.clamp(z, 1e-6, 1.0 - 1e-6)
        return (self._base.log_prob(z_safe) - math.log(2.0)).sum(dim=-1)

    def entropy_estimate(self) -> torch.Tensor:
        return (self._base.entropy() + math.log(2.0)).sum(dim=-1)

    def mode(self) -> torch.Tensor:
        mean_z = self.alpha / (self.alpha + self.beta)
        return 2.0 * mean_z - 1.0


class RunningReturnNormalizer:
    """VRAM-resident return-std reward scaler (never shifts reward mean).

    Tracks running variance of discounted returns across B vectorized environments and scales
    rewards by ``1 / sqrt(var + eps)`` so terminal/zero-reward semantics stay intact across
    regimes with vastly different reward magnitudes (Re=100, Re=800 LES, stalled airfoil).
    """

    def __init__(
        self,
        num_envs: int,
        gamma: float = 0.99,
        eps: float = 1e-8,
        clip: float | None = 10.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_envs = int(num_envs)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.clip = None if clip is None else float(clip)
        self.device = torch.device(device)
        self.returns = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.count: float = 1e-4
        self.mean: float = 0.0
        self.var: float = 1.0

    def reset(self) -> None:
        self.returns.zero_()

    @torch.no_grad()
    def _update_moments(self, batch: torch.Tensor) -> None:
        b_cnt = float(batch.numel())
        if b_cnt <= 0.0:
            return
        b_mean = float(batch.mean().item())
        b_var = float(batch.var(unbiased=False).item())
        delta = b_mean - self.mean
        tot_cnt = self.count + b_cnt
        new_mean = self.mean + delta * (b_cnt / tot_cnt)
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        m2 = m_a + m_b + (delta * delta) * self.count * b_cnt / tot_cnt
        self.mean = new_mean
        self.var = m2 / tot_cnt
        self.count = tot_cnt

    @torch.no_grad()
    def normalize(self, rewards: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """Update discounted return tracker and return std-scaled rewards (zero mean shift)."""
        self.returns.mul_(self.gamma).add_(rewards)
        self._update_moments(self.returns)
        self.returns.mul_(1.0 - dones.to(dtype=torch.float32))
        scale = 1.0 / math.sqrt(self.var + self.eps)
        out = rewards * scale
        if self.clip is not None:
            out = torch.clamp(out, -self.clip, self.clip)
        return out


class ReflectionOp:
    """Exact involutive reflection operator (P^2 = I on obs, T_a^2 = I on actions)."""

    def __init__(
        self,
        perm: NDArray[np.int64],
        sign: NDArray[np.float32],
        *,
        action_perm: NDArray[np.int64] | list[int] | tuple[int, ...] | None = None,
        action_sign: NDArray[np.float32] | list[float] | tuple[float, ...] | None = None,
    ) -> None:
        perm_arr = np.asarray(perm, dtype=np.int64)
        sign_arr = np.asarray(sign, dtype=np.float32)
        if perm_arr.ndim != 1 or sign_arr.shape != perm_arr.shape:
            raise ValueError(
                f"perm and sign must be 1D arrays of matching shape, got "
                f"{perm_arr.shape} and {sign_arr.shape}."
            )
        dim = int(perm_arr.size)
        if not np.array_equal(perm_arr[perm_arr], np.arange(dim, dtype=np.int64)):
            raise ValueError("Reflection permutation is not an exact involution (perm[perm] != I).")
        if not np.allclose(sign_arr * sign_arr[perm_arr], 1.0, atol=1e-6):
            raise ValueError("Reflection parity signs violate exact involution (P^2 != I).")

        # Action involution T_a (default: 1D odd parity a -> -a for backward compatibility).
        if action_perm is None and action_sign is None:
            ap_arr = np.array([0], dtype=np.int64)
            as_arr = np.array([-1.0], dtype=np.float32)
        elif action_perm is None:
            as_arr = np.asarray(action_sign, dtype=np.float32)
            ap_arr = np.arange(as_arr.size, dtype=np.int64)
        elif action_sign is None:
            ap_arr = np.asarray(action_perm, dtype=np.int64)
            as_arr = np.full(ap_arr.size, -1.0, dtype=np.float32)
        else:
            ap_arr = np.asarray(action_perm, dtype=np.int64)
            as_arr = np.asarray(action_sign, dtype=np.float32)

        if ap_arr.ndim != 1 or ap_arr.size < 1 or as_arr.shape != ap_arr.shape:
            raise ValueError(
                f"action_perm and action_sign must be non-empty 1D arrays of matching shape, "
                f"got {ap_arr.shape} and {as_arr.shape}."
            )
        act_dim = int(ap_arr.size)
        if not np.array_equal(ap_arr[ap_arr], np.arange(act_dim, dtype=np.int64)):
            raise ValueError("Action reflection permutation is not an involution (T_a^2 != I).")
        if not np.allclose(np.abs(as_arr), 1.0, atol=1e-6) or not np.allclose(
            as_arr * as_arr[ap_arr], 1.0, atol=1e-6
        ):
            raise ValueError("Action reflection signs must be +-1 and satisfy T_a^2 = I.")

        self.dim = dim
        self.action_dim = act_dim
        self.perm_np = perm_arr.copy()
        self.sign_np = sign_arr.copy()
        self.action_perm_np = ap_arr.copy()
        self.action_sign_np = as_arr.copy()
        self._cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
        self._act_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_action_tensors(
        self, dev: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cached = self._act_cache.get(dev)
        if cached is None:
            ap_t = torch.as_tensor(self.action_perm_np, dtype=torch.long, device=dev)
            as_t = torch.as_tensor(self.action_sign_np, dtype=torch.float32, device=dev)
            flip_t = as_t < 0.0
            cached = (ap_t, as_t, flip_t)
            self._act_cache[dev] = cached
        return cached

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Apply P along the last feature dimension of ``x`` (supports 1D/2D/3D tensors)."""
        if x.shape[-1] != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got tensor shape {tuple(x.shape)}.")
        dev = x.device
        cached = self._cache.get(dev)
        if cached is None:
            perm_t = torch.as_tensor(self.perm_np, dtype=torch.long, device=dev)
            sign_t = torch.as_tensor(self.sign_np, dtype=torch.float32, device=dev)
            cached = (perm_t, sign_t)
            self._cache[dev] = cached
        perm_t, sign_t = cached
        return x.index_select(-1, perm_t) * sign_t

    def apply_action(self, a: torch.Tensor) -> torch.Tensor:
        """Apply action involution T_a(a) = a[..., action_perm] * action_sign."""
        if a.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action dim {self.action_dim}, got tensor shape {tuple(a.shape)}."
            )
        ap_t, as_t, _ = self._get_action_tensors(a.device)
        return a.index_select(-1, ap_t) * as_t

    def apply_action_perm(self, x: torch.Tensor) -> torch.Tensor:
        """Apply action index permutation only (for strictly positive even parameters like std)."""
        if x.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action dim {self.action_dim}, got tensor shape {tuple(x.shape)}."
            )
        ap_t, _, _ = self._get_action_tensors(x.device)
        return x.index_select(-1, ap_t)

    def apply_beta_action(
        self, raw_a: torch.Tensor, raw_b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform ScaledBeta concentration logits under T_a (swap alpha/beta where sign=-1)."""
        if raw_a.shape[-1] != self.action_dim or raw_b.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action dim {self.action_dim}, got {tuple(raw_a.shape)} / "
                f"{tuple(raw_b.shape)}."
            )
        ap_t, _, flip_t = self._get_action_tensors(raw_a.device)
        a_p = raw_a.index_select(-1, ap_t)
        b_p = raw_b.index_select(-1, ap_t)
        return torch.where(flip_t, b_p, a_p), torch.where(flip_t, a_p, b_p)

    def apply_np(self, x: NDArray[np.floating]) -> NDArray[np.float32]:
        arr = np.asarray(x, dtype=np.float32)
        return arr[..., self.perm_np] * self.sign_np


def build_cylinder_reflection_op(
    probes: Any,
    ny: int,
    history_len: int = 1,
    include_prev_action: bool = True,
) -> ReflectionOp:
    """Build exact up-down mirror involution P from ProbeArray coordinates and field parities.

    Maps each probe ``(y, x)`` to ``(ny - 1 - y, x)``, assigning even parity (+1) to
    ``pressure``/``ux`` and odd parity (-1) to ``uy``/``vorticity``/``prev_action``.
    """
    if int(ny) < 2 or int(history_len) < 1:
        raise ValueError(f"ny must be >= 2 and history_len >= 1, got ({ny}, {history_len}).")

    coords = np.asarray(probes.coords, dtype=np.int64)
    m = int(coords.shape[0])
    coord_to_idx = {(int(y), int(x)): idx for idx, (y, x) in enumerate(coords)}
    mirror_idx = np.empty(m, dtype=np.int64)
    for idx, (y, x) in enumerate(coords):
        mirror_pt = (int(ny) - 1 - int(y), int(x))
        if mirror_pt not in coord_to_idx:
            raise ValueError(
                f"Probe {idx} at ({int(y)}, {int(x)}) has no vertical mirror at {mirror_pt} "
                f"for ny={ny}."
            )
        mirror_idx[idx] = coord_to_idx[mirror_pt]

    fields = tuple(probes.fields)
    n_feat = len(fields) * m
    perm_frame = np.empty(n_feat, dtype=np.int64)
    sign_frame = np.empty(n_feat, dtype=np.float32)
    for ch_idx, field in enumerate(fields):
        if field not in _PARITY_BY_FIELD:
            raise ValueError(f"Unknown probe field {field!r} for reflection parity.")
        base = ch_idx * m
        perm_frame[base : base + m] = base + mirror_idx
        sign_frame[base : base + m] = _PARITY_BY_FIELD[field]

    h_len = int(history_len)
    total_dim = h_len * n_feat + (1 if include_prev_action else 0)
    perm = np.empty(total_dim, dtype=np.int64)
    sign = np.empty(total_dim, dtype=np.float32)
    for h in range(h_len):
        off = h * n_feat
        perm[off : off + n_feat] = off + perm_frame
        sign[off : off + n_feat] = sign_frame
    if include_prev_action:
        perm[-1] = total_dim - 1
        sign[-1] = -1.0

    return ReflectionOp(perm, sign)


def build_sphere3d_y_reflection_op(
    probes: Any,
    ny: int,
    history_len: int = 1,
    include_prev_action: bool = True,
) -> ReflectionOp:
    """Build exact y-mirror involution for Sphere3DAFCEnv: (a_y, a_z) -> (-a_y, +a_z).

    Maps each 3D probe ``(z, y, x)`` to ``(z, ny - 1 - y, x)``, assigning even parity (+1) to
    ``pressure``/``ux``/``uz``/``a_z`` and odd parity (-1) to ``uy``/``a_y``.
    """
    if int(ny) < 2 or int(history_len) < 1:
        raise ValueError(f"ny must be >= 2 and history_len >= 1, got ({ny}, {history_len}).")

    coords = np.asarray(probes.coords, dtype=np.int64)
    m = int(coords.shape[0])
    coord_to_idx = {(int(z), int(y), int(x)): idx for idx, (z, y, x) in enumerate(coords)}
    mirror_idx = np.empty(m, dtype=np.int64)
    for idx, (z, y, x) in enumerate(coords):
        mirror_pt = (int(z), int(ny) - 1 - int(y), int(x))
        if mirror_pt not in coord_to_idx:
            raise ValueError(
                f"3D Probe {idx} at ({int(z)}, {int(y)}, {int(x)}) has no y-mirror at "
                f"{mirror_pt} for ny={ny}."
            )
        mirror_idx[idx] = coord_to_idx[mirror_pt]

    fields = tuple(probes.fields)
    n_feat = len(fields) * m
    perm_frame = np.empty(n_feat, dtype=np.int64)
    sign_frame = np.empty(n_feat, dtype=np.float32)
    for ch_idx, field in enumerate(fields):
        if field not in _PARITY_BY_FIELD:
            raise ValueError(f"Unknown 3D probe field {field!r} for y-reflection parity.")
        base = ch_idx * m
        perm_frame[base : base + m] = base + mirror_idx
        sign_frame[base : base + m] = _PARITY_BY_FIELD[field]

    h_len = int(history_len)
    total_dim = h_len * n_feat + (2 if include_prev_action else 0)
    perm = np.empty(total_dim, dtype=np.int64)
    sign = np.empty(total_dim, dtype=np.float32)
    for h in range(h_len):
        off = h * n_feat
        perm[off : off + n_feat] = off + perm_frame
        sign[off : off + n_feat] = sign_frame
    if include_prev_action:
        perm[-2] = total_dim - 2
        perm[-1] = total_dim - 1
        sign[-2] = -1.0  # a_y flips under y -> ny - 1 - y
        sign[-1] = 1.0   # a_z is invariant under y -> ny - 1 - y

    return ReflectionOp(
        perm,
        sign,
        action_perm=np.array([0, 1], dtype=np.int64),
        action_sign=np.array([-1.0, 1.0], dtype=np.float32),
    )
