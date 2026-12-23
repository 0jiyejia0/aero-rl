"""Pure-NumPy Diagonal Cross-Entropy Method (CEM) with unified ask()/tell() interface."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


class DiagonalCEM:
    """Rank-weighted elitist diagonal-covariance CEM over box-constrained design spaces."""

    def __init__(
        self,
        dim: int,
        *,
        pop_size: int = 16,
        elite_k: int | None = None,
        x0: ArrayLike | None = None,
        init_std: float = 0.55,
        min_std: float = 0.08,
        max_std: float = 0.75,
        alpha_mean: float = 0.80,
        alpha_std: float = 0.55,
        bounds: tuple[float, float] = (-1.0, 1.0),
        maximize: bool = True,
        include_x0_first: bool = True,
        seed: int = 0,
    ) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        if pop_size < 2:
            raise ValueError(f"pop_size must be >= 2, got {pop_size}.")
        lo, hi = float(bounds[0]), float(bounds[1])
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError(f"Invalid bounds {bounds!r}.")
        self.dim = int(dim)
        self.pop_size = int(pop_size)
        self.elite_k = max(2, pop_size // 3) if elite_k is None else int(elite_k)
        if not (1 <= self.elite_k <= self.pop_size):
            raise ValueError(f"elite_k must be in [1, {self.pop_size}], got {self.elite_k}.")

        self.low = lo
        self.high = hi
        self.maximize = bool(maximize)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.alpha_mean = float(alpha_mean)
        self.alpha_std = float(alpha_std)
        self._include_x0_first = bool(include_x0_first)
        self._rng = np.random.default_rng(seed)

        if x0 is None:
            self.mean = np.full(self.dim, 0.5 * (lo + hi), dtype=np.float64)
        else:
            arr = np.asarray(x0, dtype=np.float64)
            if arr.shape != (self.dim,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"x0 must be finite with shape ({self.dim},), got {arr.shape}.")
            self.mean = np.clip(arr, lo, hi).copy()
        self.std = np.full(self.dim, float(init_std), dtype=np.float64)

        self.generation: int = 0
        self.eval_count: int = 0
        self.best_x: NDArray[np.float64] = self.mean.copy()
        self.best_value: float = -np.inf if self.maximize else np.inf

    def ask(self, batch_size: int | None = None) -> NDArray[np.float64]:
        """Sample a candidate batch of shape (batch_size, dim) strictly inside [low, high]."""
        n = self.pop_size if batch_size is None else int(batch_size)
        if n < 1:
            raise ValueError(f"batch_size must be >= 1, got {n}.")
        if self.generation == 0:
            # Spread initial generation cleanly across the box (with x0 anchored in slot 0).
            span = self.high - self.low
            lo_init = self.low + 0.05 * span
            hi_init = self.high - 0.05 * span
            pop = self._rng.uniform(lo_init, hi_init, size=(n, self.dim))
            if self._include_x0_first:
                pop[0] = self.mean
            return np.ascontiguousarray(np.clip(pop, self.low, self.high), dtype=np.float64)

        pop = self._rng.normal(loc=self.mean[None, :], scale=self.std[None, :], size=(n, self.dim))
        return np.ascontiguousarray(np.clip(pop, self.low, self.high), dtype=np.float64)

    def tell(self, xs: ArrayLike, values: ArrayLike) -> None:
        """Update diagonal mean and std from evaluated candidate pairs (xs, values)."""
        x_arr = np.asarray(xs, dtype=np.float64)
        v_arr = np.asarray(values, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[1] != self.dim:
            raise ValueError(f"Expected xs shape (N, {self.dim}), got {x_arr.shape}.")
        if v_arr.ndim != 1 or v_arr.shape[0] != x_arr.shape[0]:
            raise ValueError(f"Expected values shape ({x_arr.shape[0]},), got {v_arr.shape}.")

        self.eval_count += int(v_arr.shape[0])
        signed = v_arr if self.maximize else -v_arr
        finite = np.isfinite(signed)
        if not np.any(finite):
            self.generation += 1
            return

        # Track overall incumbent on finite objective values.
        best_idx = int(np.argmax(np.where(finite, signed, -np.inf)))
        cand_best_val = float(v_arr[best_idx])
        improved = (
            (cand_best_val > self.best_value)
            if self.maximize
            else (cand_best_val < self.best_value)
        )
        if improved:
            self.best_value = cand_best_val
            self.best_x = x_arr[best_idx].copy()

        # Pool valid batch points with incumbent anchor so elites never regress catastrophically.
        pool_x = x_arr[finite]
        pool_s = signed[finite]
        best_s = self.best_value if self.maximize else -self.best_value
        if np.isfinite(best_s):
            pool_x = np.vstack([pool_x, self.best_x[None, :]])
            pool_s = np.concatenate([pool_s, np.array([best_s], dtype=np.float64)])

        k_use = min(self.elite_k, int(pool_s.shape[0]))
        top_idx = np.argsort(pool_s)[-k_use:]
        elites = pool_x[top_idx]

        # Linear rank weights give higher leverage to top elites while preserving diversity.
        weights = np.arange(1, k_use + 1, dtype=np.float64)
        weights /= weights.sum()
        w_mean = weights @ elites
        if k_use > 1:
            w_var = weights @ ((elites - w_mean[None, :]) ** 2)
            w_std = np.sqrt(np.maximum(w_var, 0.0))
        else:
            w_std = self.std.copy()

        self.mean = np.clip(
            self.alpha_mean * w_mean + (1.0 - self.alpha_mean) * self.mean,
            self.low,
            self.high,
        )
        self.std = np.clip(
            self.alpha_std * w_std + (1.0 - self.alpha_std) * self.std,
            self.min_std,
            self.max_std,
        )
        self.generation += 1
