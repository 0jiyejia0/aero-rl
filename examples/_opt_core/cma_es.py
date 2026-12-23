"""Pure-NumPy Full-Covariance CMA-ES (Hansen 2016) with box-constraint handling.

Zero external dependencies beyond Python stdlib + NumPy. Implements exact (mu/mu_w, lambda)
log-weighted recombination, Cumulative Step-size Adaptation (CSA), Rank-1 + Rank-mu covariance
updates, periodic symmetric eigendecomposition with eigenvalue flooring, and quadratic boundary
penalization on box-clipped CFD evaluations.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


class CMAES:
    """Standard Hansen (2016) full-covariance CMA-ES with unified ask()/tell() API."""

    def __init__(
        self,
        dim: int,
        *,
        x0: ArrayLike | None = None,
        sigma0: float = 0.35,
        pop_size: int | None = None,
        bounds: tuple[float, float] = (-1.0, 1.0),
        maximize: bool = True,
        min_sigma: float = 1e-4,
        max_sigma: float = 1.5,
        include_x0_first: bool = True,
        seed: int = 0,
    ) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        lo, hi = float(bounds[0]), float(bounds[1])
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError(f"Invalid bounds {bounds!r}.")
        if not np.isfinite(sigma0) or sigma0 <= 0.0:
            raise ValueError(f"sigma0 must be finite and > 0, got {sigma0}.")

        self.dim = int(dim)
        self.low = lo
        self.high = hi
        self.maximize = bool(maximize)
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)
        self._include_x0_first = bool(include_x0_first)
        self._rng = np.random.default_rng(seed)

        # Population size and positive log-recombination weights (Hansen 2016 Table 1).
        default_lam = 4 + int(math.floor(3.0 * math.log(max(2, self.dim))))
        self.pop_size = default_lam if pop_size is None else int(pop_size)
        if self.pop_size < 4:
            raise ValueError(f"CMA-ES pop_size must be >= 4, got {self.pop_size}.")
        self.mu = self.pop_size // 2

        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / np.sum(raw_w)
        self.mu_eff = float(1.0 / np.sum(self.weights**2))

        # Adaptation constants (CSA + Rank-1 + Rank-mu).
        n = float(self.dim)
        self.c_sigma = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.d_sigma = (
            1.0
            + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0)
            + self.c_sigma
        )
        self.c_c = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.c_1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff),
        )
        # Exact expectation E||N(0, I_n)|| to O(n^-3).
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        if x0 is None:
            self.mean = np.full(self.dim, 0.5 * (lo + hi), dtype=np.float64)
        else:
            arr = np.asarray(x0, dtype=np.float64)
            if arr.shape != (self.dim,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"x0 must be finite with shape ({self.dim},), got {arr.shape}.")
            self.mean = np.clip(arr, lo, hi).copy()

        self.sigma = float(sigma0)
        self.p_sigma = np.zeros(self.dim, dtype=np.float64)
        self.p_c = np.zeros(self.dim, dtype=np.float64)
        self.cov = np.eye(self.dim, dtype=np.float64)
        self._eig_vecs = np.eye(self.dim, dtype=np.float64)
        self._eig_sqrt = np.ones(self.dim, dtype=np.float64)
        self._invsqrt_c = np.eye(self.dim, dtype=np.float64)
        eig_denom = 10.0 * n * max(self.c_1 + self.c_mu, 1e-6)
        self._eig_interval = max(1, int(math.floor(1.0 / eig_denom)))
        self._last_eig_gen = 0

        self.generation: int = 0
        self.eval_count: int = 0
        self.best_x: NDArray[np.float64] = self.mean.copy()
        self.best_value: float = -np.inf if self.maximize else np.inf
        self._pending_raw: NDArray[np.float64] | None = None
        self._pending_feas: NDArray[np.float64] | None = None

    def _update_eigensystem(self) -> None:
        self.cov = 0.5 * (self.cov + self.cov.T)
        eigvals, eigvecs = np.linalg.eigh(self.cov)
        # Floor eigenvalues strictly positive to guard against floating-point non-PSD drift.
        eigvals = np.maximum(eigvals, 1e-12)
        self._eig_sqrt = np.sqrt(eigvals)
        self._eig_vecs = eigvecs
        inv_sqrt = 1.0 / self._eig_sqrt
        self._invsqrt_c = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
        self._last_eig_gen = self.generation

    def ask(self, batch_size: int | None = None) -> NDArray[np.float64]:
        """Generate box-feasible candidates while retaining raw Gaussian draws for CMA updates."""
        n = self.pop_size if batch_size is None else int(batch_size)
        if n < 1:
            raise ValueError(f"batch_size must be >= 1, got {n}.")
        z = self._rng.standard_normal(size=(n, self.dim))
        # Transform z ~ N(0, I) via B * diag(sqrt(lambda)) * z = (z * eig_sqrt) @ B^T.
        ys = (z * self._eig_sqrt[None, :]) @ self._eig_vecs.T
        x_raw = self.mean[None, :] + self.sigma * ys
        if self.generation == 0 and self._include_x0_first:
            x_raw[0] = self.mean
        x_feas = np.clip(x_raw, self.low, self.high)
        self._pending_raw = x_raw
        self._pending_feas = x_feas
        return np.ascontiguousarray(x_feas, dtype=np.float64)

    def tell(self, xs: ArrayLike, values: ArrayLike) -> None:
        """Update mean, step-size sigma, evolution paths, and full covariance matrix."""
        x_arr = np.asarray(xs, dtype=np.float64)
        v_arr = np.asarray(values, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[1] != self.dim:
            raise ValueError(f"Expected xs shape (N, {self.dim}), got {x_arr.shape}.")
        if v_arr.ndim != 1 or v_arr.shape[0] != x_arr.shape[0]:
            raise ValueError(f"Expected values shape ({x_arr.shape[0]},), got {v_arr.shape}.")

        n_pts = int(v_arr.shape[0])
        self.eval_count += n_pts

        # Use paired raw Gaussian draws when tell() matches the immediately preceding ask().
        if (
            self._pending_raw is not None
            and self._pending_feas is not None
            and self._pending_feas.shape == x_arr.shape
            and np.allclose(self._pending_feas, x_arr, atol=1e-12)
        ):
            x_raw = self._pending_raw
        else:
            x_raw = x_arr
        self._pending_raw = None
        self._pending_feas = None

        signed = v_arr if self.maximize else -v_arr
        finite = np.isfinite(signed)
        if not np.any(finite):
            self.generation += 1
            return

        # Update feasible incumbent using true unpenalized objective values.
        best_idx = int(np.argmax(np.where(finite, signed, -np.inf)))
        cand_best_val = float(v_arr[best_idx])
        improved = (
            (cand_best_val > self.best_value)
            if self.maximize
            else (cand_best_val < self.best_value)
        )
        if improved:
            self.best_value = cand_best_val
            self.best_x = np.clip(x_arr[best_idx], self.low, self.high).copy()

        # Soft quadratic box penalty scaled to objective spread discourages out-of-box drift.
        valid_s = signed[finite]
        spread = float(np.percentile(valid_s, 75) - np.percentile(valid_s, 25))
        if spread < 1e-8:
            spread = max(float(np.std(valid_s)), 1.0)
        box_err2 = np.sum((x_raw - x_arr) ** 2, axis=1)
        penalized = np.where(finite, signed - (2.0 * spread) * box_err2, -np.inf)

        # Rank descending (best first) and recombine top-mu points.
        order = np.argsort(penalized)[::-1]
        mu_use = min(self.mu, n_pts)
        w = self.weights[:mu_use]
        if mu_use < self.mu:
            w = w / np.sum(w)

        top_raw = x_raw[order[:mu_use]]
        old_mean = self.mean.copy()
        new_mean = w @ top_raw
        # Keep mean inside box so high-dimensional boundary optima remain well-conditioned.
        new_mean = np.clip(new_mean, self.low, self.high)
        y_w = (new_mean - old_mean) / max(self.sigma, 1e-12)
        self.mean = new_mean

        # Cumulative step-size adaptation (CSA).
        c_inv_yw = self._invsqrt_c @ y_w
        self.p_sigma = (
            (1.0 - self.c_sigma) * self.p_sigma
            + math.sqrt(self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff) * c_inv_yw
        )
        norm_ps = float(np.linalg.norm(self.p_sigma))

        # Stall indicator h_sigma prevents premature covariance inflation during rapid sigma growth.
        gen_next = self.generation + 1
        h_thresh = (1.4 + 2.0 / (float(self.dim) + 1.0)) * self.chi_n
        denom_ps = math.sqrt(max(1e-12, 1.0 - (1.0 - self.c_sigma) ** (2 * gen_next)))
        h_sigma = 1.0 if (norm_ps / denom_ps) < h_thresh else 0.0

        self.p_c = (
            (1.0 - self.c_c) * self.p_c
            + h_sigma * math.sqrt(self.c_c * (2.0 - self.c_c) * self.mu_eff) * y_w
        )

        # Rank-1 + Rank-mu covariance update with exact delta(h_sigma) compensation.
        y_sel = (top_raw - old_mean[None, :]) / max(self.sigma, 1e-12)
        rank_mu = (y_sel.T * w[None, :]) @ y_sel
        delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c)
        self.cov = (
            (1.0 - self.c_1 - self.c_mu + self.c_1 * delta_h) * self.cov
            + self.c_1 * np.outer(self.p_c, self.p_c)
            + self.c_mu * rank_mu
        )

        # Step-size update with gentle clamping to avoid numerical underflow/overflow.
        step_exp = (self.c_sigma / self.d_sigma) * (norm_ps / self.chi_n - 1.0)
        new_sigma = self.sigma * math.exp(float(np.clip(step_exp, -1.5, 1.5)))
        self.sigma = float(np.clip(new_sigma, self.min_sigma, self.max_sigma))

        self.generation = gen_next
        if self.generation - self._last_eig_gen >= self._eig_interval:
            self._update_eigensystem()
