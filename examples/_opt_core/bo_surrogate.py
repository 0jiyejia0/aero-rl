"""Pure-NumPy Matérn-5/2 Gaussian Process Bayesian Optimizer (GP-BO).

Zero external dependencies beyond Python stdlib + NumPy (no scipy, botorch, or torch).
Features Abramowitz-Stegun 7.1.26 vectorized erf (< 1.5e-7 error), adaptive-jitter Cholesky,
pure-NumPy marginal log-likelihood hyperparameter tuning (isotropic -> ARD Matérn-5/2),
Expected Improvement (EI) / UCB acquisition optimization with multi-start local refinement,
and Kriging-Believer batch support (q >= 1).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

Acquisition = Literal["ei", "ucb"]

_SQRT5 = math.sqrt(5.0)
_SQRT2 = math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_2PI = math.log(2.0 * math.pi)


def erf_approx(x: ArrayLike) -> NDArray[np.float64]:
    """Vectorized pure-NumPy error function via Abramowitz & Stegun 7.1.26 (max err < 1.5e-7)."""
    arr = np.asarray(x, dtype=np.float64)
    sign = np.sign(arr)
    ax = np.abs(arr)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (
        ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592)
        * t
    )
    return sign * (1.0 - poly * np.exp(-(ax * ax)))


def normal_cdf(z: ArrayLike) -> NDArray[np.float64]:
    """Vectorized pure-NumPy standard normal CDF Phi(z)."""
    return 0.5 * (1.0 + erf_approx(np.asarray(z, dtype=np.float64) / _SQRT2))


def _latin_hypercube(
    n: int, dim: int, low: float, high: float, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Generate stratified Latin Hypercube samples of shape (n, dim) in [low, high]."""
    out = np.empty((n, dim), dtype=np.float64)
    u = rng.uniform(0.0, 1.0, size=(n, dim))
    for d in range(dim):
        perm = rng.permutation(n)
        out[:, d] = low + (high - low) * ((perm + u[:, d]) / float(n))
    return out


def _matern52_kernel(
    x1: NDArray[np.float64],
    x2: NDArray[np.float64],
    lengthscales: NDArray[np.float64],
    signal_var: float,
) -> NDArray[np.float64]:
    """Evaluate ARD Matérn-5/2 covariance matrix K(x1, x2) of shape (N1, N2)."""
    s1 = x1 / lengthscales[None, :]
    s2 = x2 / lengthscales[None, :]
    diff = s1[:, None, :] - s2[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    r = np.sqrt(np.maximum(r2, 1e-18))
    sr = _SQRT5 * r
    return signal_var * (1.0 + sr + (5.0 / 3.0) * r2) * np.exp(-sr)


def _cholesky_with_jitter(k_mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Factor symmetric PSD matrix K = L L^T with escalating diagonal jitter fallback."""
    n = k_mat.shape[0]
    eye = np.eye(n, dtype=np.float64)
    for jitter in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        try:
            return np.linalg.cholesky(k_mat + jitter * eye)
        except np.linalg.LinAlgError:
            continue
    eigvals, eigvecs = np.linalg.eigh(0.5 * (k_mat + k_mat.T))
    repaired = (eigvecs * np.maximum(eigvals, 1e-3)[None, :]) @ eigvecs.T
    return np.linalg.cholesky(repaired)


def _solve_cholesky(chol: NDArray[np.float64], rhs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve (L L^T) x = rhs using two triangular linear solves."""
    y = np.linalg.solve(chol, rhs)
    return np.linalg.solve(chol.T, y)


class GPBayesianOptimizer:
    """Pure-NumPy Matérn-5/2 GP Bayesian Optimizer with unified ask()/tell() interface."""

    def __init__(
        self,
        dim: int,
        *,
        x0: ArrayLike | None = None,
        n_init: int | None = None,
        init_radius: float = 1.0,
        bounds: tuple[float, float] = (-1.0, 1.0),
        acquisition: Acquisition = "ei",
        xi: float = 0.01,
        ucb_beta: float = 2.0,
        n_candidates: int = 2048,
        maximize: bool = True,
        seed: int = 0,
    ) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        if acquisition not in ("ei", "ucb"):
            raise ValueError(f"Unknown acquisition {acquisition!r}; expected 'ei' or 'ucb'.")
        lo, hi = float(bounds[0]), float(bounds[1])
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError(f"Invalid bounds {bounds!r}.")

        self.dim = int(dim)
        self.low = lo
        self.high = hi
        self.acquisition: Acquisition = acquisition
        self.xi = float(xi)
        self.ucb_beta = float(ucb_beta)
        self.n_candidates = int(n_candidates)
        self.maximize = bool(maximize)
        self._rng = np.random.default_rng(seed)

        self.n_init = max(8, min(24, 2 * self.dim)) if n_init is None else int(n_init)
        if x0 is None:
            self._x0 = np.full(self.dim, 0.5 * (lo + hi), dtype=np.float64)
        else:
            arr = np.asarray(x0, dtype=np.float64)
            if arr.shape != (self.dim,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"x0 must be finite with shape ({self.dim},), got {arr.shape}.")
            self._x0 = np.clip(arr, lo, hi).copy()

        # Pre-generate stratified LHS warmup queue (slot 0 anchored at x0).
        r_init = float(np.clip(init_radius, 0.1, 1.0))
        half_span = 0.5 * (hi - lo) * r_init
        lo_i = np.clip(self._x0 - half_span, lo, hi)
        hi_i = np.clip(self._x0 + half_span, lo, hi)
        u_lhs = _latin_hypercube(self.n_init, self.dim, 0.0, 1.0, self._rng)
        self._init_queue = lo_i[None, :] + u_lhs * (hi_i - lo_i)[None, :]
        self._init_queue[0] = self._x0
        self._init_cursor = 0

        self._xs: list[NDArray[np.float64]] = []
        self._ys: list[float] = []  # Stored in internal maximization sign.
        self._raw_ys: list[float] = []

        # Fitted GP hyperparameters (in normalized [0, 1]^D input and z-scored target space).
        self._lengthscales = np.full(self.dim, 0.5, dtype=np.float64)
        self._signal_var = 1.0
        self._noise_var = 1e-3
        self._fit_every = 2
        self._last_fit_n = -1

        self.eval_count: int = 0
        self.best_x: NDArray[np.float64] = self._x0.copy()
        self.best_value: float = -np.inf if self.maximize else np.inf

    def _to_unit(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (x - self.low) / (self.high - self.low)

    def _mll(
        self,
        x_u: NDArray[np.float64],
        y_z: NDArray[np.float64],
        lengthscales: NDArray[np.float64],
        signal_var: float,
        noise_var: float,
    ) -> float:
        n = x_u.shape[0]
        k_mat = _matern52_kernel(x_u, x_u, lengthscales, signal_var)
        k_mat[np.diag_indices(n)] += noise_var
        try:
            chol = np.linalg.cholesky(k_mat + 1e-7 * np.eye(n, dtype=np.float64))
        except np.linalg.LinAlgError:
            return -1e30
        alpha = _solve_cholesky(chol, y_z)
        log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
        mll = -0.5 * float(y_z @ alpha) - 0.5 * log_det - 0.5 * n * _LOG_2PI
        # Mild log-normal prior prevents degenerate lengthscale or noise collapse on small N.
        log_ls = np.log(lengthscales)
        prior = -0.05 * float(np.sum((log_ls + 0.5) ** 2)) - 0.05 * (math.log(noise_var) + 6.0) ** 2
        return mll + prior

    def _fit_hyperparameters(self, x_u: NDArray[np.float64], y_z: NDArray[np.float64]) -> None:
        n = x_u.shape[0]
        use_ard = n >= max(16, 2 * self.dim + 4)

        # Coarse isotropic grid search over lengthscale and noise variance.
        best_val = -1e30
        best_ls = float(np.median(self._lengthscales))
        best_nv = self._noise_var
        for ls in (0.15, 0.30, 0.55, 1.0, 1.8):
            ls_vec = np.full(self.dim, ls, dtype=np.float64)
            for nv in (1e-4, 2e-3, 2e-2):
                val = self._mll(x_u, y_z, ls_vec, 1.0, nv)
                if val > best_val:
                    best_val, best_ls, best_nv = val, ls, nv

        ls_vec = np.full(self.dim, best_ls, dtype=np.float64)
        if use_ard:
            # Pure-NumPy coordinate pattern search over per-axis log lengthscales (ARD).
            cur_val = self._mll(x_u, y_z, self._lengthscales, 1.0, best_nv)
            if cur_val > best_val:
                ls_vec = self._lengthscales.copy()
                best_val = cur_val
            for step in (0.45, 0.20):
                for d in range(self.dim):
                    orig = ls_vec[d]
                    for mult in (math.exp(step), math.exp(-step)):
                        cand = float(np.clip(orig * mult, 0.06, 4.0))
                        ls_vec[d] = cand
                        val = self._mll(x_u, y_z, ls_vec, 1.0, best_nv)
                        if val > best_val:
                            best_val = val
                            orig = cand
                        else:
                            ls_vec[d] = orig

        self._lengthscales = ls_vec
        self._signal_var = 1.0
        self._noise_var = best_nv
        self._last_fit_n = n

    def _posterior(
        self,
        x_train_u: NDArray[np.float64],
        chol: NDArray[np.float64],
        alpha: NDArray[np.float64],
        x_query_u: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        k_star = _matern52_kernel(x_query_u, x_train_u, self._lengthscales, self._signal_var)
        mu = k_star @ alpha
        v = np.linalg.solve(chol, k_star.T)
        var = np.maximum(self._signal_var - np.sum(v * v, axis=0), 1e-12)
        return mu, np.sqrt(var)

    def _eval_acq(
        self, mu: NDArray[np.float64], std: NDArray[np.float64], best_y_z: float
    ) -> NDArray[np.float64]:
        if self.acquisition == "ucb":
            return mu + self.ucb_beta * std
        imp = mu - best_y_z - self.xi
        z = imp / np.maximum(std, 1e-12)
        pdf = _INV_SQRT2PI * np.exp(-0.5 * z * z)
        cdf = normal_cdf(z)
        ei = imp * cdf + std * pdf
        return np.where(std > 1e-10, np.maximum(ei, 0.0), 0.0)

    def _propose_single(
        self, x_train_u: NDArray[np.float64], y_z: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float]:
        n = x_train_u.shape[0]
        k_mat = _matern52_kernel(x_train_u, x_train_u, self._lengthscales, self._signal_var)
        k_mat[np.diag_indices(n)] += self._noise_var
        chol = _cholesky_with_jitter(k_mat)
        alpha = _solve_cholesky(chol, y_z)
        best_y_z = float(np.max(y_z))

        # Hybrid global LHS + multi-scale local search around top observed incumbents.
        cands_u = _latin_hypercube(self.n_candidates, self.dim, 0.0, 1.0, self._rng)
        top_k = min(5, n)
        top_centers = x_train_u[np.argsort(y_z)[-top_k:]]
        local_chunks = [cands_u]
        for scale in (0.04, 0.12, 0.28):
            idx = self._rng.integers(0, top_k, size=192)
            pts = top_centers[idx] + self._rng.normal(0.0, scale, size=(192, self.dim))
            local_chunks.append(np.clip(pts, 0.0, 1.0))
        pool_u = np.vstack(local_chunks)

        mu, std = self._posterior(x_train_u, chol, alpha, pool_u)
        acq = self._eval_acq(mu, std, best_y_z)

        # Refine top-6 acquisition peaks via vectorized coordinate line search.
        n_seeds = min(6, pool_u.shape[0])
        seed_idx = np.argpartition(acq, -n_seeds)[-n_seeds:]
        best_u = pool_u[seed_idx].copy()
        best_a = acq[seed_idx].copy()
        for radius in (0.06, 0.02, 0.006):
            # Evaluate +/- radius perturbations on all dimensions simultaneously.
            eye = np.eye(self.dim, dtype=np.float64) * radius
            shifts = np.vstack([eye, -eye])  # (2*D, D)
            trials = np.clip(best_u[:, None, :] + shifts[None, :, :], 0.0, 1.0)
            flat_t = trials.reshape(-1, self.dim)
            t_mu, t_std = self._posterior(x_train_u, chol, alpha, flat_t)
            t_acq = self._eval_acq(t_mu, t_std, best_y_z).reshape(n_seeds, 2 * self.dim)
            max_j = np.argmax(t_acq, axis=1)
            max_v = t_acq[np.arange(n_seeds), max_j]
            improved = max_v > best_a
            if np.any(improved):
                rows = np.nonzero(improved)[0]
                best_u[rows] = trials[rows, max_j[rows]]
                best_a[rows] = max_v[rows]

        winner = int(np.argmax(best_a))
        x_u_pick = best_u[winner]
        mu_pick, _ = self._posterior(x_train_u, chol, alpha, x_u_pick[None, :])
        x_pick = self.low + (self.high - self.low) * x_u_pick
        return np.clip(x_pick, self.low, self.high), float(mu_pick[0])

    def ask(self, batch_size: int = 1) -> NDArray[np.float64]:
        """Propose batch_size candidates via LHS warmup then GP EI/UCB (+ Kriging Believer)."""
        q = int(batch_size)
        if q < 1:
            raise ValueError(f"batch_size must be >= 1, got {q}.")

        picks: list[NDArray[np.float64]] = []
        while len(picks) < q and self._init_cursor < self.n_init:
            picks.append(self._init_queue[self._init_cursor].copy())
            self._init_cursor += 1
        if len(picks) == q:
            return np.ascontiguousarray(np.vstack(picks), dtype=np.float64)

        if len(self._xs) < 2:
            rem = q - len(picks)
            picks.extend(list(_latin_hypercube(rem, self.dim, self.low, self.high, self._rng)))
            return np.ascontiguousarray(np.vstack(picks), dtype=np.float64)

        x_train_u = self._to_unit(np.vstack(self._xs))
        y_raw = np.asarray(self._ys, dtype=np.float64)
        y_mean = float(np.mean(y_raw))
        y_std = max(float(np.std(y_raw)), 1e-6)
        y_z = (y_raw - y_mean) / y_std

        if len(self._xs) - self._last_fit_n >= self._fit_every:
            self._fit_hyperparameters(x_train_u, y_z)

        # Kriging Believer fantasizes y = mu(x) to pick diverse batches when q > 1.
        cur_x_u = x_train_u
        cur_y_z = y_z
        while len(picks) < q:
            x_pick, mu_z = self._propose_single(cur_x_u, cur_y_z)
            picks.append(x_pick)
            if len(picks) < q:
                cur_x_u = np.vstack([cur_x_u, self._to_unit(x_pick[None, :])])
                cur_y_z = np.concatenate([cur_y_z, np.array([mu_z], dtype=np.float64)])
        return np.ascontiguousarray(np.vstack(picks), dtype=np.float64)

    def tell(self, xs: ArrayLike, values: ArrayLike) -> None:
        """Record evaluated observations (xs, values) into the GP training buffer."""
        x_arr = np.asarray(xs, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        v_arr = np.atleast_1d(np.asarray(values, dtype=np.float64))
        if x_arr.ndim != 2 or x_arr.shape[1] != self.dim:
            raise ValueError(f"Expected xs shape (N, {self.dim}), got {x_arr.shape}.")
        if v_arr.ndim != 1 or v_arr.shape[0] != x_arr.shape[0]:
            raise ValueError(f"Expected values shape ({x_arr.shape[0]},), got {v_arr.shape}.")

        self.eval_count += int(v_arr.shape[0])
        for x_i, v_i in zip(x_arr, v_arr, strict=True):
            if not (np.all(np.isfinite(x_i)) and np.isfinite(v_i)):
                continue
            x_clip = np.clip(x_i, self.low, self.high)
            s_i = float(v_i) if self.maximize else -float(v_i)
            self._xs.append(x_clip.copy())
            self._ys.append(s_i)
            self._raw_ys.append(float(v_i))
            improved = (
                (float(v_i) > self.best_value)
                if self.maximize
                else (float(v_i) < self.best_value)
            )
            if improved:
                self.best_value = float(v_i)
                self.best_x = x_clip.copy()
