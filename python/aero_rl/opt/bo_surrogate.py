"""Pure-NumPy Matérn-5/2 Gaussian Process Bayesian Optimizer (GP-BO / TuRBO).

Zero external dependencies beyond Python stdlib + NumPy (no scipy, botorch, or torch).
Features Abramowitz-Stegun 7.1.26 vectorized erf (< 1.5e-7 error), adaptive-jitter Cholesky,
exact analytical profile signal-variance MLL tuning (isotropic -> ARD Matérn-5/2 + continuous
noise-ratio refinement), noisy Plug-In Expected Improvement (EI) / UCB acquisition optimization,
lightweight single trust-region TuRBO (auto-enabled for dim >= 8), and Kriging-Believer batches.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rl.opt._gp_kernel import (
    Acquisition,
    _cholesky_with_jitter,
    _eval_acquisition,
    _gp_posterior,
    _latin_hypercube,
    _matern52_kernel,
    _profile_mll,
    _refine_acquisition_peaks,
    _solve_cholesky,
    _trust_region_bounds,
    erf_approx,
    normal_cdf,
)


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
        trust_region: bool | Literal["auto"] = "auto",
        maximize: bool = True,
        seed: int = 0,
    ) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        if acquisition not in ("ei", "ucb"):
            raise ValueError(f"Unknown acquisition {acquisition!r}; expected 'ei' or 'ucb'.")
        if trust_region not in (True, False, "auto"):
            raise ValueError(
                f"trust_region must be True, False, or 'auto', got {trust_region!r}."
            )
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

        # Fitted GP hyperparameters (normalized [0, 1]^D input and z-scored target space).
        self._lengthscales = np.full(self.dim, 0.5, dtype=np.float64)
        self._signal_var = 1.0
        self._noise_ratio = 2e-3
        self._noise_var = 2e-3
        self._fit_every = 2
        self._last_fit_n = -1

        # Lightweight single trust-region TuRBO state (auto-enabled for dim >= 8).
        self._use_trust_region = (
            (self.dim >= 8) if trust_region == "auto" else bool(trust_region)
        )
        self._tr_length_init = 0.8
        self._tr_length_min = 0.5**6
        self._tr_length_max = 1.6
        self._tr_succ_tol = 3
        self._tr_fail_tol = max(4, min(8, self.dim // 2))
        self._tr_length = self._tr_length_init
        self._tr_succ_count = 0
        self._tr_fail_count = 0
        self._tr_best_s = -np.inf
        self._tr_restarts = 0

        self.eval_count: int = 0
        self.best_x: NDArray[np.float64] = self._x0.copy()
        self.best_value: float = -np.inf if self.maximize else np.inf

    @property
    def trust_region_enabled(self) -> bool:
        return self._use_trust_region

    @property
    def trust_region_length(self) -> float:
        return float(self._tr_length)

    def _to_unit(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (x - self.low) / (self.high - self.low)

    def _fit_hyperparameters(self, x_u: NDArray[np.float64], y_z: NDArray[np.float64]) -> None:
        n = x_u.shape[0]
        use_ard = n >= max(16, 2 * self.dim + 4)

        # Coarse isotropic grid search over lengthscale and 7-point log-spaced noise ratio eta.
        best_val = -1e30
        best_ls = float(np.median(self._lengthscales))
        best_eta = self._noise_ratio
        best_s2 = self._signal_var
        for ls in (0.15, 0.32, 0.60, 1.1, 2.0):
            ls_vec = np.full(self.dim, ls, dtype=np.float64)
            for eta in (1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2.5e-1):
                val, s2 = _profile_mll(x_u, y_z, ls_vec, eta)
                if val > best_val:
                    best_val, best_ls, best_eta, best_s2 = val, ls, eta, s2

        ls_vec = np.full(self.dim, best_ls, dtype=np.float64)
        if use_ard:
            # Warm-start ARD coordinate search from prior fitted lengthscales when better.
            cur_val, cur_s2 = _profile_mll(x_u, y_z, self._lengthscales, best_eta)
            if cur_val > best_val:
                ls_vec = self._lengthscales.copy()
                best_val, best_s2 = cur_val, cur_s2
            for step in (0.45, 0.20):
                for d in range(self.dim):
                    orig = ls_vec[d]
                    for mult in (math.exp(step), math.exp(-step)):
                        cand = float(np.clip(orig * mult, 0.06, 4.0))
                        ls_vec[d] = cand
                        val, s2 = _profile_mll(x_u, y_z, ls_vec, best_eta)
                        if val > best_val:
                            best_val, best_s2, orig = val, s2, cand
                        else:
                            ls_vec[d] = orig

        # Multi-scale continuous log-step refinement on noise ratio eta = sigma_n^2 / sigma_f^2.
        for step in (0.50, 0.20, 0.08):
            for mult in (math.exp(step), math.exp(-step)):
                cand_eta = float(np.clip(best_eta * mult, 1e-6, 1.0))
                val, s2 = _profile_mll(x_u, y_z, ls_vec, cand_eta)
                if val > best_val:
                    best_val, best_eta, best_s2 = val, cand_eta, s2

        self._lengthscales = ls_vec
        self._noise_ratio = best_eta
        self._signal_var = best_s2
        self._noise_var = best_s2 * best_eta
        self._last_fit_n = n

    def _build_candidate_pool(
        self,
        x_train_u: NDArray[np.float64],
        mu_train: NDArray[np.float64],
        incumbent_u: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        if self._use_trust_region:
            tr_lb, tr_ub = _trust_region_bounds(incumbent_u, self._lengthscales, self._tr_length)
            n_tr = int(0.65 * self.n_candidates)
            n_pert = int(0.25 * self.n_candidates)
            n_glob = max(64, self.n_candidates - n_tr - n_pert)

            u_tr = _latin_hypercube(n_tr, self.dim, 0.0, 1.0, self._rng)
            tr_lhs = tr_lb[None, :] + u_tr * (tr_ub - tr_lb)[None, :]

            # Coordinate-subset perturbation around denoised incumbent inside trust region.
            u_p = _latin_hypercube(n_pert, self.dim, 0.0, 1.0, self._rng)
            tr_p = tr_lb[None, :] + u_p * (tr_ub - tr_lb)[None, :]
            p_keep = min(6.0 / float(self.dim), 0.75)
            mask = self._rng.uniform(0.0, 1.0, size=(n_pert, self.dim)) < p_keep
            empty_rows = ~np.any(mask, axis=1)
            if np.any(empty_rows):
                rows = np.nonzero(empty_rows)[0]
                mask[rows, self._rng.integers(0, self.dim, size=rows.size)] = True
            pert_pts = np.where(mask, tr_p, incumbent_u[None, :])

            glob_lhs = _latin_hypercube(n_glob, self.dim, 0.0, 1.0, self._rng)
            return np.vstack([tr_lhs, pert_pts, glob_lhs]), tr_lb, tr_ub

        # Global LHS + multi-scale local search around top denoised posterior-mean incumbents.
        cands_u = _latin_hypercube(self.n_candidates, self.dim, 0.0, 1.0, self._rng)
        top_k = min(5, mu_train.shape[0])
        top_centers = x_train_u[np.argsort(mu_train)[-top_k:]]
        local_chunks = [cands_u]
        for scale in (0.04, 0.12, 0.28):
            idx = self._rng.integers(0, top_k, size=192)
            pts = top_centers[idx] + self._rng.normal(0.0, scale, size=(192, self.dim))
            local_chunks.append(np.clip(pts, 0.0, 1.0))
        return (
            np.vstack(local_chunks),
            np.zeros(self.dim, dtype=np.float64),
            np.ones(self.dim, dtype=np.float64),
        )

    def _propose_single(
        self, x_train_u: NDArray[np.float64], y_z: NDArray[np.float64], n_real: int
    ) -> tuple[NDArray[np.float64], float]:
        n = x_train_u.shape[0]
        k_noise_free = _matern52_kernel(x_train_u, x_train_u, self._lengthscales, self._signal_var)
        k_mat = k_noise_free.copy()
        k_mat[np.diag_indices(n)] += self._noise_var
        chol = _cholesky_with_jitter(k_mat)
        alpha = _solve_cholesky(chol, y_z)

        # Noisy Plug-In EI: incumbent target is max GP posterior mean over real observations,
        # preventing transient CFD spikes or observation noise from hijacking EI.
        mu_real = k_noise_free[:n_real, :] @ alpha
        best_idx = int(np.argmax(mu_real))
        best_y_z = float(mu_real[best_idx])
        incumbent_u = x_train_u[best_idx]

        pool_u, box_lb, box_ub = self._build_candidate_pool(
            x_train_u[:n_real], mu_real, incumbent_u
        )
        mu, std = _gp_posterior(
            x_train_u, chol, alpha, pool_u, self._lengthscales, self._signal_var
        )
        acq = _eval_acquisition(mu, std, best_y_z, self.acquisition, self.xi, self.ucb_beta)
        x_u_pick = _refine_acquisition_peaks(
            x_train_u,
            chol,
            alpha,
            pool_u,
            acq,
            best_y_z=best_y_z,
            box_lb=box_lb,
            box_ub=box_ub,
            lengthscales=self._lengthscales,
            signal_var=self._signal_var,
            acquisition=self.acquisition,
            xi=self.xi,
            ucb_beta=self.ucb_beta,
            use_trust_region=self._use_trust_region,
        )
        mu_pick, _ = _gp_posterior(
            x_train_u, chol, alpha, x_u_pick[None, :], self._lengthscales, self._signal_var
        )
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
        n_real = x_train_u.shape[0]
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
            x_pick, mu_z = self._propose_single(cur_x_u, cur_y_z, n_real)
            picks.append(x_pick)
            if len(picks) < q:
                cur_x_u = np.vstack([cur_x_u, self._to_unit(x_pick[None, :])])
                cur_y_z = np.concatenate([cur_y_z, np.array([mu_z], dtype=np.float64)])
        return np.ascontiguousarray(np.vstack(picks), dtype=np.float64)

    def _update_trust_region(self, batch_s: list[float]) -> None:
        if not self._use_trust_region or not batch_s:
            return
        if len(self._xs) <= self.n_init:
            self._tr_best_s = max(self._tr_best_s, max(batch_s))
            return
        cand_best = max(batch_s)
        tol = 1e-4 * max(1.0, abs(self._tr_best_s)) if np.isfinite(self._tr_best_s) else 0.0
        if cand_best > self._tr_best_s + tol:
            self._tr_best_s = cand_best
            self._tr_succ_count += 1
            self._tr_fail_count = 0
        else:
            self._tr_succ_count = 0
            self._tr_fail_count += 1

        if self._tr_succ_count >= self._tr_succ_tol:
            self._tr_length = min(2.0 * self._tr_length, self._tr_length_max)
            self._tr_succ_count = 0
        elif self._tr_fail_count >= self._tr_fail_tol:
            self._tr_length *= 0.5
            self._tr_fail_count = 0

        if self._tr_length < self._tr_length_min:
            self._tr_length = self._tr_length_init
            self._tr_succ_count = 0
            self._tr_fail_count = 0
            self._tr_restarts += 1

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
        batch_s: list[float] = []
        for x_i, v_i in zip(x_arr, v_arr, strict=True):
            if not (np.all(np.isfinite(x_i)) and np.isfinite(v_i)):
                continue
            x_clip = np.clip(x_i, self.low, self.high)
            s_i = float(v_i) if self.maximize else -float(v_i)
            self._xs.append(x_clip.copy())
            self._ys.append(s_i)
            self._raw_ys.append(float(v_i))
            batch_s.append(s_i)
            improved = (
                (float(v_i) > self.best_value)
                if self.maximize
                else (float(v_i) < self.best_value)
            )
            if improved:
                self.best_value = float(v_i)
                self.best_x = x_clip.copy()
        self._update_trust_region(batch_s)


__all__ = [
    "Acquisition",
    "GPBayesianOptimizer",
    "erf_approx",
    "normal_cdf",
]
