"""Pure-NumPy mathematical, kernel, likelihood, and acquisition primitives for GP-BO."""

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


def _profile_mll(
    x_u: NDArray[np.float64],
    y_z: NDArray[np.float64],
    lengthscales: NDArray[np.float64],
    noise_ratio: float,
) -> tuple[float, float]:
    """Evaluate profile marginal log-likelihood with analytical MLE signal variance s2."""
    n = x_u.shape[0]
    c_mat = _matern52_kernel(x_u, x_u, lengthscales, 1.0)
    c_mat[np.diag_indices(n)] += noise_ratio
    try:
        chol = np.linalg.cholesky(c_mat + 1e-7 * np.eye(n, dtype=np.float64))
    except np.linalg.LinAlgError:
        return -1e30, 1.0
    alpha0 = _solve_cholesky(chol, y_z)
    quad = max(float(y_z @ alpha0), 1e-12)
    # Analytical profile MLE: sigma_f^2 = (y^T C^{-1} y) / N, clipped for numerical safety.
    s2 = float(np.clip(quad / float(n), 1e-4, 1e2))
    log_det_c = 2.0 * float(np.sum(np.log(np.diag(chol))))
    mll = -0.5 * (quad / s2) - 0.5 * (n * math.log(s2) + log_det_c) - 0.5 * n * _LOG_2PI
    # Mild log-normal priors prevent lengthscale/noise collapse on small N while permitting
    # both near-noiseless deterministic CFD and strongly noisy observations.
    log_ls = np.log(lengthscales)
    prior = (
        -0.05 * float(np.sum((log_ls + 0.5) ** 2))
        - 0.03 * (math.log(noise_ratio) + 5.5) ** 2
        - 0.05 * (math.log(s2) ** 2)
    )
    return mll + prior, s2


def _gp_posterior(
    x_train_u: NDArray[np.float64],
    chol: NDArray[np.float64],
    alpha: NDArray[np.float64],
    x_query_u: NDArray[np.float64],
    lengthscales: NDArray[np.float64],
    signal_var: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute Matérn-5/2 GP posterior predictive mean and std at query points."""
    k_star = _matern52_kernel(x_query_u, x_train_u, lengthscales, signal_var)
    mu = k_star @ alpha
    v = np.linalg.solve(chol, k_star.T)
    var = np.maximum(signal_var - np.sum(v * v, axis=0), 1e-12)
    return mu, np.sqrt(var)


def _eval_acquisition(
    mu: NDArray[np.float64],
    std: NDArray[np.float64],
    best_y_z: float,
    acquisition: Acquisition,
    xi: float,
    ucb_beta: float,
) -> NDArray[np.float64]:
    """Evaluate Expected Improvement (EI) or Upper Confidence Bound (UCB) acquisition."""
    if acquisition == "ucb":
        return mu + ucb_beta * std
    imp = mu - best_y_z - xi
    z = imp / np.maximum(std, 1e-12)
    pdf = _INV_SQRT2PI * np.exp(-0.5 * z * z)
    cdf = normal_cdf(z)
    ei = imp * cdf + std * pdf
    return np.where(std > 1e-10, np.maximum(ei, 0.0), 0.0)


def _refine_acquisition_peaks(
    x_train_u: NDArray[np.float64],
    chol: NDArray[np.float64],
    alpha: NDArray[np.float64],
    pool_u: NDArray[np.float64],
    acq: NDArray[np.float64],
    *,
    best_y_z: float,
    box_lb: NDArray[np.float64],
    box_ub: NDArray[np.float64],
    lengthscales: NDArray[np.float64],
    signal_var: float,
    acquisition: Acquisition,
    xi: float,
    ucb_beta: float,
    use_trust_region: bool,
) -> NDArray[np.float64]:
    """Refine top-6 acquisition peaks in [0, 1]^D via vectorized coordinate line search."""
    dim = x_train_u.shape[1]
    n_seeds = min(6, pool_u.shape[0])
    seed_idx = np.argpartition(acq, -n_seeds)[-n_seeds:]
    best_u = pool_u[seed_idx].copy()
    best_a = acq[seed_idx].copy()
    box_span = np.maximum(box_ub - box_lb, 1e-4)
    radii = (0.15, 0.05, 0.015) if use_trust_region else (0.06, 0.02, 0.006)
    for frac in radii:
        step_vec = box_span * frac if use_trust_region else np.full(dim, frac)
        eye = np.diag(step_vec)
        shifts = np.vstack([eye, -eye])  # (2*D, D)
        trials = np.clip(best_u[:, None, :] + shifts[None, :, :], 0.0, 1.0)
        flat_t = trials.reshape(-1, dim)
        t_mu, t_std = _gp_posterior(x_train_u, chol, alpha, flat_t, lengthscales, signal_var)
        t_acq = _eval_acquisition(t_mu, t_std, best_y_z, acquisition, xi, ucb_beta).reshape(
            n_seeds, 2 * dim
        )
        max_j = np.argmax(t_acq, axis=1)
        max_v = t_acq[np.arange(n_seeds), max_j]
        improved = max_v > best_a
        if np.any(improved):
            rows = np.nonzero(improved)[0]
            best_u[rows] = trials[rows, max_j[rows]]
            best_a[rows] = max_v[rows]
    return best_u[int(np.argmax(best_a))]


def _trust_region_bounds(
    center_u: NDArray[np.float64],
    lengthscales: NDArray[np.float64],
    tr_length: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute ARD-lengthscale-weighted TuRBO hyperbox [lb, ub] in [0, 1]^D."""
    log_ls = np.log(np.maximum(lengthscales, 1e-6))
    weights = np.exp(log_ls - float(np.mean(log_ls)))
    weights = np.clip(weights, 0.25, 4.0)
    half = 0.5 * tr_length * weights
    return np.clip(center_u - half, 0.0, 1.0), np.clip(center_u + half, 0.0, 1.0)
