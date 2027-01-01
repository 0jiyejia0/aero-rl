"""Pure-NumPy OKID/ERA system identification, DARE solver (SDA), and LQG controller.

Zero PyTorch and zero SciPy dependencies — runs purely on NumPy linear algebra.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def _symmetrize(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    return 0.5 * (mat + mat.T)


def dare_residual(
    A: NDArray[np.float64],
    B: NDArray[np.float64],
    Q: NDArray[np.float64],
    R: NDArray[np.float64],
    P: NDArray[np.float64],
) -> float:
    """Compute relative Frobenius residual of the Discrete Algebraic Riccati Equation."""
    S = R + B.T @ P @ B
    K = np.linalg.solve(S, B.T @ P @ A)
    P_rhs = _symmetrize(Q + A.T @ P @ A - A.T @ P @ B @ K)
    denom = max(1.0, float(np.linalg.norm(P, ord="fro")))
    return float(np.linalg.norm(P_rhs - P, ord="fro") / denom)


def _solve_dare_value_iter(
    A: NDArray[np.float64],
    B: NDArray[np.float64],
    Q: NDArray[np.float64],
    R: NDArray[np.float64],
    P_init: NDArray[np.float64],
    *,
    max_iter: int = 4000,
    tol: float = 1e-12,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    P = _symmetrize(P_init.copy())
    for _ in range(max_iter):
        S = _symmetrize(R + B.T @ P @ B)
        K = np.linalg.solve(S, B.T @ P @ A)
        P_next = _symmetrize(Q + A.T @ P @ A - A.T @ P @ B @ K)
        diff = float(np.linalg.norm(P_next - P, ord="fro"))
        P = P_next
        if diff / max(1.0, float(np.linalg.norm(P, ord="fro"))) < tol:
            break
    S = _symmetrize(R + B.T @ P @ B)
    K = np.linalg.solve(S, B.T @ P @ A)
    return P, K


def solve_dare_numpy(
    A: NDArray[np.floating],
    B: NDArray[np.floating],
    Q: NDArray[np.floating],
    R: NDArray[np.floating],
    *,
    max_iter: int = 120,
    tol: float = 1e-12,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve DARE P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q via pure-NumPy SDA.

    Uses the quadratically convergent Structure-Preserving Doubling Algorithm (Chu et al., 2004)
    with linear solves (no explicit inverses) and automatic Riccati-iteration polishing fallback.
    Returns ``(P, K)`` where ``K = (R + B^T P B)^{-1} B^T P A``.
    """
    A64 = np.asarray(A, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)
    Q64 = _symmetrize(np.asarray(Q, dtype=np.float64))
    R64 = _symmetrize(np.asarray(R, dtype=np.float64))
    if B64.ndim == 1:
        B64 = B64[:, None]
    if R64.ndim == 0:
        R64 = R64.reshape(1, 1)
    n = int(A64.shape[0])
    m = int(B64.shape[1])
    if A64.shape != (n, n) or B64.shape != (n, m) or Q64.shape != (n, n) or R64.shape != (m, m):
        raise ValueError(
            f"Incompatible DARE shapes: A={A64.shape}, B={B64.shape}, Q={Q64.shape}, R={R64.shape}."
        )

    Ak = A64.copy()
    Gk = _symmetrize(B64 @ np.linalg.solve(R64, B64.T))
    Hk = Q64.copy()
    eye_n = np.eye(n, dtype=np.float64)

    sda_ok = True
    for _ in range(max_iter):
        M = eye_n + Gk @ Hk
        try:
            sol = np.linalg.solve(M, np.hstack((Ak, Gk)))
        except np.linalg.LinAlgError:
            sda_ok = False
            break
        X_A = sol[:, :n]
        X_G = sol[:, n:]
        A_next = Ak @ X_A
        G_next = _symmetrize(Gk + Ak @ X_G @ Ak.T)
        H_next = _symmetrize(Hk + Ak.T @ Hk @ X_A)
        if not (np.all(np.isfinite(H_next)) and np.all(np.isfinite(A_next))):
            sda_ok = False
            break
        diff = float(np.linalg.norm(H_next - Hk, ord="fro"))
        denom = max(1.0, float(np.linalg.norm(H_next, ord="fro")))
        Ak, Gk, Hk = A_next, G_next, H_next
        if diff / denom < tol:
            break

    if sda_ok and np.all(np.isfinite(Hk)):
        P = Hk
        try:
            res = dare_residual(A64, B64, Q64, R64, P)
        except np.linalg.LinAlgError:
            res = float("inf")
        if res < 1e-10:
            S = _symmetrize(R64 + B64.T @ P @ B64)
            K = np.linalg.solve(S, B64.T @ P @ A64)
            return P, K
        return _solve_dare_value_iter(A64, B64, Q64, R64, P, tol=tol)

    return _solve_dare_value_iter(A64, B64, Q64, R64, Q64, tol=tol)


@dataclass(frozen=True)
class ERAModel:
    """Identified discrete-time reduced-order linear state-space model (A, B, C, D)."""

    A: NDArray[np.float64]
    B: NDArray[np.float64]
    C: NDArray[np.float64]
    D: NDArray[np.float64]
    singular_values: NDArray[np.float64]
    spectral_radius: float


def _ridge_least_squares(
    Phi: NDArray[np.float64], Y: NDArray[np.float64], ridge: float
) -> NDArray[np.float64]:
    """Solve min_W ||Phi W - Y||_F^2 + ridge ||W||_F^2 choosing primal or dual system by shape."""
    n_rows, n_cols = Phi.shape
    lam = float(max(0.0, ridge))
    if lam == 0.0:
        W, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
        return W
    if n_cols <= n_rows:
        gram = Phi.T @ Phi
        gram.flat[:: n_cols + 1] += lam
        return np.linalg.solve(gram, Phi.T @ Y)
    gram_dual = Phi @ Phi.T
    gram_dual.flat[:: n_rows + 1] += lam
    return Phi.T @ np.linalg.solve(gram_dual, Y)


def _valid_okid_indices(
    n_steps: int, q: int, episode_starts: NDArray[np.bool_] | None
) -> NDArray[np.intp]:
    """Return all indices k >= q whose lag window [k - q, k] never crosses an episode reset."""
    if episode_starts is None:
        return np.arange(q, n_steps, dtype=np.intp)
    ep = np.asarray(episode_starts, dtype=np.bool_)
    if ep.shape != (n_steps,):
        raise ValueError(f"episode_starts must have shape ({n_steps},), got {ep.shape}.")
    valid: list[int] = []
    run = 0
    for k in range(n_steps):
        run = 0 if ep[k] else (run + 1)
        if run >= q:
            valid.append(k)
    if len(valid) < 2:
        raise ValueError(
            f"Not enough uninterrupted steps for okid_q={q} (only {len(valid)} valid rows)."
        )
    return np.asarray(valid, dtype=np.intp)


def fit_okid_era(
    U: NDArray[np.floating],
    Y: NDArray[np.floating],
    *,
    order: int = 10,
    okid_q: int = 15,
    n_markov: int | None = None,
    ridge: float = 1e-6,
    strictly_proper: bool = True,
    max_spectral_radius: float = 0.995,
    episode_starts: NDArray[np.bool_] | None = None,
) -> ERAModel:
    """Identify a compact stable state-space model (A, B, C, D) via OKID + ERA Hankel SVD.

    Step 1 (OKID): Ridge-regularized ARX regression estimates observer Markov parameters.
    Step 2 (Recursion): Recovers system Markov parameters ``Y_k = C A^{k-1} B`` exactly.
    Step 3 (ERA): Truncated SVD of block Hankel ``H_0`` yields balanced ``(A_r, B_r, C_r)``
        projected inside ``rho(A_r) <= max_spectral_radius < 1``.
    """
    U64 = np.asarray(U, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    if U64.ndim == 1:
        U64 = U64[:, None]
    if Y64.ndim == 1:
        Y64 = Y64[:, None]
    n_steps, m = U64.shape
    if Y64.shape[0] != n_steps:
        raise ValueError(
            f"U and Y must have the same length, got {U64.shape[0]} vs {Y64.shape[0]}."
        )
    p = int(Y64.shape[1])
    q = int(okid_q)
    if q < 1 or n_steps <= q + 2:
        raise ValueError(f"Need n_steps > okid_q + 2, got n_steps={n_steps}, okid_q={q}.")
    if int(order) < 1:
        raise ValueError(f"order must be >= 1, got {order}.")

    idx = _valid_okid_indices(n_steps, q, episode_starts)
    blocks: list[NDArray[np.float64]] = []
    if not strictly_proper:
        blocks.append(U64[idx])
    for lag in range(1, q + 1):
        blocks.append(U64[idx - lag])
    for lag in range(1, q + 1):
        blocks.append(Y64[idx - lag])
    Phi = np.hstack(blocks)
    Y_tgt = Y64[idx]

    W = _ridge_least_squares(Phi, Y_tgt, ridge=ridge)
    cursor = 0
    if strictly_proper:
        D = np.zeros((p, m), dtype=np.float64)
    else:
        D = W[cursor : cursor + m, :].T.copy()
        cursor += m
    ybar1: list[NDArray[np.float64]] = []
    for _ in range(q):
        ybar1.append(W[cursor : cursor + m, :].T.copy())
        cursor += m
    ybar2: list[NDArray[np.float64]] = []
    for _ in range(q):
        ybar2.append(W[cursor : cursor + p, :].T.copy())
        cursor += p

    # Exact Juang (1994) OKID recursion recovering system Markov parameters Y_k = C A^{k-1} B.
    k_total = max(2 * int(order) + 6, 3 * q) if n_markov is None else int(n_markov)
    k_total = max(k_total, 4)
    markov: list[NDArray[np.float64]] = [D]
    for k in range(1, k_total + 1):
        yk = ybar1[k - 1].copy() if k <= q else np.zeros((p, m), dtype=np.float64)
        max_i = min(k - 1, q) if strictly_proper else min(k, q)
        for i in range(1, max_i + 1):
            yk += ybar2[i - 1] @ markov[k - i]
        markov.append(yk)

    m_c = max(1, (k_total - 1) // 2)
    m_o = max(1, k_total - 1 - m_c)
    H0 = np.empty((m_c * p, m_o * m), dtype=np.float64)
    H1 = np.empty((m_c * p, m_o * m), dtype=np.float64)
    for row_i in range(m_c):
        r_sl = slice(row_i * p, (row_i + 1) * p)
        for col_j in range(m_o):
            c_sl = slice(col_j * m, (col_j + 1) * m)
            H0[r_sl, c_sl] = markov[row_i + col_j + 1]
            H1[r_sl, c_sl] = markov[row_i + col_j + 2]

    U_h, S_h, Vt_h = np.linalg.svd(H0, full_matrices=False)
    if S_h.size == 0 or S_h[0] <= 1e-15:
        return ERAModel(
            A=np.zeros((1, 1), dtype=np.float64),
            B=np.zeros((1, m), dtype=np.float64),
            C=np.zeros((p, 1), dtype=np.float64),
            D=D,
            singular_values=S_h,
            spectral_radius=0.0,
        )

    valid_rank = int(np.sum(S_h > 1e-12 * S_h[0]))
    r = max(1, min(int(order), valid_rank))
    sqrt_s = np.sqrt(S_h[:r])
    inv_sqrt_s = 1.0 / sqrt_s

    A_r = (inv_sqrt_s[:, None] * U_h[:, :r].T) @ H1 @ (Vt_h[:r, :].T * inv_sqrt_s[None, :])
    B_r = sqrt_s[:, None] * Vt_h[:r, :m]
    C_r = U_h[:p, :r] * sqrt_s[None, :]

    rho = float(np.max(np.abs(np.linalg.eigvals(A_r))))
    if not np.isfinite(rho):
        A_r = np.zeros((r, r), dtype=np.float64)
        rho = 0.0
    elif rho >= max_spectral_radius:
        A_r = A_r * (float(max_spectral_radius) / rho)
        rho = float(max_spectral_radius)

    return ERAModel(A=A_r, B=B_r, C=C_r, D=D, singular_values=S_h, spectral_radius=rho)


class ERALQGController:
    """Closed-loop reduced-order LQG regulator: Kalman predictor + LQR state feedback.

    Runs in real time with the exact same sensor observation interface as RL policies:
        u_t = clip(-K x_hat_t, -1, 1)
        x_hat_{t+1} = A x_hat_t + B u_t + L (y_t - C x_hat_t)
    """

    def __init__(
        self,
        model: ERAModel,
        K: NDArray[np.float64],
        L: NDArray[np.float64],
        *,
        y_mean: NDArray[np.float64],
        pod_basis: NDArray[np.float64] | None = None,
        n_frame_features: int | None = None,
        strip_prev_action: bool = True,
        action_limit: float = 1.0,
    ) -> None:
        self.model = model
        self.A = np.asarray(model.A, dtype=np.float64)
        self.B = np.asarray(model.B, dtype=np.float64)
        self.C = np.asarray(model.C, dtype=np.float64)
        self.K = np.asarray(K, dtype=np.float64)
        self.L = np.asarray(L, dtype=np.float64)
        self.y_mean = np.asarray(y_mean, dtype=np.float64)
        self.pod_basis = None if pod_basis is None else np.asarray(pod_basis, dtype=np.float64)
        self.n_frame_features = (
            int(y_mean.size) if n_frame_features is None else int(n_frame_features)
        )
        self.strip_prev_action = bool(strip_prev_action)
        self.action_limit = float(action_limit)
        self.x_hat = np.zeros(self.A.shape[0], dtype=np.float64)

    def reset(self) -> None:
        self.x_hat.fill(0.0)

    def _extract_sensor(self, obs: NDArray[np.floating]) -> NDArray[np.float64]:
        arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        end = arr.size - 1 if self.strip_prev_action else arr.size
        y_raw = arr[end - self.n_frame_features : end]
        y_centered = y_raw - self.y_mean
        return y_centered if self.pod_basis is None else (self.pod_basis.T @ y_centered)

    def act(self, obs: NDArray[np.floating]) -> float:
        """Compute clipped LQR control u_t and advance the steady-state Kalman observer."""
        y_t = self._extract_sensor(obs)
        u_val = float(np.clip(-(self.K @ self.x_hat).item(), -self.action_limit, self.action_limit))
        innov = y_t - (self.C @ self.x_hat)
        self.x_hat = (self.A @ self.x_hat) + (self.B[:, 0] * u_val) + (self.L @ innov)
        if not np.all(np.isfinite(self.x_hat)):
            self.x_hat.fill(0.0)
            return 0.0
        return u_val


def build_lqg_from_model(
    model: ERAModel,
    *,
    y_mean: NDArray[np.float64],
    pod_basis: NDArray[np.float64] | None = None,
    n_frame_features: int | None = None,
    strip_prev_action: bool = True,
    r_weight: float = 1.0,
    q_process: float = 1.0,
    r_sensor: float = 1.0,
    q_state_eps: float = 1e-4,
) -> ERALQGController:
    """Design LQR gain K and dual steady-state Kalman gain L from an identified ERA model."""
    r = model.A.shape[0]
    p = model.C.shape[0]
    ct_c = model.C.T @ model.C
    q_scale = max(1e-6, float(np.trace(ct_c)) / max(1, r))
    Q = _symmetrize((ct_c / q_scale) + float(q_state_eps) * np.eye(r, dtype=np.float64))
    R = np.array([[float(r_weight)]], dtype=np.float64)
    _, K = solve_dare_numpy(model.A, model.B, Q, R)

    # Dual DARE on (A^T, C^T, Q_w, R_v) yields predictor-form steady-state Kalman gain L = K_dual^T.
    Qw = _symmetrize(
        float(q_process) * (model.B @ model.B.T + 1e-3 * np.eye(r, dtype=np.float64))
    )
    Rv = float(r_sensor) * np.eye(p, dtype=np.float64)
    _, K_dual = solve_dare_numpy(model.A.T, model.C.T, Qw, Rv)
    L = K_dual.T
    return ERALQGController(
        model=model,
        K=K,
        L=L,
        y_mean=y_mean,
        pod_basis=pod_basis,
        n_frame_features=n_frame_features,
        strip_prev_action=strip_prev_action,
    )


from aero_rl.rl._era_sysid import (  # noqa: E402, F401
    collect_sysid_trajectory,
    generate_prbs_excitation,
    identify_and_tune_era_lqg,
)
