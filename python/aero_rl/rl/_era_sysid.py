"""Pure-NumPy PRBS system-identification rollout and validation-only LQG tuning helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl.rl.era_lqg import ERALQGController, build_lqg_from_model, fit_okid_era


def generate_prbs_excitation(
    n_steps: int,
    *,
    amplitude: float = 0.5,
    hold_steps: int = 2,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Generate a zero-mean band-limited PRBS excitation sequence for fluid system ID."""
    rng = np.random.default_rng(int(seed))
    hold = max(1, int(hold_steps))
    n_blocks = (int(n_steps) + hold - 1) // hold
    bits = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=n_blocks)
    scales = rng.uniform(0.35, 1.0, size=n_blocks)
    seq = np.repeat(bits * scales, hold)[: int(n_steps)] * float(amplitude)
    return seq - float(np.mean(seq))


def collect_sysid_trajectory(
    env: Any,
    *,
    n_steps: int = 400,
    n_baseline_steps: int = 120,
    amplitude: float = 0.45,
    hold_steps: int = 2,
    seed: int = 0,
    strip_prev_action: bool = True,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64], int
]:
    """Collect uncontrolled sensor mean y_mean and PRBS excitation trajectory (U, Y, ep_starts).

    Returns ``ep_starts`` marking every episode reset index so OKID never constructs ARX lags
    that cross an episode reset discontinuity.
    """
    n_feat = int(env.probes.n_features)

    def _slice_frame(obs_arr: NDArray[np.floating]) -> NDArray[np.float64]:
        flat = np.asarray(obs_arr, dtype=np.float64).reshape(-1)
        end = flat.size - 1 if strip_prev_action else flat.size
        return flat[end - n_feat : end]

    obs, _ = env.reset(seed=int(seed), options={"phase_steps": 0})
    base_ys: list[NDArray[np.float64]] = [_slice_frame(obs)]
    for idx in range(int(n_baseline_steps)):
        obs, _, term, trunc, _ = env.step(np.array([0.0], dtype=np.float32))
        if term:
            obs, _ = env.reset(seed=int(seed) + 1 + idx, options={"phase_steps": 0})
            continue
        base_ys.append(_slice_frame(obs))
        if trunc:
            obs, _ = env.reset(seed=int(seed) + 1 + idx, options={"phase_steps": 0})
    y_mean = np.mean(np.stack(base_ys, axis=0), axis=0)

    u_seq = generate_prbs_excitation(
        n_steps, amplitude=amplitude, hold_steps=hold_steps, seed=seed
    )
    obs, _ = env.reset(seed=int(seed), options={"phase_steps": 0})
    u_rec: list[float] = []
    y_rec: list[NDArray[np.float64]] = []
    ep_starts: list[bool] = []
    just_reset = True
    for t in range(int(n_steps)):
        y_rec.append(_slice_frame(obs) - y_mean)
        u_val = float(u_seq[t])
        u_rec.append(u_val)
        ep_starts.append(just_reset)
        just_reset = False
        obs, _, term, trunc, _ = env.step(np.array([u_val], dtype=np.float32))
        if term or trunc:
            obs, _ = env.reset(seed=int(seed) + 17 + t, options={"phase_steps": 0})
            just_reset = True
    return (
        np.asarray(u_rec, dtype=np.float64)[:, None],
        np.stack(y_rec, axis=0),
        np.asarray(ep_starts, dtype=np.bool_),
        y_mean,
        n_feat,
    )


def identify_and_tune_era_lqg(
    sysid_env: Any,
    val_eval_fn: Callable[[ERALQGController], dict[str, Any]],
    *,
    n_sysid_steps: int = 360,
    n_baseline_steps: int = 100,
    orders: Sequence[int] = (6, 10, 14),
    r_weights: Sequence[float] = (0.2, 1.0, 5.0, 20.0),
    r_sensors: Sequence[float] = (0.5, 5.0),
    okid_q: int = 12,
    max_sensor_modes: int | None = 16,
    amplitude: float = 0.45,
    hold_steps: int = 2,
    seed: int = 0,
    strip_prev_action: bool = True,
) -> tuple[ERALQGController, dict[str, Any]]:
    """Identify ERA/OKID models from one PRBS rollout and select LQG weights on val phases only."""
    U, Y_centered, ep_starts, y_mean, n_feat = collect_sysid_trajectory(
        sysid_env,
        n_steps=n_sysid_steps,
        n_baseline_steps=n_baseline_steps,
        amplitude=amplitude,
        hold_steps=hold_steps,
        seed=seed,
        strip_prev_action=strip_prev_action,
    )

    pod_basis: NDArray[np.float64] | None = None
    Y_id = Y_centered
    if max_sensor_modes is not None and Y_centered.shape[1] > int(max_sensor_modes):
        _, _, vt = np.linalg.svd(Y_centered, full_matrices=False)
        k_pod = min(int(max_sensor_modes), vt.shape[0])
        pod_basis = vt[:k_pod, :].T.copy()
        Y_id = Y_centered @ pod_basis

    best_ctrl: ERALQGController | None = None
    best_meta: dict[str, Any] = {"val_return": -float("inf")}
    # Ensure okid_q fits comfortably within uninterrupted segment length.
    seg_starts = np.flatnonzero(ep_starts)
    seg_ends = np.append(seg_starts[1:], U.shape[0])
    max_seg = int(np.max(seg_ends - seg_starts)) if seg_starts.size > 0 else int(U.shape[0])
    eff_q = min(int(okid_q), max(2, (max_seg - 2) // 3))

    for order in orders:
        model = fit_okid_era(
            U,
            Y_id,
            order=int(order),
            okid_q=eff_q,
            ridge=1e-4,
            strictly_proper=True,
            episode_starts=ep_starts,
        )
        for r_w in r_weights:
            for r_v in r_sensors:
                ctrl = build_lqg_from_model(
                    model,
                    y_mean=y_mean,
                    pod_basis=pod_basis,
                    n_frame_features=n_feat,
                    strip_prev_action=strip_prev_action,
                    r_weight=float(r_w),
                    q_process=1.0,
                    r_sensor=float(r_v),
                )
                ev = val_eval_fn(ctrl)
                val_ret = float(ev["mean_return"])
                if not ev.get("any_diverged", False) and val_ret > best_meta["val_return"]:
                    best_ctrl = ctrl
                    best_meta = {
                        "order": int(model.A.shape[0]),
                        "okid_q": eff_q,
                        "r_weight": float(r_w),
                        "r_sensor": float(r_v),
                        "spectral_radius": float(model.spectral_radius),
                        "sensor_dim": int(n_feat),
                        "pod_modes": int(Y_id.shape[1]),
                        "val_return": val_ret,
                    }

    if best_ctrl is None:
        model = fit_okid_era(
            U,
            Y_id,
            order=int(orders[0]),
            okid_q=eff_q,
            ridge=1e-3,
            strictly_proper=True,
            episode_starts=ep_starts,
        )
        best_ctrl = build_lqg_from_model(
            model,
            y_mean=y_mean,
            pod_basis=pod_basis,
            n_frame_features=n_feat,
            strip_prev_action=strip_prev_action,
            r_weight=float(r_weights[-1]),
            q_process=1.0,
            r_sensor=float(r_sensors[-1]),
        )
        best_meta = {
            "order": int(model.A.shape[0]),
            "okid_q": eff_q,
            "r_weight": float(r_weights[-1]),
            "r_sensor": float(r_sensors[-1]),
            "spectral_radius": float(model.spectral_radius),
            "sensor_dim": int(n_feat),
            "pod_modes": int(Y_id.shape[1]),
            "val_return": float("-inf"),
        }
    return best_ctrl, best_meta
