"""Zero-PyTorch 3D sphere hairpin-vortex AFC benchmark, equivariant CEM, and PyVista 3D GIF.

Demonstrates:
1. Uncontrolled 3D sphere Re=500 Smagorinsky LES (Cs=0.18) hairpin-vortex benchmark (zero-padded
   FFT Strouhal number, Cd, Cl_rms, Cs_rms) with 3D east sponge outlet.
2. Rotationally equivariant 11-parameter closed-loop feedback policy sharing zero-bias weights
   across orthogonal y/z axes, optimized via CEM using 0.31 ms 3D VRAM snapshot resets.
3. Multi-phase generalization across unseen shedding phases and ParaView-style 3D Q-criterion GIF.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import Sphere3DAFCEnv, available_backends

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from _sphere3d_viz import export_sphere3d_comparison_gif  # noqa: E402


def _resolve_backend(requested: str) -> str:
    avail = available_backends()
    if requested == "auto":
        return "cuda" if "cuda" in avail else "cpu"
    if requested not in avail:
        raise ValueError(f"Requested backend {requested!r} not in available {avail}.")
    return requested


class EquivariantSphere3DPolicy:
    """90-deg rotationally equivariant zero-bias policy over 4-fold symmetric 3D probe quartets."""

    def __init__(self, env: Sphere3DAFCEnv) -> None:
        coords = env.probes.coords
        if coords.shape[0] < 4 or coords.shape[0] % 4 != 0:
            raise ValueError("EquivariantSphere3DPolicy requires 4-fold symmetric probe quartets.")
        self._n_probes = env.probes.n_probes
        self._n_feat = env.probes.n_features
        xs_rel = (coords[0::4, 2].astype(np.float64) - env._cx) / env._diameter

        edges = (-1e6, 0.75, 1.80, 3.00, 1e6)
        self._zones = [
            idx for lo, hi in zip(edges[:-1], edges[1:], strict=True)
            if (idx := np.where((xs_rel > lo) & (xs_rel <= hi))[0]).size > 0
        ]
        near_idx = np.where((xs_rel > 0.20) & (xs_rel <= 2.00))[0]
        self._near_idx = near_idx if near_idx.size > 0 else np.arange(coords.shape[0] // 4)
        self.dim = 2 * len(self._zones) + 3

    def _quartet_odd(
        self, frame: NDArray[np.float32]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        m = self._n_probes
        p = frame[:m].astype(np.float64)
        uy = frame[2 * m : 3 * m].astype(np.float64)
        uz = frame[3 * m : 4 * m].astype(np.float64)
        # Quartet layout: 0=(+z,+y), 1=(+z,-y), 2=(-z,+y), 3=(-z,-y).
        p0, p1, p2, p3 = p[0::4], p[1::4], p[2::4], p[3::4]
        dp_y = 0.5 * ((p0 + p2) - (p1 + p3))
        dp_z = 0.5 * ((p0 + p1) - (p2 + p3))
        suy = 0.25 * (uy[0::4] + uy[1::4] + uy[2::4] + uy[3::4])
        suz = 0.25 * (uz[0::4] + uz[1::4] + uz[2::4] + uz[3::4])
        return dp_y, suy, dp_z, suz

    def _axis_features(
        self,
        dp_cur: NDArray[np.float64],
        su_cur: NDArray[np.float64],
        dp_prv: NDArray[np.float64],
        su_prv: NDArray[np.float64],
        prev_a: float,
    ) -> NDArray[np.float64]:
        feats = np.empty(self.dim, dtype=np.float64)
        for idx, z in enumerate(self._zones):
            feats[2 * idx] = float(np.mean(dp_cur[z]))
            feats[2 * idx + 1] = float(np.mean(su_cur[z]))
        base = 2 * len(self._zones)
        feats[base] = float(np.mean(dp_cur[self._near_idx] - dp_prv[self._near_idx]))
        feats[base + 1] = float(np.mean(su_cur[self._near_idx] - su_prv[self._near_idx]))
        feats[base + 2] = prev_a
        return feats

    def act(self, weights: NDArray[np.float64], obs: NDArray[np.float32]) -> tuple[float, float]:
        n_f = self._n_feat
        dp_y_p, suy_p, dp_z_p, suz_p = self._quartet_odd(obs[:n_f])
        dp_y_c, suy_c, dp_z_c, suz_c = self._quartet_odd(obs[n_f : 2 * n_f])
        phi_y = self._axis_features(dp_y_c, suy_c, dp_y_p, suy_p, float(obs[-2]))
        phi_z = self._axis_features(dp_z_c, suz_c, dp_z_p, suz_p, float(obs[-1]))
        return float(np.tanh(np.dot(weights, phi_y))), float(np.tanh(np.dot(weights, phi_z)))


def measure_uncontrolled_3d_benchmark(
    env: Sphere3DAFCEnv, total_steps: int, sample_stride: int = 10
) -> dict[str, float]:
    """Measure uncontrolled 3D sphere Strouhal number (FFT), Cd, Cl_rms, and Cs_rms."""
    env.reset(seed=0, options={"phase_steps": 0})
    n_samples = max(4, total_steps // sample_stride)
    q_inf = 0.5 * env._rho0 * (env._u_inlet**2) * env._area
    cds = np.empty(n_samples, dtype=np.float64)
    cls_a = np.empty(n_samples, dtype=np.float64)
    css_a = np.empty(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        env._solver.step(sample_stride)
        f = env._solver.compute_forces()
        cds[idx], cls_a[idx], css_a[idx] = f.fx / q_inf, f.fy / q_inf, f.fz / q_inf

    cl0, cs0 = cls_a - np.mean(cls_a), css_a - np.mean(css_a)
    sig = cl0 if np.std(cl0) >= np.std(cs0) else cs0
    n_pad = 16 * n_samples
    spec = np.abs(np.fft.rfft(sig * np.hanning(n_samples), n=n_pad))
    freqs = np.fft.rfftfreq(n_pad, d=float(sample_stride))
    f_peak = float(freqs[int(np.argmax(spec[1:])) + 1])
    return {
        "cd_mean": float(np.mean(cds)),
        "cl_rms": float(np.std(cl0)),
        "cs_rms": float(np.std(cs0)),
        "transverse_rms": float(np.hypot(np.std(cl0), np.std(cs0))),
        "strouhal": float(f_peak * env._diameter / env._u_inlet),
        "period_steps": float(1.0 / f_peak) if f_peak > 0.0 else 0.0,
    }


def rollout_3d_policy(
    env: Sphere3DAFCEnv,
    policy: EquivariantSphere3DPolicy,
    weights: NDArray[np.float64] | None,
    n_steps: int,
    phase_steps: int = 0,
    capture_every: int = 0,
) -> dict[str, Any]:
    """Run one deterministic 3D episode from the cached VRAM snapshot."""
    obs, _ = env.reset(seed=0, options={"phase_steps": phase_steps})
    total_r = 0.0
    cds, cls_a, css_a, ays, azs = [], [], [], [], []
    snaps: list[tuple[Any, ...]] = []

    for step_idx in range(n_steps):
        ay, az = (0.0, 0.0) if weights is None else policy.act(weights, obs)
        obs, reward, terminated, truncated, info = env.step(
            np.array([ay, az], dtype=np.float32)
        )
        total_r += float(reward)
        cd_v, cl_v, cs_v = float(info["cd_mean"]), float(info["cl_mean"]), float(info["cs_mean"])
        cds.append(cd_v)
        cls_a.append(cl_v)
        css_a.append(cs_v)
        ays.append(ay)
        azs.append(az)
        if capture_every > 0 and (step_idx == 0 or (step_idx + 1) % capture_every == 0):
            snaps.append((
                step_idx + 1,
                env._solver.velocity_x().copy(),
                env._solver.velocity_y().copy(),
                env._solver.velocity_z().copy(),
                cd_v, cl_v, cs_v, (ay, az),
            ))
        if terminated or truncated:
            break

    half = max(1, len(cds) // 2)
    cl_late = np.asarray(cls_a[half:], dtype=np.float64)
    cs_late = np.asarray(css_a[half:], dtype=np.float64)
    return {
        "total_reward": float(total_r),
        "cd_late": float(np.mean(cds[half:])),
        "cl_rms_late": float(np.std(cl_late)),
        "cs_rms_late": float(np.std(cs_late)),
        "transverse_mean_late": float(np.mean(np.hypot(cl_late, cs_late))),
        "transverse_rms_late": float(np.hypot(np.std(cl_late), np.std(cs_late))),
        "act_rms_late": float(
            np.sqrt(np.mean(np.square(ays[half:]) + np.square(azs[half:])))
        ),
        "cds": np.array(cds, dtype=np.float64),
        "cls": np.array(cls_a, dtype=np.float64),
        "css": np.array(css_a, dtype=np.float64),
        "ays": np.array(ays, dtype=np.float64),
        "azs": np.array(azs, dtype=np.float64),
        "snaps": snaps,
    }


def optimize_cem_3d(
    env: Sphere3DAFCEnv,
    policy: EquivariantSphere3DPolicy,
    *,
    seed: int,
    n_iters: int,
    pop_size: int,
    elite_k: int,
    train_steps: int,
) -> NDArray[np.float64]:
    """Optimize 11 shared equivariant weights with CEM on 0.31 ms 3D VRAM snapshot resets."""
    rng = np.random.default_rng(seed)
    mean = np.zeros(policy.dim, dtype=np.float64)
    std = np.full(policy.dim, 1.5, dtype=np.float64)
    best_score = -np.inf
    best_w = np.zeros(policy.dim, dtype=np.float64)

    for it in range(n_iters):
        pop = rng.normal(mean, std, size=(pop_size, policy.dim))
        scores = np.empty(pop_size, dtype=np.float64)
        for k in range(pop_size):
            res = rollout_3d_policy(env, policy, pop[k], n_steps=train_steps, phase_steps=0)
            scores[k] = res["total_reward"]
            if scores[k] > best_score:
                best_score = float(scores[k])
                best_w = pop[k].copy()
        elite_idx = np.argsort(scores)[-elite_k:]
        elites = pop[elite_idx]
        mean = 0.6 * np.mean(elites, axis=0) + 0.4 * mean
        std = np.maximum(0.6 * np.std(elites, axis=0) + 0.4 * std, 0.12)
        print(
            f"  [CEM 3D {it + 1:02d}/{n_iters:02d}] pop_best={scores.max():+.3f} "
            f"elite_mean={scores[elite_idx].mean():+.3f} global_best={best_score:+.3f}"
        )
    return best_w


def run_demo(
    *,
    backend: str = "auto",
    seed: int = 42,
    out_dir: str | Path = "docs/assets",
    n_iters: int = 10,
    pop_size: int = 14,
    elite_k: int = 4,
    grid: tuple[int, int, int, float] = (144, 64, 64, 16.0),
    reynolds: float = 500.0,
    smagorinsky_cs: float = 0.18,
    sponge: tuple[int, float] = (24, 0.5),
    warmup_steps: int = 6000,
    bench_steps: int = 4000,
    train_steps: int = 40,
    eval_steps: int = 60,
    n_substeps: int = 100,
    ramp_chunks: int = 5,
    capture_every: int = 2,
    eval_phases: tuple[int, ...] = (0, 500, 1000),
    export_gif: bool = True,
    use_pyvista: bool = True,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], Path | None]:
    """Run 3D sphere Re=500 LES benchmark, equivariant CEM control, and PyVista 3D GIF."""
    resolved = _resolve_backend(backend)
    nx, ny, nz, diameter = grid
    sponge_width, sponge_strength = sponge
    t0 = time.perf_counter()

    env = Sphere3DAFCEnv(
        nx=nx, ny=ny, nz=nz, diameter=diameter, u_inlet=0.08, reynolds=reynolds,
        backend=resolved, sponge_width=sponge_width, sponge_strength=sponge_strength,
        smagorinsky_cs=smagorinsky_cs, obs_mode="probes", history_len=2,
        include_prev_action=True, warmup_steps=warmup_steps,
        baseline_window=min(2000, warmup_steps), n_substeps=n_substeps,
        ramp_chunks=ramp_chunks, force_sample_stride=5,
        max_steps=max(train_steps, eval_steps), randomize_phase=False,
    )
    policy = EquivariantSphere3DPolicy(env)
    print(
        f"Backend: {resolved} | 3D Grid: {nx}x{ny}x{nz}, D={diameter:.1f}, "
        f"Re={reynolds:g}, Cs={smagorinsky_cs:g} | Shared policy dim: {policy.dim}"
    )

    bench = measure_uncontrolled_3d_benchmark(env, total_steps=bench_steps, sample_stride=10)
    print(
        f"Uncontrolled 3D benchmark ({bench_steps} steps): "
        f"St={bench['strouhal']:.4f} (T={bench['period_steps']:.0f} steps), "
        f"Cd={bench['cd_mean']:.4f}, Cl_rms={bench['cl_rms']:.4f}, Cs_rms={bench['cs_rms']:.4f}"
    )

    best_w = optimize_cem_3d(
        env, policy, seed=seed, n_iters=n_iters, pop_size=pop_size,
        elite_k=elite_k, train_steps=train_steps,
    )

    unc_roll = rollout_3d_policy(
        env, policy, None, n_steps=eval_steps, phase_steps=0,
        capture_every=capture_every if export_gif else 0,
    )
    ctl_roll = rollout_3d_policy(
        env, policy, best_w, n_steps=eval_steps, phase_steps=0,
        capture_every=capture_every if export_gif else 0,
    )
    cd_red = 100.0 * (unc_roll["cd_late"] - ctl_roll["cd_late"]) / max(unc_roll["cd_late"], 1e-12)
    ft_red = (
        100.0 * (unc_roll["transverse_mean_late"] - ctl_roll["transverse_mean_late"])
        / max(unc_roll["transverse_mean_late"], 1e-12)
    )
    rms_red = (
        100.0 * (unc_roll["transverse_rms_late"] - ctl_roll["transverse_rms_late"])
        / max(unc_roll["transverse_rms_late"], 1e-12)
    )
    print(
        f"Closed-loop 3D eval (last {eval_steps // 2} steps): "
        f"Cd {unc_roll['cd_late']:.4f} -> {ctl_roll['cd_late']:.4f} ({cd_red:+.2f}%), "
        f"|C_perp| {unc_roll['transverse_mean_late']:.4f} -> "
        f"{ctl_roll['transverse_mean_late']:.4f} ({ft_red:+.2f}%), "
        f"C_perp_rms {unc_roll['transverse_rms_late']:.4f} -> "
        f"{ctl_roll['transverse_rms_late']:.4f} ({rms_red:+.2f}%), "
        f"|a|_rms={ctl_roll['act_rms_late']:.3f}"
    )

    for ph in eval_phases:
        if ph == 0:
            continue
        u_ph = rollout_3d_policy(env, policy, None, n_steps=eval_steps, phase_steps=ph)
        c_ph = rollout_3d_policy(env, policy, best_w, n_steps=eval_steps, phase_steps=ph)
        d_pct = 100.0 * (u_ph["cd_late"] - c_ph["cd_late"]) / max(u_ph["cd_late"], 1e-12)
        f_pct = (
            100.0 * (u_ph["transverse_mean_late"] - c_ph["transverse_mean_late"])
            / max(u_ph["transverse_mean_late"], 1e-12)
        )
        r_pct = (
            100.0 * (u_ph["transverse_rms_late"] - c_ph["transverse_rms_late"])
            / max(u_ph["transverse_rms_late"], 1e-12)
        )
        print(
            f"  Phase +{ph:4d}: Cd {u_ph['cd_late']:.4f}->{c_ph['cd_late']:.4f} ({d_pct:+.2f}%), "
            f"|C_perp| ({f_pct:+.2f}%), C_perp_rms ({r_pct:+.2f}%)"
        )

    gif_path: Path | None = None
    if export_gif:
        gif_path = export_sphere3d_comparison_gif(
            env, unc_roll, ctl_roll, Path(out_dir) / "sphere3d_afc_3d.gif",
            fps=8, use_pyvista=use_pyvista, colors=96,
        )
        print(f"Saved 3D comparison GIF: {gif_path} ({gif_path.stat().st_size / 1024.0:.1f} KB)")

    print(f"Total runtime: {time.perf_counter() - t0:.1f}s")
    unc_sum = {
        "cd_mean": unc_roll["cd_late"],
        "transverse_mean": unc_roll["transverse_mean_late"],
        "transverse_rms": unc_roll["transverse_rms_late"],
    }
    ctl_sum = {
        "cd_mean": ctl_roll["cd_late"],
        "transverse_mean": ctl_roll["transverse_mean_late"],
        "transverse_rms": ctl_roll["transverse_rms_late"],
        "drag_reduction_pct": cd_red,
        "transverse_mean_reduction_pct": ft_red,
        "transverse_rms_reduction_pct": rms_red,
        "act_rms": ctl_roll["act_rms_late"],
    }
    return bench, unc_sum, ctl_sum, gif_path


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Sphere Hairpin-Vortex AFC CEM Demo")
    parser.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--n-iters", type=int, default=10)
    parser.add_argument("--pop-size", type=int, default=14)
    parser.add_argument("--elite-k", type=int, default=4)
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--no-pyvista", action="store_true")
    args = parser.parse_args()
    run_demo(
        backend=args.backend, seed=args.seed, out_dir=args.out_dir,
        n_iters=args.n_iters, pop_size=args.pop_size, elite_k=args.elite_k,
        export_gif=not args.no_gif, use_pyvista=not args.no_pyvista,
    )


if __name__ == "__main__":
    main()
