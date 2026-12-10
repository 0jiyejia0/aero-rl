"""Throughput benchmark (MLUPS) comparing CPU (1T / OpenMP) vs. CUDA D2Q9 LBM backends."""

import argparse
import os
import subprocess
import sys
import time

from aero_rl import SolverConfig, available_backends, create_solver, cylinder_mask

_DEFAULT_GRIDS = ["160x64", "256x128", "512x256", "1024x512"]


def _parse_grid(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid grid spec {spec!r}; expected format 'NXxNY'.")
    return int(parts[0]), int(parts[1])


def benchmark_single(backend: str, nx: int, ny: int, warmup: int, steps: int) -> float:
    """Measure sustained throughput in MLUPS (million lattice updates per second)."""
    cfg = SolverConfig(nx=nx, ny=ny, nu=0.02, u_inlet=0.05)
    solver = create_solver(backend, cfg)
    mask = cylinder_mask(nx, ny, cx=0.25 * nx, cy=0.5 * (ny - 1), radius=max(3.0, 0.1 * ny))
    solver.set_obstacle_mask(mask)
    solver.reset()

    solver.step(warmup)
    _ = solver.compute_forces()  # Ensures GPU stream is idle before starting timer.

    t0 = time.perf_counter()
    solver.step(steps)
    _ = solver.compute_forces()  # Synchronizes GPU work before stopping timer.
    elapsed = time.perf_counter() - t0

    if solver.is_diverged():
        raise RuntimeError(f"Solver diverged during benchmark ({backend}, {nx}x{ny}).")
    return (nx * ny * steps) / elapsed / 1e6


def benchmark_in_subprocess(
    backend: str, nx: int, ny: int, warmup: int, steps: int, omp_threads: int | None
) -> float:
    """Run one benchmark point in a clean subprocess so OMP_NUM_THREADS is strictly honored."""
    env = os.environ.copy()
    if omp_threads is not None:
        env["OMP_NUM_THREADS"] = str(omp_threads)
    else:
        env.pop("OMP_NUM_THREADS", None)

    cmd = [
        sys.executable,
        __file__,
        "--single",
        backend,
        f"{nx}x{ny}",
        "--warmup",
        str(warmup),
        "--steps",
        str(steps),
    ]
    out = subprocess.check_output(cmd, env=env, text=True)
    return float(out.strip().splitlines()[-1])


def _print_table(rows: list[tuple[int, int, float, float, float | None]]) -> None:
    has_cuda = any(r[4] is not None for r in rows)
    if has_cuda:
        print("| Grid (`nx × ny`) | Cells | CPU 1T (MLUPS) | CPU OpenMP (MLUPS) | "
              "CUDA (MLUPS) | Speedup vs 1T | Speedup vs OpenMP |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for nx, ny, m_1t, m_omp, m_gpu in rows:
            assert m_gpu is not None
            print(
                f"| `{nx} × {ny}` | {nx * ny:,} | {m_1t:.1f} | {m_omp:.1f} | "
                f"**{m_gpu:.1f}** | {m_gpu / m_1t:.1f}x | {m_gpu / m_omp:.1f}x |"
            )
    else:
        print("| Grid (`nx × ny`) | Cells | CPU 1T (MLUPS) | CPU OpenMP (MLUPS) |")
        print("|---|---:|---:|---:|")
        for nx, ny, m_1t, m_omp, _ in rows:
            print(f"| `{nx} × {ny}` | {nx * ny:,} | {m_1t:.1f} | {m_omp:.1f} |")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CPU vs. CUDA LBM throughput (MLUPS).")
    parser.add_argument("--grids", nargs="+", default=_DEFAULT_GRIDS)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--single", nargs=2, metavar=("BACKEND", "GRID"), default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.single is not None:
        backend, grid_spec = args.single
        nx, ny = _parse_grid(grid_spec)
        print(f"{benchmark_single(backend, nx, ny, args.warmup, args.steps):.4f}")
        return

    backends = available_backends()
    has_cuda = "cuda" in backends
    print(f"Available backends: {backends} (warmup={args.warmup}, steps={args.steps})\n")

    rows: list[tuple[int, int, float, float, float | None]] = []
    for spec in args.grids:
        nx, ny = _parse_grid(spec)
        # Scale steps down slightly on 1024x512 for CPU 1T so benchmark finishes promptly.
        cpu_1t_steps = max(40, args.steps // 4) if nx * ny >= 500_000 else args.steps
        m_1t = benchmark_in_subprocess("cpu", nx, ny, args.warmup, cpu_1t_steps, omp_threads=1)
        m_omp = benchmark_in_subprocess("cpu", nx, ny, args.warmup, args.steps, omp_threads=None)
        m_gpu = (
            benchmark_single("cuda", nx, ny, args.warmup, max(args.steps, 600))
            if has_cuda
            else None
        )
        rows.append((nx, ny, m_1t, m_omp, m_gpu))
    _print_table(rows)


if __name__ == "__main__":
    main()
