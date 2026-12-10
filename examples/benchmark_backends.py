"""Throughput benchmark (MLUPS) comparing CPU (1T / OpenMP) vs. CUDA D2Q9 LBM backends."""

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from aero_rl import ISolver, SolverConfig, available_backends, create_solver, cylinder_mask

_DEFAULT_GRIDS = ["160x64", "256x128", "512x256", "1024x512"]
_DEFAULT_EXPORT_GRIDS = ["320x128", "512x256", "1024x512"]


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


def _time_export_ms(solver: ISolver, iters: int, export_fn: Callable[[], Any]) -> float:
    import torch

    elapsed = 0.0
    for _ in range(iters):
        solver.step(1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = export_fn()
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - t0
    return (elapsed / iters) * 1e3


def benchmark_export_latency(
    nx: int, ny: int, warmup: int, iters: int
) -> tuple[float, float]:
    """Compare CUDA->PinnedHost->GPU vs. CUDA->DLPack->GPU 3-channel observation latency (ms)."""
    import torch

    cfg = SolverConfig(nx=nx, ny=ny, nu=0.02, u_inlet=0.05)
    solver = create_solver("cuda", cfg)
    mask = cylinder_mask(nx, ny, cx=0.25 * nx, cy=0.5 * (ny - 1), radius=max(3.0, 0.1 * ny))
    solver.set_obstacle_mask(mask)
    solver.reset()
    solver.step(warmup)

    def _export_via_host() -> torch.Tensor:
        host_arr = np.stack([solver.density(), solver.velocity_x(), solver.velocity_y()], axis=0)
        return torch.as_tensor(host_arr, device="cuda")

    def _export_via_dlpack() -> torch.Tensor:
        return torch.stack(
            [
                torch.from_dlpack(solver.density_device()),
                torch.from_dlpack(solver.velocity_x_device()),
                torch.from_dlpack(solver.velocity_y_device()),
            ],
            dim=0,
        )

    # Warm up both paths so PyTorch caching allocator & CUDA contexts are already initialized.
    _time_export_ms(solver, 5, _export_via_host)
    _time_export_ms(solver, 5, _export_via_dlpack)
    return _time_export_ms(solver, iters, _export_via_host), _time_export_ms(
        solver, iters, _export_via_dlpack
    )


def _run_export_benchmark(grid_specs: list[str], warmup: int, iters: int) -> None:
    try:
        import torch
    except ImportError:
        print("\n[DLPack Export Benchmark] Skipped: PyTorch not installed.")
        return
    if not torch.cuda.is_available():
        print("\n[DLPack Export Benchmark] Skipped: torch.cuda.is_available() is False.")
        return

    print(f"\n### GPU Observation Export Latency (3 fields -> `(3, ny, nx)` CUDA Tensor, "
          f"iters={iters})\n")
    print("| Grid (`nx × ny`) | Payload (MB) | Pinned Host -> GPU (ms) | "
          "DLPack Zero-Copy (ms) | Speedup |")
    print("|---|---:|---:|---:|---:|")
    for spec in grid_specs:
        nx, ny = _parse_grid(spec)
        payload_mb = (3 * nx * ny * 4) / (1024 * 1024)
        ms_host, ms_dlpack = benchmark_export_latency(nx, ny, warmup, iters)
        print(
            f"| `{nx} × {ny}` | {payload_mb:.2f} | {ms_host:.3f} | "
            f"**{ms_dlpack:.3f}** | **{ms_host / ms_dlpack:.1f}x** |"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CPU vs. CUDA LBM throughput (MLUPS).")
    parser.add_argument("--grids", nargs="+", default=_DEFAULT_GRIDS)
    parser.add_argument("--export-grids", nargs="+", default=_DEFAULT_EXPORT_GRIDS)
    parser.add_argument("--export-iters", type=int, default=100)
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--dlpack-only", action="store_true")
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
    if not args.dlpack_only:
        print(f"Available backends: {backends} (warmup={args.warmup}, steps={args.steps})\n")
        rows: list[tuple[int, int, float, float, float | None]] = []
        for spec in args.grids:
            nx, ny = _parse_grid(spec)
            # Scale steps down slightly on 1024x512 for CPU 1T so benchmark finishes promptly.
            cpu_1t_steps = max(40, args.steps // 4) if nx * ny >= 500_000 else args.steps
            m_1t = benchmark_in_subprocess("cpu", nx, ny, args.warmup, cpu_1t_steps, omp_threads=1)
            m_omp = benchmark_in_subprocess("cpu", nx, ny, args.warmup, args.steps, None)
            m_gpu = (
                benchmark_single("cuda", nx, ny, args.warmup, max(args.steps, 600))
                if has_cuda
                else None
            )
            rows.append((nx, ny, m_1t, m_omp, m_gpu))
        _print_table(rows)

    if has_cuda and not args.skip_export:
        _run_export_benchmark(args.export_grids, args.warmup, args.export_iters)


if __name__ == "__main__":
    main()
