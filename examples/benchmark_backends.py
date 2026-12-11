"""Throughput (MLUPS) and DLPack export benchmark comparing CPU (1T / OpenMP) vs. CUDA."""

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import ISolver, SolverConfig, available_backends, create_solver, cylinder_mask

_DEFAULT_GRIDS_2D = ["160x64", "256x128", "512x256", "1024x512"]
_DEFAULT_EXPORT_GRIDS_2D = ["320x128", "512x256", "1024x512"]
_DEFAULT_GRIDS_3D = ["64x32x32", "128x64x64", "192x96x96"]
_DEFAULT_EXPORT_GRIDS_3D = ["64x32x32", "128x64x64", "192x96x96"]


def _parse_grid(spec: str, dim: int | None = None) -> tuple[int, int, int]:
    parts = [int(p) for p in spec.lower().split("x")]
    if dim == 2 or (dim is None and len(parts) == 2):
        if len(parts) != 2:
            raise ValueError(f"Invalid 2D grid spec {spec!r}; expected 'NXxNY'.")
        return parts[0], parts[1], 1
    if len(parts) != 3:
        raise ValueError(f"Invalid 3D grid spec {spec!r}; expected 'NXxNYxNZ'.")
    return parts[0], parts[1], parts[2]


def _format_grid(nx: int, ny: int, nz: int) -> str:
    return f"{nx} × {ny} × {nz}" if nz > 1 else f"{nx} × {ny}"


def _make_obstacle_mask(nx: int, ny: int, nz: int) -> NDArray[np.uint8]:
    if nz == 1:
        return cylinder_mask(nx, ny, cx=0.25 * nx, cy=0.5 * (ny - 1), radius=max(3.0, 0.1 * ny))
    cx = 0.25 * nx
    cy = 0.5 * (ny - 1)
    cz = 0.5 * (nz - 1)
    radius = max(3.0, 0.12 * min(ny, nz))
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) <= radius**2
    return np.ascontiguousarray(mask, dtype=np.uint8)


def benchmark_single(
    backend: str, nx: int, ny: int, nz: int, warmup: int, steps: int
) -> float:
    """Measure sustained throughput in MLUPS (million lattice updates per second)."""
    cfg = SolverConfig(nx=nx, ny=ny, nz=nz, nu=0.02, u_inlet=0.05)
    solver = create_solver(backend, cfg)
    solver.set_obstacle_mask(_make_obstacle_mask(nx, ny, nz))
    solver.reset()

    solver.step(warmup)
    _ = solver.compute_forces()  # Ensures GPU stream is idle before starting timer.

    t0 = time.perf_counter()
    solver.step(steps)
    _ = solver.compute_forces()  # Synchronizes GPU work before stopping timer.
    elapsed = time.perf_counter() - t0

    if solver.is_diverged():
        raise RuntimeError(f"Solver diverged during benchmark ({backend}, {nx}x{ny}x{nz}).")
    return (nx * ny * nz * steps) / elapsed / 1e6


def benchmark_in_subprocess(
    backend: str,
    nx: int,
    ny: int,
    nz: int,
    warmup: int,
    steps: int,
    omp_threads: int | None,
) -> float:
    """Run one benchmark point in a clean subprocess so OMP_NUM_THREADS is strictly honored."""
    env = os.environ.copy()
    if omp_threads is not None:
        env["OMP_NUM_THREADS"] = str(omp_threads)
    else:
        env.pop("OMP_NUM_THREADS", None)

    grid_arg = f"{nx}x{ny}x{nz}" if nz > 1 else f"{nx}x{ny}"
    cmd = [
        sys.executable,
        __file__,
        "--single",
        backend,
        grid_arg,
        "--warmup",
        str(warmup),
        "--steps",
        str(steps),
    ]
    out = subprocess.check_output(cmd, env=env, text=True)
    return float(out.strip().splitlines()[-1])


def _print_table(
    rows: list[tuple[int, int, int, float, float, float | None]], dim: int
) -> None:
    has_cuda = any(r[5] is not None for r in rows)
    hdr = "Grid (`nx × ny × nz`)" if dim == 3 else "Grid (`nx × ny`)"
    if has_cuda:
        print(
            f"| {hdr} | Cells | CPU 1T (MLUPS) | CPU OpenMP (MLUPS) | "
            "CUDA (MLUPS) | Speedup vs 1T | Speedup vs OpenMP |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|")
        for nx, ny, nz, m_1t, m_omp, m_gpu in rows:
            assert m_gpu is not None
            print(
                f"| `{_format_grid(nx, ny, nz)}` | {nx * ny * nz:,} | {m_1t:.1f} | {m_omp:.1f} | "
                f"**{m_gpu:.1f}** | {m_gpu / m_1t:.1f}x | {m_gpu / m_omp:.1f}x |"
            )
    else:
        print(f"| {hdr} | Cells | CPU 1T (MLUPS) | CPU OpenMP (MLUPS) |")
        print("|---|---:|---:|---:|")
        for nx, ny, nz, m_1t, m_omp, _ in rows:
            print(f"| `{_format_grid(nx, ny, nz)}` | {nx * ny * nz:,} | {m_1t:.1f} | {m_omp:.1f} |")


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
    nx: int, ny: int, nz: int, warmup: int, iters: int
) -> tuple[float, float]:
    """Compare CUDA->PinnedHost->GPU vs. CUDA->DLPack->GPU observation export latency (ms)."""
    import torch

    cfg = SolverConfig(nx=nx, ny=ny, nz=nz, nu=0.02, u_inlet=0.05)
    solver = create_solver("cuda", cfg)
    solver.set_obstacle_mask(_make_obstacle_mask(nx, ny, nz))
    solver.reset()
    solver.step(warmup)

    def _export_via_host() -> torch.Tensor:
        fields = [solver.density(), solver.velocity_x(), solver.velocity_y()]
        if nz > 1:
            fields.append(solver.velocity_z())
        return torch.as_tensor(np.stack(fields, axis=0), device="cuda")

    def _export_via_dlpack() -> torch.Tensor:
        views = [
            solver.density_device(),
            solver.velocity_x_device(),
            solver.velocity_y_device(),
        ]
        if nz > 1:
            views.append(solver.velocity_z_device())
        return torch.stack([torch.from_dlpack(v) for v in views], dim=0)

    _time_export_ms(solver, 5, _export_via_host)
    _time_export_ms(solver, 5, _export_via_dlpack)
    ms_host = _time_export_ms(solver, iters, _export_via_host)
    ms_dlpack = _time_export_ms(solver, iters, _export_via_dlpack)
    return ms_host, ms_dlpack


def _run_export_benchmark(
    grid_specs: list[str], dim: int, warmup: int, iters: int
) -> None:
    try:
        import torch
    except ImportError:
        print("\n[DLPack Export Benchmark] Skipped: PyTorch not installed.")
        return
    if not torch.cuda.is_available():
        print("\n[DLPack Export Benchmark] Skipped: torch.cuda.is_available() is False.")
        return

    n_channels = 4 if dim == 3 else 3
    shape_desc = "(4, nz, ny, nx)" if dim == 3 else "(3, ny, nx)"
    hdr = "Grid (`nx × ny × nz`)" if dim == 3 else "Grid (`nx × ny`)"
    print(
        f"\n### GPU Observation Export Latency ({n_channels} fields -> `{shape_desc}` "
        f"CUDA Tensor, iters={iters})\n"
    )
    print(f"| {hdr} | Payload (MB) | Pinned Host -> GPU (ms) | DLPack Zero-Copy (ms) | Speedup |")
    print("|---|---:|---:|---:|---:|")
    for spec in grid_specs:
        nx, ny, nz = _parse_grid(spec, dim)
        payload_mb = (n_channels * nx * ny * nz * 4) / (1024 * 1024)
        ms_host, ms_dlpack = benchmark_export_latency(nx, ny, nz, warmup, iters)
        print(
            f"| `{_format_grid(nx, ny, nz)}` | {payload_mb:.2f} | {ms_host:.3f} | "
            f"**{ms_dlpack:.3f}** | **{ms_host / ms_dlpack:.1f}x** |"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CPU vs. CUDA LBM throughput (MLUPS).")
    parser.add_argument("--dim", type=int, choices=(2, 3), default=2)
    parser.add_argument("--grids", nargs="+", default=None)
    parser.add_argument("--export-grids", nargs="+", default=None)
    parser.add_argument("--export-iters", type=int, default=100)
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--dlpack-only", action="store_true")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--single", nargs=2, metavar=("BACKEND", "GRID"), default=None)
    return parser.parse_args()


def _run_throughput_benchmark(
    grid_specs: list[str], dim: int, warmup: int, steps: int, has_cuda: bool
) -> None:
    print(
        f"Dimension: {dim}D | Available backends: {available_backends()} "
        f"(warmup={warmup}, steps={steps})\n"
    )
    rows: list[tuple[int, int, int, float, float, float | None]] = []
    for spec in grid_specs:
        nx, ny, nz = _parse_grid(spec, dim)
        cells = nx * ny * nz
        # Scale steps down on very large grids for CPU so the full table finishes promptly.
        if cells >= 1_000_000:
            cpu_1t_steps = max(8, steps // 10)
            cpu_omp_steps = max(20, steps // 3)
            cpu_1t_warmup = min(warmup, 5)
        elif cells >= 400_000:
            cpu_1t_steps = max(20, steps // 4)
            cpu_omp_steps = steps
            cpu_1t_warmup = warmup
        else:
            cpu_1t_steps = steps
            cpu_omp_steps = steps
            cpu_1t_warmup = warmup
        m_1t = benchmark_in_subprocess("cpu", nx, ny, nz, cpu_1t_warmup, cpu_1t_steps, 1)
        m_omp = benchmark_in_subprocess("cpu", nx, ny, nz, warmup, cpu_omp_steps, None)
        gpu_steps = max(steps, 600 if dim == 2 else 200)
        m_gpu = benchmark_single("cuda", nx, ny, nz, warmup, gpu_steps) if has_cuda else None
        rows.append((nx, ny, nz, m_1t, m_omp, m_gpu))
    _print_table(rows, dim)


def main() -> None:
    args = parse_args()
    default_warmup = 20 if args.dim == 3 else 50
    default_steps = 120 if args.dim == 3 else 400
    warmup = default_warmup if args.warmup is None else args.warmup
    steps = default_steps if args.steps is None else args.steps
    if args.single is not None:
        backend, grid_spec = args.single
        nx, ny, nz = _parse_grid(grid_spec)
        print(f"{benchmark_single(backend, nx, ny, nz, warmup, steps):.4f}")
        return

    grids = args.grids or (_DEFAULT_GRIDS_3D if args.dim == 3 else _DEFAULT_GRIDS_2D)
    export_grids = args.export_grids or (
        _DEFAULT_EXPORT_GRIDS_3D if args.dim == 3 else _DEFAULT_EXPORT_GRIDS_2D
    )
    has_cuda = "cuda" in available_backends()
    if not args.dlpack_only:
        _run_throughput_benchmark(grids, args.dim, warmup, steps, has_cuda)
    if has_cuda and not args.skip_export:
        _run_export_benchmark(export_grids, args.dim, warmup, args.export_iters)


if __name__ == "__main__":
    main()
