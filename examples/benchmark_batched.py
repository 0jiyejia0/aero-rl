"""Batched scaling benchmark: IBatchedSolver (CUDA & CPU OpenMP) vs. single-instance ISolver.

Measures total MLUPS, aggregate env steps/s, speedup vs. B sequential single-instance ISolvers,
selective VRAM snapshot restore latency, and batched DLPack (B, 3, ny, nx) export latency.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aero_rl import (
    AirfoilParams,
    BoundaryCondition,
    CollisionModel,
    SolverConfig,
    available_backends,
    create_batched_solver,
    create_solver,
    cylinder_curved_links,
    cylinder_mask,
    naca4_curved_links,
    naca4_mask,
)


def _cylinder_and_jets(nx: int, ny: int) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    cx = 0.25 * nx
    cy = 0.5 * (ny - 1)
    radius = max(4.0, 0.1 * ny)
    mask = cylinder_mask(nx, ny, cx=cx, cy=cy, radius=radius)

    # Pick top and bottom surface solid cells near x = cx for synthetic-jet forcing.
    solid_yx = np.argwhere(mask != 0)
    near_cx = solid_yx[np.abs(solid_yx[:, 1] - cx) <= 2.0]
    top = near_cx[near_cx[:, 0] == near_cx[:, 0].max()]
    bot = near_cx[near_cx[:, 0] == near_cx[:, 0].min()]
    jet_coords = np.vstack([top, bot]).astype(np.int64)
    return mask, jet_coords


def _airfoil_and_jets(
    nx: int, ny: int, alpha_deg: float = 20.0
) -> tuple[
    NDArray[np.uint8],
    NDArray[np.int64],
    tuple[NDArray[np.intp], NDArray[np.uint8], NDArray[np.float32]],
]:
    chord = 0.375 * ny  # 48 cells on 320x128
    x_pivot = 0.30 * nx
    y_pivot = 0.5 * (ny - 1)
    params = AirfoilParams(m=0.0, p=0.4, t=0.12, alpha_deg=alpha_deg)
    mask = naca4_mask(nx, ny, chord, x_pivot, y_pivot, params)
    links = naca4_curved_links(mask, chord, x_pivot, y_pivot, params)

    # Pick suction-side near-LE and pressure-side solid surface cells for synthetic jets.
    solid_yx = np.argwhere(mask != 0)
    near_qc = solid_yx[np.abs(solid_yx[:, 1] - x_pivot) <= 2.0]
    top = near_qc[near_qc[:, 0] == near_qc[:, 0].max()]
    bot = near_qc[near_qc[:, 0] == near_qc[:, 0].min()]
    jet_coords = np.vstack([top, bot]).astype(np.int64)
    return mask, jet_coords, links


def _make_config(nx: int, ny: int, afc_workload: bool) -> SolverConfig:
    if afc_workload:
        return SolverConfig(
            nx=nx,
            ny=ny,
            nu=0.015,
            u_inlet=0.05,
            collision=CollisionModel.TRT,
            boundary=BoundaryCondition.ChannelFreeSlip,
            smagorinsky_cs=0.14,
            sponge_width=min(32, nx // 5),
            sponge_strength=0.6,
        )
    return SolverConfig(
        nx=nx,
        ny=ny,
        nu=0.02,
        u_inlet=0.05,
        collision=CollisionModel.TRT,
        boundary=BoundaryCondition.ChannelFreeSlip,
    )


def _setup_jets_single(
    solver: Any, jet_coords: NDArray[np.int64], amplitude: float = 0.02
) -> None:
    k = jet_coords.shape[0]
    wux = np.zeros(k, dtype=np.float32)
    wuy = np.full(k, amplitude, dtype=np.float32)
    wuy[k // 2 :] = -amplitude
    solver.set_wall_velocity_cells(jet_coords, wux, wuy)


def _setup_jets_batched(
    solver: Any, batch_size: int, jet_coords: NDArray[np.int64], amplitude: float = 0.02
) -> None:
    k = jet_coords.shape[0]
    wux = np.zeros((batch_size, k), dtype=np.float32)
    wuy = np.zeros((batch_size, k), dtype=np.float32)
    half = k // 2
    for b in range(batch_size):
        scale = amplitude * (0.5 + (b % 5) * 0.25)
        wuy[b, :half] = scale
        wuy[b, half:] = -scale
    solver.set_wall_velocity_cells_batched(jet_coords, wux, wuy)


def benchmark_single_baseline(
    backend: str,
    nx: int,
    ny: int,
    afc_workload: bool,
    sample_forces: bool,
    warmup: int,
    steps: int,
) -> tuple[float, float]:
    """Return (MLUPS, env_steps_per_sec) for a single-instance ISolver baseline."""
    cfg = _make_config(nx, ny, afc_workload)
    mask, jets = _cylinder_and_jets(nx, ny)
    solver = create_solver(backend, cfg)
    solver.set_obstacle_mask(mask)
    if afc_workload:
        _setup_jets_single(solver, jets)

    solver.step(warmup)
    _ = solver.compute_forces()

    t0 = time.perf_counter()
    if sample_forces:
        stats = solver.step_and_sample_forces(steps, steps, sample_stride=5)
        if stats.diverged:
            raise RuntimeError(f"Single baseline diverged ({backend}, {nx}x{ny}).")
    else:
        solver.step(steps)
        _ = solver.compute_forces()
    elapsed = time.perf_counter() - t0
    if solver.is_diverged():
        raise RuntimeError(f"Single baseline diverged ({backend}, {nx}x{ny}).")
    mlups = (nx * ny * steps) / elapsed / 1e6
    return mlups, steps / elapsed


def benchmark_batched_point(
    backend: str,
    nx: int,
    ny: int,
    batch_size: int,
    afc_workload: bool,
    sample_forces: bool,
    warmup: int,
    steps: int,
) -> tuple[float, float]:
    """Return (total_MLUPS, aggregate_env_steps_per_sec) for IBatchedSolver."""
    cfg = _make_config(nx, ny, afc_workload)
    mask, jets = _cylinder_and_jets(nx, ny)
    solver = create_batched_solver(backend, cfg, batch_size=batch_size)
    solver.set_obstacle_mask_all(mask)
    if afc_workload:
        _setup_jets_batched(solver, batch_size, jets)

    solver.step(warmup)
    _ = solver.compute_forces()

    t0 = time.perf_counter()
    if sample_forces:
        stats = solver.step_and_sample_forces(steps, steps, sample_stride=5)
        if any(s.diverged for s in stats):
            raise RuntimeError(f"Batched solver diverged ({backend}, {nx}x{ny}, B={batch_size}).")
    else:
        solver.step(steps)
        _ = solver.compute_forces()
    elapsed = time.perf_counter() - t0
    if solver.any_diverged():
        raise RuntimeError(f"Batched solver diverged ({backend}, {nx}x{ny}, B={batch_size}).")
    total_mlups = (batch_size * nx * ny * steps) / elapsed / 1e6
    env_steps_s = (batch_size * steps) / elapsed
    return total_mlups, env_steps_s


def run_scaling_table(
    backend: str,
    title: str,
    nx: int,
    ny: int,
    batches: list[int],
    afc_workload: bool,
    sample_forces: bool,
    warmup: int,
    steps: int,
) -> None:
    base_mlups, base_sps = benchmark_single_baseline(
        backend, nx, ny, afc_workload, sample_forces, warmup, steps
    )
    print(f"\n### [{backend.upper()}] {title} (`{nx} × {ny}`, steps={steps})")
    print(
        f"Single-instance `ISolver` baseline: **{base_mlups:.1f} MLUPS** "
        f"({base_sps:,.0f} env steps/s)\n"
    )
    print("| Batch `B` | Total MLUPS | Aggregate env steps/s | Speedup vs `B × ISolver` |")
    print("|---:|---:|---:|---:|")
    for b in batches:
        # Keep CPU sweeps brisk at high batch sizes while maintaining accurate timing.
        eff_steps = steps
        if backend == "cpu" and not sample_forces and b * nx * ny >= 1_000_000:
            eff_steps = max(40, steps // 4)
        mlups, sps = benchmark_batched_point(
            backend, nx, ny, b, afc_workload, sample_forces, warmup, eff_steps
        )
        print(f"| `{b}` | **{mlups:.1f}** | {sps:,.0f} | **{mlups / base_mlups:.2f}x** |")


def run_cuda_aux_benchmarks(nx: int, ny: int, batches: list[int], iters: int = 50) -> None:
    try:
        import torch
    except ImportError:
        print("\n[CUDA Snapshot & Batched DLPack Latency] Skipped: PyTorch not installed.")
        return
    if not torch.cuda.is_available():
        print("\n[CUDA Snapshot & Batched DLPack Latency] Skipped: torch.cuda unavailable.")
        return

    print(
        f"\n### [CUDA] Selective VRAM Snapshot Restore & Batched DLPack `(B, 3, ny, nx)` Latency "
        f"(`{nx} × {ny}`, iters={iters})\n"
    )
    print(
        "| Batch `B` | Payload (MB) | `restore_snapshot_masked` 10% (ms) | "
        "`restore_snapshot_masked` 100% (ms) | Pinned Host -> GPU (ms) | "
        "Batched DLPack (ms) | DLPack Speedup |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|")

    cfg = _make_config(nx, ny, afc_workload=True)
    mask, jets = _cylinder_and_jets(nx, ny)
    for b in batches:
        solver = create_batched_solver("cuda", cfg, batch_size=b)
        solver.set_obstacle_mask_all(mask)
        _setup_jets_batched(solver, b, jets)
        solver.step(10)
        solver.save_snapshot_from_env(0)
        torch.cuda.synchronize()

        mask_10 = np.zeros(b, dtype=np.uint8)
        mask_10[: max(1, b // 10)] = 1
        mask_100 = np.ones(b, dtype=np.uint8)

        # Warmup
        for _ in range(5):
            solver.restore_snapshot_masked(mask_10)
            solver.restore_snapshot_masked(mask_100)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            solver.restore_snapshot_masked(mask_10)
            torch.cuda.synchronize()
        ms_snap_10 = (time.perf_counter() - t0) / iters * 1e3

        t0 = time.perf_counter()
        for _ in range(iters):
            solver.restore_snapshot_masked(mask_100)
            torch.cuda.synchronize()
        ms_snap_100 = (time.perf_counter() - t0) / iters * 1e3

        def _export_host(s: Any = solver) -> Any:
            arr = np.stack([s.density(), s.velocity_x(), s.velocity_y()], axis=1)
            return torch.as_tensor(arr, device="cuda")

        def _export_dlpack(s: Any = solver) -> Any:
            return torch.stack(
                [
                    torch.from_dlpack(s.density_device()),
                    torch.from_dlpack(s.velocity_x_device()),
                    torch.from_dlpack(s.velocity_y_device()),
                ],
                dim=1,
            )

        for _ in range(5):
            solver.step(1)
            _ = _export_host()
            _ = _export_dlpack()
        torch.cuda.synchronize()

        t_host = 0.0
        for _ in range(iters):
            solver.step(1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = _export_host()
            torch.cuda.synchronize()
            t_host += time.perf_counter() - t0
        ms_host = (t_host / iters) * 1e3

        t_dl = 0.0
        for _ in range(iters):
            solver.step(1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = _export_dlpack()
            torch.cuda.synchronize()
            t_dl += time.perf_counter() - t0
        ms_dl = (t_dl / iters) * 1e3

        payload_mb = (b * 3 * nx * ny * 4) / (1024 * 1024)
        print(
            f"| `{b}` | {payload_mb:.2f} | {ms_snap_10:.3f} | {ms_snap_100:.3f} | "
            f"{ms_host:.3f} | **{ms_dl:.3f}** | **{ms_host / ms_dl:.1f}x** |"
        )


def run_curved_afc_benchmarks(
    backend: str, nx: int, ny: int, batches: list[int], warmup: int, steps: int, iters: int = 50
) -> None:
    """Measure Shared Bouzidi overhead & same-topology snapshot restore latency on 320x128 AFC."""
    cfg = _make_config(nx, ny, afc_workload=True)
    cyl_mask, cyl_jets = _cylinder_and_jets(nx, ny)
    cyl_links = cylinder_curved_links(
        cyl_mask, cx=0.25 * nx, cy=0.5 * (ny - 1), radius=max(4.0, 0.1 * ny)
    )
    af_mask, af_jets, af_links = _airfoil_and_jets(nx, ny, alpha_deg=20.0)

    geoms = [
        ("Cylinder AFC (`320×128`)", cyl_mask, cyl_jets, cyl_links),
        ("NACA 0012 AoA=20° AFC (`320×128`)", af_mask, af_jets, af_links),
    ]

    def _sync_if_cuda() -> None:
        if backend == "cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except ImportError:
                pass

    print(
        f"\n### [{backend.upper()}] Shared Bouzidi 2D Batched AFC Throughput & Snapshot Restore "
        f"(`{nx} × {ny}`, LES + Sponge + Jet)\n"
    )
    print(
        "| Geometry | Batch `B` | Staircase `step()` (MLUPS) | Bouzidi `step()` (MLUPS) | "
        "Overhead | Bouzidi `step_and_sample` (MLUPS) | `restore_snapshot` 10% / 100% (ms) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")

    for name, mask, jets, links in geoms:
        coords, dirs, q_vals = links
        for b in batches:
            s_stair = create_batched_solver(backend, cfg, batch_size=b)
            s_stair.set_obstacle_mask_all(mask)
            _setup_jets_batched(s_stair, b, jets)
            s_stair.step(warmup)
            _ = s_stair.compute_forces()
            t0 = time.perf_counter()
            s_stair.step(steps)
            _ = s_stair.compute_forces()
            mlups_stair = (b * nx * ny * steps) / (time.perf_counter() - t0) / 1e6

            s_curv = create_batched_solver(backend, cfg, batch_size=b)
            s_curv.set_obstacle_mask_all(mask)
            s_curv.set_curved_boundary_links_all(coords, dirs, q_vals)
            _setup_jets_batched(s_curv, b, jets)
            s_curv.step(warmup)
            _ = s_curv.compute_forces()
            t0 = time.perf_counter()
            s_curv.step(steps)
            _ = s_curv.compute_forces()
            mlups_curv = (b * nx * ny * steps) / (time.perf_counter() - t0) / 1e6
            if s_curv.any_diverged():
                raise RuntimeError(f"Curved AFC diverged ({name}, B={b}).")

            sample_steps = min(steps, 100)
            t0 = time.perf_counter()
            stats = s_curv.step_and_sample_forces(sample_steps, sample_steps, sample_stride=5)
            mlups_sample = (b * nx * ny * sample_steps) / (time.perf_counter() - t0) / 1e6
            if any(st.diverged for st in stats):
                raise RuntimeError(f"Curved AFC sample diverged ({name}, B={b}).")

            s_curv.save_snapshot_from_env(0)
            _sync_if_cuda()
            mask_10 = np.zeros(b, dtype=np.uint8)
            mask_10[: max(1, b // 10)] = 1
            mask_100 = np.ones(b, dtype=np.uint8)
            for _ in range(5):
                s_curv.restore_snapshot_masked(mask_10)
                s_curv.restore_snapshot_masked(mask_100)
            _sync_if_cuda()

            t0 = time.perf_counter()
            for _ in range(iters):
                s_curv.restore_snapshot_masked(mask_10)
                _sync_if_cuda()
            ms_10 = (time.perf_counter() - t0) / iters * 1e3

            t0 = time.perf_counter()
            for _ in range(iters):
                s_curv.restore_snapshot_masked(mask_100)
                _sync_if_cuda()
            ms_100 = (time.perf_counter() - t0) / iters * 1e3

            overhead_pct = (1.0 - mlups_curv / mlups_stair) * 100.0
            print(
                f"| {name} | `{b}` | {mlups_stair:.1f} | **{mlups_curv:.1f}** | "
                f"{overhead_pct:+.1f}% | **{mlups_sample:.1f}** | "
                f"{ms_10:.3f} / {ms_100:.3f} |"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark IBatchedSolver throughput scaling.")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 32, 64])
    parser.add_argument("--backends", nargs="+", default=None)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--skip-aux", action="store_true")
    parser.add_argument("--curved-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    avail = list(available_backends())
    backends = args.backends or avail
    print(f"Available backends: {avail} | Benchmarking: {backends} | Batches: {args.batches}")

    for backend in backends:
        if backend not in avail:
            print(f"Skipping unavailable backend: {backend}")
            continue
        if backend == "cuda":
            # Prime GPU boost clocks before the first baseline measurement.
            prime = create_solver("cuda", _make_config(256, 128, afc_workload=False))
            prime.step(200)
            _ = prime.compute_forces()
        if args.curved_only:
            curved_batches = [b for b in args.batches if b >= 16] or args.batches
            run_curved_afc_benchmarks(backend, 320, 128, curved_batches, args.warmup, args.steps)
            continue
        run_scaling_table(
            backend,
            "Airfoil Grid — Laminar TRT `step()`",
            160,
            64,
            args.batches,
            afc_workload=False,
            sample_forces=False,
            warmup=args.warmup,
            steps=args.steps,
        )
        run_scaling_table(
            backend,
            "Cylinder AFC Grid — LES + Sponge + Moving Wall `step()`",
            320,
            128,
            args.batches,
            afc_workload=True,
            sample_forces=False,
            warmup=args.warmup,
            steps=args.steps,
        )
        run_scaling_table(
            backend,
            "Cylinder AFC Grid — LES + Sponge + Moving Wall `step_and_sample_forces(100, 100, 5)`",
            320,
            128,
            args.batches,
            afc_workload=True,
            sample_forces=True,
            warmup=args.warmup,
            steps=100,
        )
        curved_batches = [b for b in args.batches if b in (16, 32)] or args.batches
        run_curved_afc_benchmarks(backend, 320, 128, curved_batches, args.warmup, args.steps)

    if "cuda" in backends and "cuda" in avail and not args.skip_aux and not args.curved_only:
        aux_batches = [b for b in args.batches if b >= 16] or args.batches
        run_cuda_aux_benchmarks(320, 128, aux_batches)


if __name__ == "__main__":
    main()
