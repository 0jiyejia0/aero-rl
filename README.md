# aero-rl

> **Status:** CPU & Optional CUDA 2D LBM + Dual CFD-RL Environments + Zero-Copy DLPack GPU Export Complete — pure C++23 CPU core (`ENABLE_CUDA=OFF` default), optional CUDA backend (up to **4,289 MLUPS** / **114×** speedup on RTX 4070 Ti SUPER), zero-copy NumPy & DLPack GPU Tensor bindings (`14.3×` faster observation export at `1024 × 512`), two Gymnasium CFD environments (`AirfoilOptEnv` & `WakeControlEnv`), and end-to-end CEM / PPO demos are all live and verified.

A lightweight **C++23 / Python Computational Fluid Dynamics (CFD) environment for Reinforcement Learning**, built on the Lattice Boltzmann Method (LBM) and exposed as a standard [Gymnasium](https://gymnasium.farama.org/) interface.

## Demo 1: High-Resolution 2D Kármán Vortex Street Suppression (`WakeControlEnv`, `Re = 100`)

![2D Cylinder Karman Vortex Street Suppression](docs/assets/wake_control.gif)

### Cold-Start Wake Verification (`320 × 128`, `D = 20`, `Re = 100`, 15,000 LBM steps, 3,000-step trailing window)

| Configuration | Splitter Plate `(gap, L, α)` | System $C_{d,\text{mean}}$ | Lift $C_{l,\text{rms}}$ | Drag Change | Lift RMS Change |
|---|---|---:|---:|---:|---:|
| **Uncontrolled Cylinder** | — | `1.6950` | `0.3410` | — | — |
| **CEM Controlled (`demo_wake_control.py`)** | `(1.67D, 1.87D, +0.24°)` | **`1.4593`** | **`0.1433`** | **`-13.9%`** | **`-58.0%`** |

*(Total drag includes both the main cylinder and splitter plate via momentum exchange, preventing reward hacking; runs in ~57 s end-to-end on RTX 4070 Ti SUPER CUDA.)*

## Demo 2: 2D NACA Airfoil Optimization (`AirfoilOptEnv`, `Re = 100`)

![2D Airfoil Vorticity Optimization](docs/assets/airfoil_optimization.gif)

![CEM vs Random Optimization Summary](docs/assets/airfoil_optimization_summary.png)

### Cold-Start Steady Aerodynamic Verification (`160 × 64`, `chord = 32`, `Re = 100`, 1800 LBM steps, 600-step trailing avg)

| Policy | Airfoil Parameters `(m, p, t, α)` | $C_d$ | $C_l$ | $C_l / C_d$ | CPU Wall Time |
|---|---|---:|---:|---:|---:|
| **Baseline (NACA 0012)** | `(0.000, 0.40, 0.120, +0.0°)` | `0.5221` | `0.0000` | `0.0000` | — |
| **CEM (`demo_optimize_airfoil.py`)** | `(0.060, 0.20, 0.140, +14.2°)` | `0.7435` | `+1.0901` | **`+1.4661`** | `~29 s` |
| **PPO + Custom CNN (`train_ppo.py`, 2048 steps)** | `(0.009, 0.40, 0.080, +15.0°)` | `0.6259` | `+0.9976` | **`+1.5938`** | `~26 s` |

## CPU vs. CUDA Throughput Benchmark (`examples/benchmark_backends.py`)

Measured on WSL2 (28-thread CPU + NVIDIA GeForce RTX 4070 Ti SUPER, `sm_89`, CUDA 13.0) with cylinder obstacle and TRT collision (`warmup=50`, `steps=400`; CPU vs. CUDA field parity `< 1e-5` in `float32`):

| Grid (`nx × ny`) | Cells | CPU 1T (MLUPS) | CPU OpenMP (MLUPS) | CUDA (MLUPS) | Speedup vs 1T | Speedup vs OpenMP |
|---|---:|---:|---:|---:|---:|---:|
| `160 × 64` | 10,240 | 53.3 | 39.2 | **384.6** | 7.2× | 9.8× |
| `256 × 128` | 32,768 | 51.7 | 154.2 | **1163.2** | 22.5× | 7.5× |
| `512 × 256` | 131,072 | 48.1 | 49.2 | **2664.9** | 55.4× | 54.2× |
| `1024 × 512` | 524,288 | 37.5 | 65.9 | **4288.6** | **114.4×** | **65.0×** |

### Zero-Copy GPU Tensor Export via DLPack (`torch.from_dlpack`, zero external C++ deps)

Exporting 3 macroscopic fields $(\rho, u_x, u_y)$ from the CUDA solver directly into a stacked `(3, ny, nx)` PyTorch CUDA Tensor (`iters=200`, RTX 4070 Ti SUPER):

| Grid (`nx × ny`) | Payload (MB) | Pinned Host -> GPU (ms) | DLPack Zero-Copy (ms) | Speedup |
|---|---:|---:|---:|---:|
| `320 × 128` | 0.47 | 0.210 | **0.093** | **2.3×** |
| `512 × 256` | 1.50 | 0.436 | **0.094** | **4.6×** |
| `1024 × 512` | 6.00 | 1.501 | **0.105** | **14.3×** |

```python
import torch
from aero_rl import SolverConfig, create_solver

solver = create_solver("cuda", SolverConfig(nx=512, ny=256))
solver.step(100)
# Direct VRAM views synced via CUDA Events (zero PCIe roundtrip; clone/stack for owned snapshots)
obs_gpu = torch.stack([
    torch.from_dlpack(solver.density_device()),
    torch.from_dlpack(solver.velocity_x_device()),
    torch.from_dlpack(solver.velocity_y_device()),
], dim=0)
```

## Highlights

- **Zero-Dependency C++23 LBM Core (`src/core/`):** Pure C++23 D2Q9 solver using SoA memory layout, pre-allocated double buffering (zero heap allocations in `step()`), unified TRT/BGK collision, Zou-He inlet/outlet, half-way bounce-back, and momentum-exchange forces.
- **Pluggable CPU & Optional CUDA Backends:** Default build (`ENABLE_CUDA=OFF`) requires zero CUDA Toolkit/drivers. Enabling `-DENABLE_CUDA=ON` compiles a full GPU D2Q9 backend (`src/core/cuda/`) with flat SoA device buffers, fused stream+macroscopic kernel, GPU `double` reductions, and pinned host lazy staging so both `AirfoilOptEnv(backend="cuda")` and `WakeControlEnv(backend="cuda")` run with zero C++/binding changes.
- **Zero-Copy Python & DLPack GPU Interop (`src/bindings/`):** Minimal `pybind11` glue (`aero_rl._core`, includes ONLY `solver_interface.hpp`, zero CUDA headers) exposing host NumPy read-only views (`density()` / `velocity_x()` / `velocity_y()`) plus zero-external-dependency DLPack device views (`*_device()`, compatible with `torch.from_dlpack` and `np.from_dlpack`) using CUDA Event stream ordering and GIL-safe lifetime management.
- **Parallel-Safe & Numerically Guarded:** Zero global mutable state (safe for `SubprocVecEnv` and per-instance CUDA streams), Release-safe divergence detection (`is_diverged()`), and lazy-imported rendering (`matplotlib`/`PIL` never loaded on `import aero_rl`).
- **Two Ready-to-Run CFD-RL Environments & Baselines:** `AirfoilOptEnv` (NACA 4-digit shape optimization with CEM & SB3 PPO + custom lightweight CNN) and `WakeControlEnv` (high-res `320 × 128` Kármán vortex street suppression with strided force sampling).

## Architecture

```text
aero-rl/
├── src/
│   ├── core/                     # Pure C++23 LBM core (zero Python / 3rd-party deps)
│   │   ├── solver_interface.hpp  # ISolver, FieldView, available_backends(), create_solver()
│   │   ├── factory.cpp           # Backend dispatch ("cpu", optional "cuda")
│   │   ├── cpu/                  # Default CPU backend (SoA grid, boundaries, forces, solver)
│   │   └── cuda/                 # Optional CUDA backend (-DENABLE_CUDA=ON, pinned lazy staging)
│   └── bindings/
│       ├── dlpack_bridge.hpp     # Zero-external-dep DLPack C ABI & DeviceFieldView (zero CUDA headers)
│       └── module.cpp            # Thin pybind11 zero-copy layer (depends ONLY on solver_interface.hpp)
├── python/aero_rl/               # AirfoilOptEnv, WakeControlEnv, NACA4/cylinder/splitter geometry, render
├── examples/                     # Airfoil CEM & PPO demos, Karman wake control demo, MLUPS benchmark
├── tests/                        # CTest (physics/conservation/CPU-CUDA parity) & Pytest (bindings, envs)
└── docs/                         # Progress board, ADRs, and README visual assets
```

## Quickstart

```bash
# 1. Create a dedicated Conda environment and install editable CPU package (default, zero CUDA deps)
conda create -y -n aero-rl python=3.12 pip
conda activate aero-rl
pip install -e ".[dev]"

# 1b. (Optional) Rebuild Python extension with CUDA enabled
rm -rf _skbuild
pip install --no-build-isolation -e ".[dev]" \
  -Ccmake.define.ENABLE_CUDA=ON \
  -Ccmake.define.CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc

# 2. Run zero-PyTorch demos (airfoil optimization & high-res Karman wake suppression)
python examples/demo_optimize_airfoil.py --objective lift_to_drag --out-dir outputs/demo
python examples/demo_wake_control.py --backend auto --out-dir outputs/wake

# 3. (Optional) Install RL extras and run multi-process SB3 PPO with custom lightweight CNN
pip install -e ".[rl]"   # Or install CPU/CUDA PyTorch wheel first for your hardware
python examples/train_ppo.py --device auto --n-envs 4 --total-timesteps 2048 --out-dir outputs/ppo

# 4. Run CPU vs. CUDA throughput (MLUPS) and DLPack export latency benchmarks
python examples/benchmark_backends.py
python examples/benchmark_backends.py --dlpack-only

# 5. C++ standalone builds & physics unit tests (CPU-only and optional CUDA isolated)
cmake -B build -DENABLE_CUDA=OFF
cmake --build build && ctest --test-dir build --output-on-failure

cmake -B build-cuda -DENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-cuda && ctest --test-dir build-cuda --output-on-failure

# 6. Python lint & test suite (adapts automatically to available_backends())
ruff check python/ tests/ examples/ && pytest tests/python/
```

## Roadmap

- [x] Project skeleton, strict architecture rules (`GEMINI.md`, `.agents/rules/`), and ADRs (`docs/DECISIONS.md`)
- [x] **Phase 1 — C++23 CPU MVP:** `ISolver` / `FieldView`, D2Q9 TRT/BGK solver, boundary conditions, momentum-exchange forces, and CTest suite
- [x] **Phase 2 — Python Bindings & Packaging:** `CMakeLists.txt`, `pyproject.toml` (`scikit-build-core`), and zero-copy `pybind11` module (`aero_rl._core`)
- [x] **Phase 3 — Gymnasium Environment & Visualization:** `geometry.py`, `AirfoilOptEnv` (passing `check_env`), vorticity computation, and lazy GIF export (`render.py`)
- [x] **Phase 4 — RL Baseline & Demo:** Zero-PyTorch CEM demo, SB3 PPO with custom lightweight CNN (`SubprocVecEnv` + `OMP_NUM_THREADS=1`), cold-start steady verification, and visual results
- [x] **Phase 5B — Optional CUDA 2D Backend:** `-DENABLE_CUDA=ON` GPU D2Q9 solver (`sm_89`, **4,289 MLUPS** / **114×** vs 1T CPU), `~1e-6` CPU/CUDA parity, and zero-invasive GPU execution
- [x] **Phase 5A — Second CFD-RL Task (`WakeControlEnv`):** High-res `320 × 128` Kármán vortex street suppression via detached splitter plate (`Cd -13.9%`, `Cl_rms -58.0%`) with zero changes to `src/core/` or `src/bindings/`
- [x] **Phase 5C-1 — Zero-Copy DLPack GPU Tensor Export:** Pure C ABI `dlpack_bridge.hpp` (`*_device()`, CUDA Event cross-stream sync, GIL-safe deleter), `torch.from_dlpack` GPU VRAM export (**14.3×** faster at `1024 × 512`), and `--device auto|cpu|cuda` PPO support
- [ ] **Phase 5C-2 (v0.2) — 3D D3Q19 Solver:** Standalone 3D D3Q19 solver extension building on reserved `FieldView::nz` (ADR-006)

## Documentation

- [docs/PROGRESS.md](docs/PROGRESS.md) — Current development snapshot, next tasks, and open questions.
- [docs/DECISIONS.md](docs/DECISIONS.md) — Concise Architecture Decision Records (ADRs).
