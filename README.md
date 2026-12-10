# aero-rl

> **Status:** **v0.2 Complete** — 2D D2Q9 + 3D D3Q19 CPU & Optional CUDA LBM (**4,289 MLUPS** 2D / **1,373 MLUPS** 3D on RTX 4070 Ti SUPER), zero-copy NumPy & 2D/3D DLPack GPU Tensor bindings (up to **14.3×** 2D / **24.4×** 3D faster observation export), three Gymnasium CFD-RL environments (`Wing3DOptEnv`, `WakeControlEnv`, `AirfoilOptEnv`), orthogonal 3D tri-view visualization, and end-to-end CEM / PPO demos are all live and verified.

A lightweight **C++23 / Python Computational Fluid Dynamics (CFD) environment for Reinforcement Learning**, built on the Lattice Boltzmann Method (LBM) and exposed as a standard [Gymnasium](https://gymnasium.farama.org/) interface.

## Demo 1: 3D Finite-Span Wing Optimization & Wingtip Vortices (`Wing3DOptEnv`)

![3D Finite-Span Wing Perspective Showcase (ParaView / PyVista)](docs/assets/wing3d_showcase_3d.gif)

*(Fixed 45° isometric ParaView-style 3D perspective render via optional `[viz3d]` `PyVista` on a `128 × 64 × 64`, `Re = 100` CUDA D3Q19 run: smooth analytical CAD wing skin, nested red/blue $\omega_x$ wingtip vortex tubes, and seamless-loop animated flow-tracer comets; `Cl/Cd = +0.92`, `Cs = -3.8e-7`.)*

![3D Finite-Span Wing Tri-View Optimization](docs/assets/wing3d_optimization.gif)

### Cold-Start 3D Verification (`96 × 48 × 48`, `c = 18`, `b = 26`, `AR = 1.44`, `Re = 80`, 2,000 LBM steps, 400-step trailing avg)

| Policy | 3D Wing Params `(m, α, twist, λ)` | $C_d$ | $C_l$ | $C_l / C_d$ | Spanwise $C_s$ |
|---|---|---:|---:|---:|---:|
| **Baseline (NACA 0016 Straight)** | `(0.000, +0.0°, +0.0°, 1.00)` | `0.5599` | `0.0000` | `0.0000` | `+6.4e-08` |
| **Random Search (48 evals)** | `(0.011, +14.0°, +7.5°, 0.67)` | `0.6715` | `+0.4193` | `+0.6244` | `+4.3e-08` |
| **CEM (`demo_wing3d_opt.py`)** | `(0.044, +14.6°, +6.1°, 0.80)` | `0.6791` | `+0.4481` | **`+0.6599`** | `-1.2e-07` |

*(Constant-area taper parameterization keeps $S_{\text{ref}} = b \cdot \bar{c}$ invariant to prevent area-shrinkage reward hacking; bottom-right YZ wake slice reveals the counter-rotating 3D wingtip vortex pair; runs end-to-end in ~23 s on RTX 4070 Ti SUPER CUDA.)*

## Demo 2: High-Resolution 2D Kármán Vortex Street Suppression (`WakeControlEnv`, `Re = 100`)

![2D Cylinder Karman Vortex Street Suppression](docs/assets/wake_control.gif)

### Cold-Start Wake Verification (`320 × 128`, `D = 20`, `Re = 100`, 15,000 LBM steps, 3,000-step trailing window)

| Configuration | Splitter Plate `(gap, L, α)` | System $C_{d,\text{mean}}$ | Lift $C_{l,\text{rms}}$ | Drag Change | Lift RMS Change |
|---|---|---:|---:|---:|---:|
| **Uncontrolled Cylinder** | — | `1.6950` | `0.3410` | — | — |
| **CEM Controlled (`demo_wake_control.py`)** | `(1.67D, 1.87D, +0.24°)` | **`1.4593`** | **`0.1433`** | **`-13.9%`** | **`-58.0%`** |

*(Total drag includes both the main cylinder and splitter plate via momentum exchange, preventing reward hacking; runs in ~57 s end-to-end on RTX 4070 Ti SUPER CUDA.)*

## Demo 3: 2D NACA Airfoil Optimization (`AirfoilOptEnv`, `Re = 100`)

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

### 3D D3Q19 Throughput & 4-Channel DLPack Benchmark (`examples/benchmark_backends.py --dim 3`)

Measured on the same RTX 4070 Ti SUPER (`sm_89`, CUDA 13.0) with a 3D sphere obstacle and TRT collision (`warmup=20`, `steps=120`; 3D CPU vs. CUDA field parity `~1e-6` across `rho/ux/uy/uz`):

| Grid (`nx × ny × nz`) | Cells | CPU 1T (MLUPS) | CPU OpenMP (MLUPS) | CUDA (MLUPS) | Speedup vs 1T | Speedup vs OpenMP |
|---|---:|---:|---:|---:|---:|---:|
| `64 × 32 × 32` | 65,536 | 9.5 | 6.5 | **1372.5** | **144.5×** | **211.4×** |
| `128 × 64 × 64` | 524,288 | 9.3 | 23.5 | **931.6** | 99.7× | 39.6× |
| `192 × 96 × 96` | 1,769,472 | 9.2 | 44.1 | **794.9** | 85.9× | 18.0× |

Exporting all 4 macroscopic fields $(\rho, u_x, u_y, u_z)$ directly into a stacked `(4, nz, ny, nx)` PyTorch CUDA Tensor (`iters=100`):

| Grid (`nx × ny × nz`) | Payload (MB) | Pinned Host -> GPU (ms) | DLPack Zero-Copy (ms) | Speedup |
|---|---:|---:|---:|---:|
| `64 × 32 × 32` | 1.00 | 0.369 | **0.098** | **3.8×** |
| `128 × 64 × 64` | 8.00 | 2.404 | **0.170** | **14.2×** |
| `192 × 96 × 96` | 27.00 | 8.283 | **0.340** | **24.4×** |

```python
import torch
from aero_rl import SolverConfig, create_solver

# Transparently dispatches to 3D D3Q19 when nz >= 4 (nz == 1 selects 2D D2Q9)
solver = create_solver("cuda", SolverConfig(nx=128, ny=64, nz=64))
solver.step(100)
# Direct VRAM views synced via CUDA Events (zero PCIe roundtrip; shape (4, 64, 64, 128))
obs_3d_gpu = torch.stack([
    torch.from_dlpack(solver.density_device()),
    torch.from_dlpack(solver.velocity_x_device()),
    torch.from_dlpack(solver.velocity_y_device()),
    torch.from_dlpack(solver.velocity_z_device()),
], dim=0)
```

## Highlights

- **Zero-Dependency C++23 2D & 3D LBM Core (`src/core/`):** Pure C++23 D2Q9 (`nz == 1`) and standalone D3Q19 (`nz >= 4`, zero dimension templates per ADR-006) solvers using SoA memory layout, pre-allocated double buffering (zero heap allocations in `step()`), unified TRT/BGK collision, Zou-He / Hecht-Harting inlet/outlet, half-way bounce-back, and `double` momentum-exchange forces `(fx, fy, fz)`.
- **Pluggable CPU & Optional CUDA Backends:** Default build (`ENABLE_CUDA=OFF`) requires zero CUDA Toolkit/drivers. Enabling `-DENABLE_CUDA=ON` compiles both 2D (`src/core/cuda/`) and 3D (`src/core/cuda/d3q19/`) GPU backends with flat SoA device buffers, register-fused stream+macroscopic kernels, GPU `double` reductions, and pinned host lazy staging.
- **Zero-Copy Python & 2D/3D DLPack GPU Interop (`src/bindings/`):** Minimal `pybind11` glue (`aero_rl._core`, includes ONLY `solver_interface.hpp`, zero CUDA headers) exposing host NumPy read-only views (`(ny, nx)` / `(nz, ny, nx)`) plus zero-external-dependency DLPack device views (`*_device()`, compatible with `torch.from_dlpack` and `np.from_dlpack`) using CUDA Event stream ordering and GIL-safe lifetime management.
- **Parallel-Safe & Numerically Guarded:** Zero global mutable state (safe for `SubprocVecEnv` and per-instance CUDA streams), Release-safe divergence detection (`is_diverged()`), and lazy-imported rendering (`matplotlib`/`PIL` never loaded on `import aero_rl`).
- **Three Ready-to-Run CFD-RL Environments & Baselines:** `Wing3DOptEnv` (3D finite-span wing optimization with compact 3-slice Gym observations + optional 3D DLPack `flow_gpu_tensor()` and orthogonal XY/XZ/YZ tri-view rendering), `WakeControlEnv` (high-res `320 × 128` Kármán vortex street suppression), and `AirfoilOptEnv` (2D NACA 4-digit optimization with CEM & SB3 PPO + custom lightweight CNN).

## Architecture

```text
aero-rl/
├── src/
│   ├── core/                     # Pure C++23 LBM core (zero Python / 3rd-party deps)
│   │   ├── solver_interface.hpp  # ISolver, FieldView, available_backends(), create_solver()
│   │   ├── factory.cpp           # Backend & dimension dispatch ("cpu"/"cuda", 2D nz=1 / 3D nz>=4)
│   │   ├── cpu/
│   │   │   ├── d2q9/             # Default CPU 2D D2Q9 backend (grid, boundaries, forces, solver)
│   │   │   └── d3q19/            # Default CPU 3D D3Q19 backend (grid, boundaries, forces, solver)
│   │   └── cuda/                 # Optional CUDA backends (-DENABLE_CUDA=ON) + shared cuda_utils.hpp
│   │       ├── d2q9/             # CUDA 2D D2Q9 backend (SoA buffers, fused kernels, reductions)
│   │       └── d3q19/            # CUDA 3D D3Q19 backend (SoA buffers, fused kernels, reductions)
│   └── bindings/
│       ├── dlpack_bridge.hpp     # Zero-external-dep DLPack C ABI & DeviceFieldView (zero CUDA headers)
│       └── module.cpp            # Thin pybind11 zero-copy layer (depends ONLY on solver_interface.hpp)
├── python/aero_rl/               # 2D & 3D envs (AirfoilOptEnv, WakeControlEnv, Wing3DOptEnv), geometry & tri-view render
├── examples/                     # 3D wing CEM demo, Karman wake control, 2D airfoil CEM/PPO, 2D/3D MLUPS benchmark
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

# 2. Run zero-PyTorch demos (3D finite-span wing, 2D Karman wake suppression, 2D airfoil)
python examples/demo_wing3d_opt.py --backend auto --out-dir outputs/wing3d
python examples/demo_wake_control.py --backend auto --out-dir outputs/wake
python examples/demo_optimize_airfoil.py --objective lift_to_drag --out-dir outputs/demo

# 3. (Optional) Install RL extras and run multi-process SB3 PPO with custom lightweight CNN
pip install -e ".[rl]"   # Or install CPU/CUDA PyTorch wheel first for your hardware
python examples/train_ppo.py --device auto --n-envs 4 --total-timesteps 2048 --out-dir outputs/ppo

# 3b. (Optional) Install 3D perspective showcase extra (PyVista) and render orbiting 3D wing GIF
pip install "pyvista>=0.44"   # or: pip install -e ".[viz3d]"
python examples/render_wing3d_showcase.py --backend auto --out docs/assets/wing3d_showcase_3d.gif

# 4. Run 2D & 3D CPU vs. CUDA throughput (MLUPS) and DLPack export latency benchmarks
python examples/benchmark_backends.py
python examples/benchmark_backends.py --dim 3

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
- [x] **v0.2a — 3D D3Q19 Core Solver (CPU + CUDA + 3D DLPack):** Standalone `cpu/d3q19/` and `cuda/d3q19/` backends (`nz >= 4`, zero dimension templates), Hecht-Harting 3D Zou-He BCs, `~1e-6` CPU/CUDA parity, **1,373 MLUPS** (`144.5×` vs 1T CPU), and **24.4×** faster 4-channel `(4, nz, ny, nx)` DLPack GPU export
- [x] **v0.2b — 3D Gymnasium Environment, Orthogonal Tri-View & ParaView 3D Showcase:** Standalone `geometry_3d.py` (`sphere_mask`, constant-area `wing3d_mask`), `render_3d.py` (XY/XZ/YZ tri-view), `Wing3DOptEnv` (compact 3-slice observations + 3D DLPack `flow_gpu_tensor()`), GPU CEM demo (`Cl/Cd = +0.660`, `Cs ~ 1e-7`), symmetric `src/core/{cpu,cuda}/{d2q9,d3q19}/` layout, and optional `[viz3d]` PyVista animated 3D flow-tracer showcase (`render_wing3d_showcase.py`)

## Documentation

- [docs/PROGRESS.md](docs/PROGRESS.md) — Current development snapshot, next tasks, and open questions.
- [docs/DECISIONS.md](docs/DECISIONS.md) — Concise Architecture Decision Records (ADRs).
