# aero-rl

[![CI](https://github.com/0jiyejia0/aero-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/0jiyejia0/aero-rl/actions/workflows/ci.yml)

**A lightweight C++23 / CUDA Lattice Boltzmann CFD engine and Gymnasium environment suite for Aerodynamic Shape Optimization & Active Flow Control RL.**

`v1.0.0` · MIT License · Pure C++23 Core (Optional CUDA) · **17.3k MLUPS** · **NSCBC / Vreman / HRR** · **9/9 Bouzidi Envs** · `aero_rl.opt` & Lazy `aero_rl.rl` · GPU-Native DLPack

---

## Visual Showcase

| 3D External STL Wind Tunnel (F1 AMR23 · `2,181 MLUPS`) | 3D STL + $C^1$ FFD + 2nd-Order Bouzidi Auto-Shaping |
| :---: | :---: |
| ![Aston Martin F1 AMR23 GPU 3D Virtual Wind Tunnel](docs/assets/stl_car_wind_tunnel.gif) | ![3D STL + C1 FFD Automotive Rear Auto-Shaping](docs/assets/stl_ffd_optimization.gif) |
| 644k-tri CAD · `320×92×120` in `8.1 s` · `Cl = -0.066` downforce | `Cd -7.4%`, `Cl -10.3%` (`V/V₀ = 90.4%`) · `3.0×` smoother drag |
| **3D Sphere Hairpin-Vortex AFC (`Re = 500` LES)** | **High-AoA Stalled Airfoil Reattachment · Bouzidi DSJA GRU-PPO** |
| ![3D Sphere Hairpin-Vortex Closed-Loop Active Flow Control](docs/assets/sphere3d_afc_3d.gif) | ![High-AoA Stalled Airfoil Reattachment Surface Cp GRU-PPO](docs/assets/airfoil_stall_afc.gif) |
| 4-nozzle 3D ZNMF jets · `C_perp_rms -49% to -63%` | NACA 0015 AoA=20° · 14 wall $C_p$ taps · `Cl +53%`, `L/D 3.03`, `-54%` bubble |

👉 **All 9 environments, cold-start tables, stalled-airfoil reattachment, Bouzidi 2nd-order convergence & Ahmed Body results → [`docs/SHOWCASE.md`](docs/SHOWCASE.md)**

---

## Environment Matrix

| Dimension | Passive Shape / Geometry Optimization | Closed-Loop Active Flow Control (ZNMF Synthetic Jets) |
|---|---|---|
| **2D (D2Q9)** | `AirfoilOptEnv` (NACA 4-digit) · `WakeControlEnv` (detached splitter) | `AirfoilStallAFCEnv` & `VectorizedAirfoilStallAFCEnv` (Bouzidi DSJA) · `CylinderAFCEnv` & `VectorizedCylinderAFCEnv` (`wake` / `surface` POMDP) |
| **3D (D3Q19)** | `STLShapeOptEnv` (arbitrary STL + $C^1$ FFD + Bouzidi) · `Wing3DOptEnv` (finite-span wing) | `Sphere3DAFCEnv` (4-nozzle $\pm y/\pm z$ jets + `ProbeArray3D` / slices) |

## Highlights

- **Pure C++23 / Optional CUDA 2D & 3D LBM Core (`src/core/`):** Single-pass fused D2Q9 & D3Q19 kernels (0-byte CUDA local spill), TRT / BGK / 3rd-order `RR` / Jacob-2018 `HRR`, Smagorinsky & zero-near-wall-viscosity **Vreman LES** (2nd-order half-step wall gradients), `ChannelMovingGround`, **corner-exact non-reflecting `NSCBC` & `Convective` outlets** (`277×`/`659×` lower acoustic reflection), east sponge, Ladd moving walls / synthetic jets, race-free $f^{\text{neq}}$ neighborhood hot-start refill, **sparse 2nd-order Bouzidi curved boundaries** across all **9/9 envs** (`compute_wrench`, multi-part `uint8` `compute_body_wrenches`), and sub-ms VRAM D2D state snapshots.
- **Single-GPU 2D Batched Engine, Per-Slot DR & `aero_rl.rl`:** `IBatchedSolver` (`BatchedCudaSolver` with L2-aware chunking, shared 2nd-order Bouzidi, 32-slot VRAM snapshot pool & per-slot `nu[b]`/`u_inlet[b]` DR + `BatchedCpuSolver`) scales 2D RL up to **17,292 MLUPS** (**17,064 MLUPS** Bouzidi NACA, **`1,008 env steps/s`** cross-$Re$/gust DR, `0.08 ms` VRAM reset), paired with zero-dep **DLPack** and **`aero_rl.rl`** (zero-`torch` ERA/OKID-LQG + lazy PyTorch GPU-Native Asymmetric GRU-PPO & Equivariant Batched SAC).
- **Zero-Dependency CAD, Shape Parameterization & `aero_rl.opt`:** Pure stdlib + NumPy Binary/ASCII STL loader, thin-wall 3-axis voxelizer (`mesh_3d.py`), spatial-hash Bouzidi $q_i$ (`curved_boundary.py`), **2D CST airfoils (`cst.py`)**, tensor-product Bernstein & **local-support Clamped B-Spline 3D FFD** (`ffd_3d.py`), public **`aero_rl.opt`** (`DiagonalCEM`, full-cov `CMAES`, Plug-In EI TuRBO `GPBayesianOptimizer`), and Base64 VTK `.vti` / `.vtp` (`io_vtk.py`).
- **Lean, Typed, Parallel-Safe Python Package:** `gym.make("AeroRL/...")` & native `make_vec` registration, PEP 561 `py.typed`, zero global mutable state, release-safe divergence detection (`is_diverged()`), and strict lazy loading (`import aero_rl` imports only `numpy` and `gymnasium` — never `aero_rl.opt`, `aero_rl.rl`, `torch`, `matplotlib`, `PIL`, `pyvista`, or `scipy`).

## Performance Snapshot

Measured on Intel i7-14700KF + NVIDIA RTX 4070 Ti SUPER (`sm_89`, CUDA 13.0, 0-byte local spill, CPU/CUDA parity `~1e-6`):

| Workload | Result | Notes |
|---|---|---|
| **2D Single-Instance CUDA (`1024 × 512`, TRT)** | **13,843 MLUPS** | **273×** vs 1T CPU · **37.7×** vs OpenMP |
| **3D Single-Instance CUDA (`64×32×32` / `128×64×64`)** | **5,810 / 2,071 MLUPS** | `RR + MovingGround + LES` · Bouzidi adds only `7.4%` (`3,141 MLUPS`) |
| **2D Multi-Env Batched CUDA (`B = 32`, Staircase / Bouzidi NACA)** | **17,292 / 17,064 MLUPS** | **1.69M env steps/s** · `0.08 ms` same-topology VRAM reset |
| **Zero-Copy DLPack Export (3D / Batched 2D)** | **25.0× / 22.5× faster** | `0.27 ms` (`192×96×96`) · `0.37 ms` (`B=64`, `320×128`) |
| **End-to-End GPU-Native RL & Per-Slot DR (`B = 16`, Held-Out)** | **1,102–1,369 env steps/s** | `Re=100` SAC **`+12.15`** (beats CEM) · Airfoil SAC **`+86.1`** (`3.7×` ERA-LQG) · `Re∈[80,800]` DR **`1,102 sps`** (`1.9%` overhead) |

👉 **Full CPU/CUDA/DLPack/Batched & Deep RL benchmark tables (plus *Why 2D Batched, 3D Single-Instance?*) → [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**

## Quickstart

```bash
# 1. Install editable CPU package (default, zero CUDA deps)
conda create -y -n aero-rl python=3.12 pip && conda activate aero-rl
pip install -e ".[dev]"

# 1b. (Optional) Enable CUDA backend
rm -rf _skbuild && pip install --no-build-isolation -e ".[dev]" \
  -Ccmake.define.ENABLE_CUDA=ON -Ccmake.define.CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```

```python
import gymnasium as gym
import aero_rl  # Registers all AeroRL/* Gymnasium IDs

env = gym.make("AeroRL/STLShapeOpt-v0", backend="cpu", use_curved_boundary=True)  # or "cuda"
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
vti_path, vtp_path = env.unwrapped.export_vtk("outputs/run")  # Open directly in ParaView
```

```bash
# Flagship demos (zero PyTorch required for the first two; [rl] required for GRU-PPO)
python examples/demo_stl_ffd_opt.py --backend auto
python examples/wind_tunnel_stl.py --stl your_model.stl --curved --export-vtk
python examples/train_airfoil_stall_afc.py --policy gru --probe-layout surface --backend auto
python examples/train_afc_recurrent.py --policy gru --probe-layout surface --history-len 1 --reynolds 100 --backend auto
```

👉 **All CLI commands, optional `[rl]`/`[viz3d]` extras, C++ CMake builds & test suites → [`docs/USAGE.md`](docs/USAGE.md)**

## Architecture

```text
aero-rl/
├── src/core/          # Pure C++23 LBM core (zero Python / 3rd-party deps)
│   ├── solver_interface.hpp & batched_solver_interface.hpp
│   ├── cpu/{d2q9,d3q19}/    # Default CPU backends (fused OpenMP, single + 2D batched)
│   └── cuda/{d2q9,d3q19}/   # Optional CUDA backends (-DENABLE_CUDA=ON, 0-spill fused)
├── src/bindings/      # Thin pybind11 glue (zero-copy NumPy + zero-dep DLPack; public headers only)
├── python/aero_rl/    # 9 Gymnasium envs (+ registry & py.typed), opt/ (CMA-ES, GP-BO), rl/ (ERA-LQG + lazy PyTorch), FFD/CST/STL/VTK/Bouzidi
├── examples/          # Zero-PyTorch CFD/shape-opt demos, STL wind tunnel & GPU-Native RL benchmark scripts
├── tests/             # CTest (15 CPU / 17 CUDA physics & parity) + Pytest (316 tests)
└── docs/              # Showcase, benchmarks, usage guide, ADRs & progress board
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/SHOWCASE.md`](docs/SHOWCASE.md) | Visual gallery, cold-start tables & code snippets for all 9 envs, F1/Ahmed STL & Bouzidi |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | 2D/3D CPU vs. CUDA MLUPS, DLPack latency, batched scaling, design notes & RL benchmarks |
| [`docs/USAGE.md`](docs/USAGE.md) | Full build options (`CPU`/`CUDA`/`[rl]`/`[viz3d]`), CLI recipes & self-verification commands |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Concise Architecture Decision Records (`ADR-001` – `ADR-037`) |
| [`docs/PROGRESS.md`](docs/PROGRESS.md) | Internal milestone tracker & session handoff snapshot |

## Roadmap

- [x] **v0.1** — Pure C++23 D2Q9 CPU/CUDA core, zero-copy `pybind11` + DLPack, `AirfoilOptEnv`, `WakeControlEnv`, CEM & CNN-PPO
- [x] **v0.2** — Standalone 3D D3Q19 CPU/CUDA + 3D DLPack, `Wing3DOptEnv`, tri-view & PyVista 3D showcase
- [x] **v0.3** — 2D/3D Smagorinsky LES, Ladd moving walls/synthetic jets, sponge outlet, VRAM snapshots, `CylinderAFCEnv` (PPO/SAC/TD3 + `Re=800` LES) & `Sphere3DAFCEnv`
- [x] **v0.4** — Single-pass 0-spill CUDA/OpenMP fusion (`13.8k` / `5.8k` MLUPS), 2D `IBatchedSolver` (`17.3k` MLUPS), `VectorizedCylinderAFCEnv` & full-VRAM Batched PPO (`1,184 steps/s`)
- [x] **v0.5** — 6-DoF multi-part wrenches, `ChannelMovingGround`, 3rd-order `RR`, zero-dep STL/VTK wind tunnel (F1 AMR23 & Ahmed Body), 2D/3D sparse Bouzidi 2nd-order curved boundaries
- [x] **v0.6** — Pure-NumPy 3D $C^1$ Bernstein FFD + `STLShapeOptEnv` (`Cd -7.4%`, `3.0×` smoother drag), wall-mounted surface pressure POMDP & GPU-Native Batched GRU-PPO
- [x] **v0.7** — Shared-geometry 2D batched Bouzidi (`IBatchedSolver`, `17,064 MLUPS`), pure-NumPy `naca4_curved_links`, high-AoA stalled airfoil DSJA (`AirfoilStallAFCEnv` & `VectorizedAirfoilStallAFCEnv`) & Wall-Surface $C_p$ GRU-PPO reattachment (`Cl +53%`, `L/D 3.03`, `-54%` bubble)
- [x] **v0.8** — Zero-copy privileged state, modular GPU-Native RL core (`TanhNormal`, Asymmetric Critic, GRU Aux Observer $R^2(C_l)=0.84$, exact odd equivariance, VRAM Batched SAC) & pure-NumPy ERA/OKID-LQG (`v0.8a`); per-slot `nu[b]`/`u_inlet[b]` GPU DR (`Re∈[80,800]` + gusts, `1,102 sps`), race-free hot-start Refill (`-48%` / `-52%` pressure spikes), and 9/9 env Bouzidi coverage (`v0.8b`, `v0.8.0`)
- [x] **v0.9** — 2D/3D & 2D-batched corner-exact `NSCBC` (`277×`/`659×` lower acoustic reflection, `5.9×` lower 3D Fastback ringing, `1.76×` faster shape-opt evals) & `Convective` outlets, 2nd-order near-wall `Vreman` SGS & `HRR` (`v0.9a`, 0-byte spill); pure-NumPy 3D local-support B-Spline FFD, 2D CST + Bouzidi (`L/D 2.44` vs NACA `2.14`) & full-cov `CMA-ES` / Plug-In EI TuRBO `GP-BO` (`Cd -9.2%` 16D Fastback, `v0.9b`); $f^{\text{neq}}$ refill, 32-slot DR snapshot pool, gust $q_\infty(t)$ & multi-dim RL 3D Sphere SAC (`C_perp_rms -32.9%`, **`v0.9.1`**)
- [x] **v1.0** — Open-source release freeze: public pure-NumPy `aero_rl.opt` & lazy-loaded `aero_rl.rl` subpackages, `gym.make("AeroRL/...")` + native `make_vec` registry, PEP 561 `py.typed`, Linux/macOS CI + wheel packaging, interactive notebook & community docs (**`v1.0.0`**)
- [ ] **v2.0** — Research roadmap: Multi-block AMR + WMLES, multi-jet MARL & Recurrent SAC, discrete adjoint / IBM, and $\delta f_i$ perturbation storage + D3Q27-Cumulant

## License & Attribution

Released under the [MIT License](LICENSE) © Jialin Chen.

*(External 3D F1 render uses [`Aston Martin F1 AMR23 2023.stl`](https://commons.wikimedia.org/wiki/File:Aston_Martin_F1_AMR23_2023.stl) by Redgrund under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0); third-party `.stl` files are not bundled in this repository.)*
