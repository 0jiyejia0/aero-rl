# aero-rl

**A lightweight C++23 / CUDA Lattice Boltzmann CFD engine and Gymnasium environment suite for Aerodynamic Shape Optimization & Active Flow Control RL.**

`v0.6.0` · MIT License · Pure C++23 Core (Optional CUDA) · **17.3k MLUPS** · **7 Gymnasium Envs** · Zero-Dep STL / VTK / 3D FFD · GPU-Native DLPack

---

## Visual Showcase

| 3D External STL Wind Tunnel (F1 AMR23 · `2,181 MLUPS`) | 3D STL + $C^1$ FFD + 2nd-Order Bouzidi Auto-Shaping |
| :---: | :---: |
| ![Aston Martin F1 AMR23 GPU 3D Virtual Wind Tunnel](docs/assets/stl_car_wind_tunnel.gif) | ![3D STL + C1 FFD Automotive Rear Auto-Shaping](docs/assets/stl_ffd_optimization.gif) |
| 644k-tri CAD · `320×92×120` in `8.1 s` · `Cl = -0.066` downforce | `Cd -7.4%`, `Cl -10.3%` (`V/V₀ = 90.4%`) · `3.0×` smoother drag |
| **3D Sphere Hairpin-Vortex AFC (`Re = 500` LES)** | **Wall-Surface Pressure POMDP · GPU Batched GRU-PPO** |
| ![3D Sphere Hairpin-Vortex Closed-Loop Active Flow Control](docs/assets/sphere3d_afc_3d.gif) | ![Surface-Only Wall Pressure Sensor POMDP GRU-PPO](docs/assets/surface_pomdp_afc.gif) |
| 4-nozzle 3D ZNMF jets · `C_perp_rms -49% to -63%` | 12 wall $C_p$ taps (0 wake probes) · `1,292 steps/s` · beats MLP on `Re=800` LES |

👉 **All 7 environments, cold-start tables, Bouzidi 2nd-order convergence & Ahmed Body results → [`docs/SHOWCASE.md`](docs/SHOWCASE.md)**

---

## Environment Matrix

| Dimension | Passive Shape / Geometry Optimization | Closed-Loop Active Flow Control (ZNMF Synthetic Jets) |
|---|---|---|
| **2D (D2Q9)** | `AirfoilOptEnv` (NACA 4-digit) · `WakeControlEnv` (detached splitter) | `CylinderAFCEnv` (`wake` / `surface` probes + noise) · `VectorizedCylinderAFCEnv` (GPU-Native batched) |
| **3D (D3Q19)** | `STLShapeOptEnv` (arbitrary STL + $C^1$ FFD + Bouzidi) · `Wing3DOptEnv` (finite-span wing) | `Sphere3DAFCEnv` (4-nozzle $\pm y/\pm z$ jets + `ProbeArray3D` / slices) |

## Highlights

- **Pure C++23 / Optional CUDA 2D & 3D LBM Core (`src/core/`):** Single-pass fused D2Q9 & D3Q19 kernels (0-byte CUDA local spill), TRT / BGK / local 3rd-order `CollisionModel::RR`, register-only Smagorinsky LES, `ChannelMovingGround`, east sponge outlet, Ladd moving walls / synthetic jets, **sparse 2nd-order Bouzidi curved boundaries** with Mei-Yu-Shyy 6-DoF wrenches (`compute_wrench`, multi-part `uint8` `compute_body_wrenches`), and sub-ms VRAM D2D state snapshots.
- **Single-GPU 2D Batched Engine + Zero-Copy DLPack:** `IBatchedSolver` (`BatchedCudaSolver` with L2-aware chunking + `BatchedCpuSolver`) scales 2D RL up to **17,292 MLUPS / 1.69M env steps/s**, paired with zero-external-dep 2D/3D/batched **DLPack** (`torch.from_dlpack`) keeping observations, GAE, and PPO/GRU-PPO entirely in GPU VRAM.
- **Zero-Dependency 3D CAD & ParaView Pipeline:** Pure stdlib + NumPy Binary/ASCII STL loader, thin-wall 3-axis voxelizer (`mesh_3d.py`), spatial-hash sub-grid Bouzidi $q_i$ extractor (`curved_boundary.py`), tensor-product Bernstein **$C^1$ 3D FFD** (`ffd_3d.py`), and Base64 VTK `.vti` / `.vtp` exporter (`io_vtk.py`).
- **Lean, Parallel-Safe Python Package:** Zero global mutable state, release-safe divergence detection (`is_diverged()`), and strict lazy loading (`import aero_rl` imports only `numpy` and `gymnasium` — never `torch`, `matplotlib`, `PIL`, or `pyvista`).

## Performance Snapshot

Measured on Intel i7-14700KF + NVIDIA RTX 4070 Ti SUPER (`sm_89`, CUDA 13.0, 0-byte local spill, CPU/CUDA parity `~1e-6`):

| Workload | Result | Notes |
|---|---|---|
| **2D Single-Instance CUDA (`1024 × 512`, TRT)** | **13,843 MLUPS** | **273×** vs 1T CPU · **37.7×** vs OpenMP |
| **3D Single-Instance CUDA (`64×32×32` / `128×64×64`)** | **5,810 / 2,071 MLUPS** | `RR + MovingGround + LES` · Bouzidi adds only `7.4%` (`3,141 MLUPS`) |
| **2D Multi-Env Batched CUDA (`160×64`, `B = 32`)** | **17,292 MLUPS** | **1.69M env steps/s** · `0.17 ms` selective VRAM reset |
| **Zero-Copy DLPack Export (3D / Batched 2D)** | **25.0× / 22.5× faster** | `0.27 ms` (`192×96×96`) · `0.37 ms` (`B=64`, `320×128`) |
| **End-to-End GPU-Native RL (`B = 16`, `Re = 800` LES)** | **1,184–1,292 env steps/s** | Wake PPO `Cd -26.3%` in `27 s` · Surface GRU-PPO `+4.01` vs MLP `-0.49` (noisy) |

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
from aero_rl import STLShapeOptEnv

env = STLShapeOptEnv(backend="cpu", use_curved_boundary=True, objective="aero_balance")  # or "cuda"
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
vti_path, vtp_path = env.export_vtk("outputs/run")  # Open directly in ParaView
```

```bash
# Flagship demos (zero PyTorch required for the first two; [rl] required for GRU-PPO)
python examples/demo_stl_ffd_opt.py --backend auto
python examples/wind_tunnel_stl.py --stl your_model.stl --curved --export-vtk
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
├── python/aero_rl/    # 7 Gymnasium envs, pure-NumPy 3D FFD, STL/VTK I/O, Bouzidi q, probes, render
├── examples/          # Demos, GPU-Native Batched PPO/GRU-PPO trainers & scaling benchmarks
├── tests/             # CTest (12 CPU / 14 CUDA physics & parity) + Pytest (207 tests)
└── docs/              # Showcase, benchmarks, usage guide, ADRs & progress board
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/SHOWCASE.md`](docs/SHOWCASE.md) | Visual gallery, cold-start tables & code snippets for all 7 envs, F1/Ahmed STL & Bouzidi |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | 2D/3D CPU vs. CUDA MLUPS, DLPack latency, batched scaling, design notes & RL benchmarks |
| [`docs/USAGE.md`](docs/USAGE.md) | Full build options (`CPU`/`CUDA`/`[rl]`/`[viz3d]`), CLI recipes & self-verification commands |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Concise Architecture Decision Records (`ADR-001` – `ADR-029`) |
| [`docs/PROGRESS.md`](docs/PROGRESS.md) | Internal milestone tracker & session handoff snapshot |

## Roadmap

- [x] **v0.1** — Pure C++23 D2Q9 CPU/CUDA core, zero-copy `pybind11` + DLPack, `AirfoilOptEnv`, `WakeControlEnv`, CEM & CNN-PPO
- [x] **v0.2** — Standalone 3D D3Q19 CPU/CUDA + 3D DLPack, `Wing3DOptEnv`, tri-view & PyVista 3D showcase
- [x] **v0.3** — 2D/3D Smagorinsky LES, Ladd moving walls/synthetic jets, sponge outlet, VRAM snapshots, `CylinderAFCEnv` (PPO/SAC/TD3 + `Re=800` LES) & `Sphere3DAFCEnv`
- [x] **v0.4** — Single-pass 0-spill CUDA/OpenMP fusion (`13.8k` / `5.8k` MLUPS), 2D `IBatchedSolver` (`17.3k` MLUPS), `VectorizedCylinderAFCEnv` & full-VRAM Batched PPO (`1,184 steps/s`)
- [x] **v0.5** — 6-DoF multi-part wrenches, `ChannelMovingGround`, 3rd-order `RR`, zero-dep STL/VTK wind tunnel (F1 AMR23 & Ahmed Body), 2D/3D sparse Bouzidi 2nd-order curved boundaries
- [x] **v0.6** — Pure-NumPy 3D $C^1$ Bernstein FFD + `STLShapeOptEnv` (`Cd -7.4%`, `3.0×` smoother drag), wall-mounted surface pressure POMDP & GPU-Native Batched GRU-PPO
- [ ] **v0.7 (Next)** — Shared-geometry 2D batched Bouzidi (`IBatchedSolver`) + NACA curved $q_i$ + high-AoA airfoil dynamic-stall synthetic-jet AFC

## License & Attribution

Released under the [MIT License](LICENSE) © Jialin Chen.

*(External 3D F1 render uses [`Aston Martin F1 AMR23 2023.stl`](https://commons.wikimedia.org/wiki/File:Aston_Martin_F1_AMR23_2023.stl) by Redgrund under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0); third-party `.stl` files are not bundled in this repository.)*
