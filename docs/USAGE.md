# Installation, CLI Recipes & Testing Guide

[← Back to README](../README.md) · [Showcase Gallery](SHOWCASE.md) · [Benchmarks](BENCHMARKS.md) · [Architecture Decisions](DECISIONS.md)

## 1. Installation

### Default Pure-CPU Editable Install (Zero CUDA Dependencies)

```bash
conda create -y -n aero-rl python=3.12 pip
conda activate aero-rl
pip install -e ".[dev]"
```

### Optional CUDA Backend Rebuild

Requires an NVIDIA GPU and CUDA Toolkit (`nvcc`):

```bash
rm -rf _skbuild
pip install --no-build-isolation -e ".[dev]" \
  -Ccmake.define.ENABLE_CUDA=ON \
  -Ccmake.define.CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```

### Optional Extras (`[rl]` & `[viz3d]`)

Core `import aero_rl` only loads `numpy` and `gymnasium`. Install optional extras only if needed:

```bash
# Deep RL scripts (PyTorch + Stable-Baselines3; install a CUDA PyTorch wheel first for GPU RL)
pip install -e ".[rl]"

# ParaView-style 3D perspective rendering (PyVista)
pip install -e ".[viz3d]"   # or: pip install "pyvista>=0.44"
```

---

## 2. Public Python API (`gym.make`, `aero_rl.opt`, `aero_rl.rl`)

### Gymnasium Registry (`gym.make` & Native `gym.make_vec`)

Importing `aero_rl` automatically registers all 10 `AeroRL/*` Gymnasium IDs (also discoverable via the `gymnasium.envs` package entry point), with zero heavy optional imports:

```python
import gymnasium as gym
import aero_rl

print(aero_rl.list_registered_envs())

# Single-instance environment (CPU or CUDA)
env = gym.make("AeroRL/AirfoilOptCST-v0", backend="cpu")
obs, info = env.reset(seed=0)
env.close()

# Native GPU-batched vectorized AFC via IBatchedSolver (zero multiprocessing overhead)
vec_env = gym.make_vec(
    "AeroRL/CylinderAFCSurface-v0",
    num_envs=16,
    vectorization_mode="vector_entry_point",
    backend="cuda",  # or "cpu"
)
obs, info = vec_env.reset(seed=0)
vec_env.close()
```

### Pure-NumPy Shape Optimization (`aero_rl.opt`)

`aero_rl.opt` requires only Python stdlib + NumPy (zero `scipy`, `torch`, `cma`, or `botorch`):

```python
import numpy as np
from aero_rl.opt import CMAES, DiagonalCEM, GPBayesianOptimizer

opt = CMAES(dim=9, pop_size=12, sigma0=0.35, maximize=True, seed=0)
for _ in range(10):
    xs = opt.ask()
    opt.tell(xs, [-float(np.sum(x**2)) for x in xs])

bo = GPBayesianOptimizer(dim=16, n_init=18, acquisition="ei", trust_region="auto", seed=0)
cand = bo.ask(batch_size=1)
bo.tell(cand, [-float(np.sum(cand[0] ** 2))])
```

### Pure-NumPy ERA/OKID-LQG & Lazy PyTorch GPU-Native RL (`aero_rl.rl`)

Linear system ID & LQG control (`ERALQGController`, `solve_dare_numpy`, `fit_okid_era`, `build_lqg_from_model`) import and run with **zero `torch` or `scipy`**. PyTorch RL algorithms (`PPOv2Config`, `train_ppo_v2`, `SACConfig`, `train_sac_batched`, `AsymmetricActorCriticGRU`, `BatchedSACAgent`, `ReflectionOp`) are loaded lazily on access (requiring `pip install "aero-rl[rl]"`):

```python
import numpy as np
from aero_rl.rl import dare_residual, solve_dare_numpy  # Pure NumPy (no torch/scipy)

A = np.array([[0.9, 0.2], [-0.1, 0.85]])
B = np.array([[0.0], [1.0]])
P, K = solve_dare_numpy(A, B, np.eye(2), np.array([[0.5]]))
assert dare_residual(A, B, np.eye(2), np.array([[0.5]]), P) < 1e-12

# Optional PyTorch GPU-Native RL (install with: pip install "aero-rl[rl]")
from aero_rl.rl import PPOv2Config, SACConfig, build_cylinder_reflection_op, train_ppo_v2, train_sac_batched
```

---

## 3. Zero-PyTorch CFD & Optimization Demos

All scripts below require only the base install (optional `pyvista` upgrades 3D figures; otherwise they fall back cleanly to `render_3d` slices):

```bash
# 3D STL + C1 FFD + 2nd-order Bouzidi automotive rear auto-shaping
python examples/demo_stl_ffd_opt.py --backend auto --out-dir outputs/stl_ffd_opt

# Drop-in GPU 3D virtual wind tunnel on ANY external .stl model (+ optional Bouzidi & ParaView VTK)
python examples/wind_tunnel_stl.py --stl your_model.stl --curved --export-vtk
python examples/wind_tunnel_stl.py --stl path/to/aston_martin_amr23.stl \
  --name "Aston Martin F1 AMR23" --nose-axis=-y --up-axis=z --export-vtk

# 2D/3D Sparse Bouzidi 2nd-order convergence & sub-grid drag smoothness verification
python examples/demo_bouzidi_accuracy.py --backend auto

# 2D/3D Non-reflecting NSCBC/Convective outlets, Vreman SGS & HRR collision benchmark
python examples/benchmark_numerics_v09a.py --backend auto

# 2D CST + 3D Local B-Spline FFD + pure-NumPy CMA-ES / GP-BO shape-opt benchmark (zero scipy/torch)
python examples/benchmark_shape_opt_v09b.py --backend auto

# 3D Ahmed Body multi-part slant-angle sweep (15/25/30/35 deg)
python examples/demo_ahmed_body.py --backend auto --out-dir outputs/ahmed_body

# 3D Sphere Re=500 LES hairpin-vortex closed-loop AFC (4-nozzle ZNMF jets)
python examples/demo_sphere3d_afc.py --backend auto --out-dir outputs/sphere3d_afc

# 2D Cylinder Re=100 closed-loop ZNMF AFC (CEM)
python examples/demo_cylinder_afc.py --backend auto --out-dir outputs/afc

# 3D Finite-span wing optimization & PyVista 3D wingtip-vortex render
python examples/demo_wing3d_opt.py --backend auto --out-dir outputs/wing3d
python examples/render_wing3d_showcase.py --backend auto --out outputs/wing3d_showcase.gif

# 2D Kármán wake splitter-plate suppression & 2D NACA airfoil optimization
python examples/demo_wake_control.py --backend auto --out-dir outputs/wake
python examples/demo_optimize_airfoil.py --objective lift_to_drag --out-dir outputs/demo
```

---

## 4. Deep RL Training & Benchmarking Scripts

### GPU-Native RL Core (`aero_rl.rl`: Asymmetric Tanh GRU-PPO + Aux / Equivariant Batched SAC) vs. Pure-NumPy ERA/OKID-LQG

Modular pure-PyTorch RL algorithms (`aero_rl.rl`: `distributions.py`, `models.py`, `ppo_v2.py`, `sac_batched.py`, `replay_buffer.py`) and zero-PyTorch/zero-SciPy `era_lqg.py` evaluated strictly on unseen Held-Out shedding phases:

```bash
# Run all 3 Held-Out benchmarks (Re=100 cylinder, Re=800 LES Cp POMDP, AoA=20 stalled airfoil)
python examples/benchmark_rl_v08a.py --backend auto --seeds 0 1 2

# Run an individual benchmark (a | b | c) or merge cached bench_{a,b,c}.json & re-plot
python examples/benchmark_rl_v08a.py --backend auto --seeds 0 1 2 --only a
python examples/benchmark_rl_v08a.py --backend auto --seeds 0 1 2 --only b
python examples/benchmark_rl_v08a.py --backend auto --seeds 0 1 2 --only c
python examples/benchmark_rl_v08a.py --backend auto --only merge
```

### Cross-Re & Unsteady-Gust GPU-Native Domain Randomization (`v0.8b`) + All-9-Env Bouzidi

`IBatchedSolver.set_slot_flow_params(nu=..., u_inlet=...)` assigns independent per-slot viscosity and inlet speed in a single GPU launch (zero extra CUDA kernels, 0-byte local spill), exposed in `VectorizedCylinderAFCEnv` via `reynolds_range`, `gust_amp`, and `gust_period_steps`. Every Gymnasium environment in `aero_rl` (all 9/9) also supports optional 2nd-order Bouzidi curved boundaries via `use_curved_boundary=True` (default `False` on legacy envs for 100% backward compatibility):

```python
import numpy as np
from aero_rl import VectorizedCylinderAFCEnv, Wing3DOptEnv

# 16 parallel slots spanning Re in [100, 600] + +/-12% unsteady sinusoidal gusts + 2nd-order Bouzidi
env = VectorizedCylinderAFCEnv(
    num_envs=16, backend="cuda", probe_layout="surface", history_len=1,
    collision="rr", smagorinsky_cs=0.14, use_curved_boundary=True,
    return_privileged_state=True, reynolds_range=(100.0, 600.0),
    gust_amp=0.12, gust_period_steps=40,
)
# Per-slot solver override directly via IBatchedSolver:
# solver.set_slot_flow_params(nu=np.linspace(0.002, 0.016, 16, dtype=np.float32), u_inlet=None)

# 3D finite-span wing with exact analytical wing3d_curved_links Bouzidi boundaries
wing_env = Wing3DOptEnv(backend="auto", use_curved_boundary=True)
```

### Non-Reflecting Outlets (`NSCBC` / `Convective`), Vreman SGS & HRR Collision (`v0.9a`)

All 2D/3D single-instance solvers (`create_solver`), 2D batched solvers (`create_batched_solver`), and `STLShapeOptEnv` expose backward-compatible CFD numerics options in `SolverConfig` (defaults remain `OutletModel.ZouHePressure`, `SubgridModel.Smagorinsky`, `CollisionModel.TRT`):

```python
from aero_rl import (
    BoundaryCondition, CollisionModel, OutletModel,
    STLShapeOptEnv, SolverConfig, SubgridModel, create_solver,
)

# 3D high-Re turbulent channel with zero near-wall spurious viscosity & non-reflecting east outlet
cfg = SolverConfig(
    nx=192, ny=64, nz=72, nu=0.0038, u_inlet=0.06,
    collision=CollisionModel.HRR, hrr_sigma=0.98,
    smagorinsky_cs=0.16, subgrid=SubgridModel.Vreman,
    boundary=BoundaryCondition.ChannelMovingGround,
    outlet=OutletModel.NSCBC, outlet_sigma=0.25,
)
solver = create_solver("cuda", cfg)

# Directly enable NSCBC + Vreman + HRR inside STLShapeOptEnv (eliminates 1,330-step acoustic ringing)
env = STLShapeOptEnv(
    backend="cuda", collision=CollisionModel.HRR, subgrid=SubgridModel.Vreman,
    outlet=OutletModel.NSCBC, outlet_sigma=0.25, sponge_width=0, sponge_strength=0.0,
)
```

### 3D Local B-Spline FFD, 2D CST Airfoils & Pure-NumPy CMA-ES / GP-BO (`aero_rl.opt`)

`FFDLattice3D(basis="bspline")`, `CSTAirfoilParams` / `cst_curved_links`, and `aero_rl.opt` (`DiagonalCEM`, `CMAES`, `GPBayesianOptimizer`) require zero `scipy`, `torch`, `cma`, or `botorch`:

```python
from aero_rl import AirfoilOptEnv, AirfoilParams, OutletModel, fit_naca4_to_cst
from aero_rl.ffd_3d import make_default_rear_ffd

# 2D CST airfoil environment with Bouzidi curved boundaries, NSCBC & >=12% thickness guard
env_2d = AirfoilOptEnv(
    nx=256, ny=112, chord=48.0, reynolds=300.0,
    param_mode="cst", cst_order=3, min_thickness_ratio=0.12,
    action_mode="absolute", use_curved_boundary=True,
    outlet=OutletModel.NSCBC, use_snapshot=True, randomize_init=False, backend="cuda",
)
cst_naca0012 = fit_naca4_to_cst(AirfoilParams(), order=3)

# 3D 16D local-support Clamped B-Spline rear FFD (n_cp=(6,2,2), degree=(2,1,1), C1 anchored)
# ffd = make_default_rear_ffd(placed_body, basis="bspline", rear_fraction=0.58)
```

```bash
# Full 3-seed Cross-Re [80..800] & +/-25% Gust DR Generalization + Hot-Start Refill Benchmark
python examples/benchmark_dr_v08b.py --backend auto --seeds 0 1 2
```

### High-AoA Stalled Airfoil Bouzidi DSJA Reattachment (Pure PyTorch, Zero SB3)

```bash
# Batched open-loop F+ & static anti-cheat baseline scan (NACA 0015 AoA=20 deg, Re=1500)
python examples/train_airfoil_stall_afc.py --open-loop-scan --backend auto

# Wall-surface 14-tap Cp POMDP GRU-PPO (zero wake probes, 2nd-order Bouzidi ON)
python examples/train_airfoil_stall_afc.py \
  --policy gru --probe-layout surface --num-envs 16 --total-timesteps 38400 --backend auto

# Wake-probe MLP-PPO (49 shear-layer/wake probes, history_len=5)
python examples/train_airfoil_stall_afc.py \
  --policy mlp --probe-layout wake --num-envs 16 --total-timesteps 38400 --backend auto

# Full 3-seed 4-way benchmark + aerospace summary PNG & comparison GIF
python examples/train_airfoil_stall_afc.py --benchmark --backend auto
```

### GPU-Native Batched GRU-PPO & Surface Pressure POMDP (2D Cylinder, Zero SB3)

```bash
# Wall-mounted 12-sensor surface Cp POMDP (Re=100 clean)
python examples/train_afc_recurrent.py \
  --policy gru --probe-layout surface --history-len 1 --reynolds 100 --backend auto

# Noisy wall-mounted surface Cp POMDP under turbulent Re=800 LES
python examples/train_afc_recurrent.py \
  --policy gru --probe-layout surface --history-len 1 --obs-noise-std 0.5 \
  --reynolds 800 --smagorinsky-cs 0.14 --eval-phases 0,260,520,780 \
  --total-timesteps 44800 --backend auto

# Full 3-seed POMDP benchmark (Surface MLP vs Surface GRU vs Wake Oracle)
python examples/benchmark_pomdp_afc.py --backend auto
```

### GPU-Native Batched MLP-PPO & SB3 Multi-Algo Benchmarks

```bash
# Full-VRAM Batched PPO (B=16, Re=100 and Re=800 LES)
python examples/train_afc_batched.py --num-envs 16 --reynolds 100 --backend auto --out-dir outputs/afc_batched
python examples/train_afc_batched.py --num-envs 16 --reynolds 800 --smagorinsky-cs 0.14 \
  --warmup-steps 10000 --eval-phases 0 260 520 780 --total-timesteps 32000 --backend auto
python examples/benchmark_afc_batched.py --backend auto

# Single-env SB3 SAC/PPO/TD3 AFC & 2D airfoil CNN-PPO
python examples/train_afc.py --algo sac --reynolds 100 --backend auto --out-dir outputs/afc_sac
python examples/benchmark_afc.py --algos ppo sac td3 --seeds 0 1 2 --total-timesteps 12000
python examples/train_ppo.py --device auto --n-envs 4 --total-timesteps 2048 --out-dir outputs/ppo
```

### Throughput & DLPack Micro-Benchmarks

```bash
python examples/benchmark_backends.py          # 2D D2Q9 CPU vs OpenMP vs CUDA + DLPack
python examples/benchmark_backends.py --dim 3  # 3D D3Q19 CPU vs OpenMP vs CUDA + 3D DLPack
python examples/benchmark_batched.py           # Multi-env 2D batched scaling (B=4..64)
```

---

## 5. Standalone C++ Builds & Full Self-Verification

```bash
# Pure C++23 CPU build & CTest suite (default ENABLE_CUDA=OFF)
cmake -B build -DENABLE_CUDA=OFF
cmake --build build && ctest --test-dir build --output-on-failure

# Optional isolated CUDA build & CTest suite (includes CPU vs CUDA 2D/3D parity)
cmake -B build-cuda -DENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-cuda && ctest --test-dir build-cuda --output-on-failure

# Python lint & test suite (adapts automatically to available_backends())
ruff check python/ tests/ examples/ && pytest tests/python/
```
