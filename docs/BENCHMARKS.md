# Performance & RL Benchmarks

[← Back to README](../README.md) · [Showcase Gallery](SHOWCASE.md) · [Usage & CLI](USAGE.md) · [Architecture Decisions](DECISIONS.md)

All measurements below were collected on WSL2 (Ubuntu 24.04) with an **Intel Core i7-14700KF** (28 threads) and an **NVIDIA GeForce RTX 4070 Ti SUPER** (`sm_89`, 66 SMs, 48 MB L2 cache, 672 GB/s GDDR6X, CUDA 13.0). All CUDA kernels (single-instance, batched, `RR`, LES, moving walls, and sparse Bouzidi) compile with **0 bytes of local memory spill** (`nvcc --ptxas-options=-v`), and CPU vs. CUDA macroscopic field parity stays within **`~1e-6`** in `float32`.

- [1. Single-Instance 2D & 3D Throughput + DLPack Export](#1-single-instance-2d--3d-throughput--dlpack-export)
- [2. Multi-Environment 2D Batched Scaling & Design Note](#2-multi-environment-2d-batched-scaling--design-note)
- [3. Deep RL Benchmarks](#3-deep-rl-benchmarks)
  - [3.1 Multi-Algorithm Multi-Seed AFC (PPO / SAC / TD3 vs. CEM)](#31-multi-algorithm-multi-seed-afc-ppo--sac--td3-vs-cem)
  - [3.2 GPU-Native Batched PPO vs. Single-Env SB3](#32-gpu-native-batched-ppo-vs-single-env-sb3)
  - [3.3 Wall-Mounted Surface Pressure POMDP (GRU-PPO vs. MLP-PPO)](#33-wall-mounted-surface-pressure-pomdp-gru-ppo-vs-mlp-ppo)
  - [3.4 High-AoA Stalled Airfoil Active Reattachment (Bouzidi DSJA, `v0.7.0`)](#34-high-aoa-stalled-airfoil-active-reattachment-bouzidi-dsja-v070)
  - [3.5 GPU-Native RL Core (`v0.8a`) vs. Pure-NumPy ERA/OKID-LQG (Held-Out Phases)](#35-gpu-native-rl-core-v08a-vs-pure-numpy-eraokid-lqg-held-out-phases)
  - [3.6 Cross-Re & Unsteady-Gust GPU-Native DR + Hot-Start Refill (`v0.8b` / `v0.9.1`)](#36-cross-re--unsteady-gust-gpu-native-dr--hot-start-refill-v08b--v091)
  - [3.7 3D Sphere Four-Nozzle AFC Deep RL (`act_dim = 2`, `v0.9.1`)](#37-3d-sphere-four-nozzle-afc-deep-rl-act_dim--2-v091)
- [4. CFD Numerics Strengthening: NSCBC/Convective Outlets, Vreman SGS & HRR (`v0.9a` / `v0.9.1`)](#4-cfd-numerics-strengthening-nscbcconvective-outlets-vreman-sgs--hrr-v09a--v091)
- [5. Black-Box Shape Optimization: 2D CST & 3D Local B-Spline FFD (`v0.9b` / `v0.9.1`)](#5-black-box-shape-optimization-2d-cst--3d-local-b-spline-ffd-v09b--v091)

---

## 1. Single-Instance 2D & 3D Throughput + DLPack Export

### 1.1 2D D2Q9 Throughput (`examples/benchmark_backends.py`)

Cylinder obstacle, TRT collision (`warmup=50`, `steps=400`, single-pass fused `Pull-BC-Macro-Collide` kernels):

| Grid (`nx × ny`) | Cells | CPU 1T (MLUPS) | CPU OpenMP (MLUPS) | CUDA (MLUPS) | Speedup vs 1T | Speedup vs OpenMP |
|---|---:|---:|---:|---:|---:|---:|
| `160 × 64` | 10,240 | 86.4 | 294.1 | **1,654.9** | 19.1× | 5.6× |
| `256 × 128` | 32,768 | 89.1 | 523.0 | **4,513.8** | 50.7× | 8.6× |
| `512 × 256` | 131,072 | 83.3 | 484.5 | **11,943.7** | 143.4× | 24.7× |
| `1024 × 512` | 524,288 | 50.7 | 367.1 | **13,842.7** | **272.9×** | **37.7×** |

Exporting 3 macroscopic fields $(\rho, u_x, u_y)$ directly into a stacked `(3, ny, nx)` PyTorch CUDA Tensor via zero-external-dep DLPack (`iters=100`):

| Grid (`nx × ny`) | Payload (MB) | Pinned Host → GPU (ms) | DLPack Zero-Copy (ms) | Speedup |
|---|---:|---:|---:|---:|
| `320 × 128` | 0.47 | 0.186 | **0.084** | **2.2×** |
| `512 × 256` | 1.50 | 0.380 | **0.095** | **4.0×** |
| `1024 × 512` | 6.00 | 1.377 | **0.103** | **13.4×** |

### 1.2 3D D3Q19 Throughput & 4-Channel DLPack (`examples/benchmark_backends.py --dim 3`)

3D sphere obstacle, TRT collision (`warmup=20`, `steps=120`; `128×64×64` `RR + MovingGround + LES` reaches **2,071 MLUPS**, and enabling sparse Bouzidi 2nd-order curved boundaries on `RR + LES + Sponge` maintains **3,141 MLUPS** vs `3,394 MLUPS` — only 7.4% overhead):

| Grid (`nx × ny × nz`) | Cells | CPU 1T (MLUPS) | CPU OpenMP (MLUPS) | CUDA (MLUPS) | Speedup vs 1T | Speedup vs OpenMP |
|---|---:|---:|---:|---:|---:|---:|
| `64 × 32 × 32` | 65,536 | 21.7 | 145.9 | **5,809.6** | **268.0×** | **39.8×** |
| `128 × 64 × 64` | 524,288 | 21.1 | 163.1 | **1,995.0** | 94.7× | 12.2× |
| `192 × 96 × 96` | 1,769,472 | 19.8 | 154.6 | **1,911.6** | 96.7× | 12.4× |

Exporting all 4 macroscopic fields $(\rho, u_x, u_y, u_z)$ into a stacked `(4, nz, ny, nx)` PyTorch CUDA Tensor (`iters=100`):

| Grid (`nx × ny × nz`) | Payload (MB) | Pinned Host → GPU (ms) | DLPack Zero-Copy (ms) | Speedup |
|---|---:|---:|---:|---:|
| `64 × 32 × 32` | 1.00 | 0.302 | **0.093** | **3.2×** |
| `128 × 64 × 64` | 8.00 | 1.823 | **0.145** | **12.5×** |
| `192 × 96 × 96` | 27.00 | 6.761 | **0.271** | **25.0×** |

```python
import torch
from aero_rl import SolverConfig, create_solver

# nz >= 4 selects 3D D3Q19; nz == 1 selects 2D D2Q9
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

---

## 2. Multi-Environment 2D Batched Scaling & Design Note

Measured with `create_batched_solver("cuda" | "cpu", config, batch_size=B)` (`examples/benchmark_batched.py`, L2-aware batch chunking, 0-byte local spill across all 54 batched bulk kernels and 56 batched Bouzidi kernels):

| Workload (`nx × ny`) | Backend | Single `ISolver` (MLUPS) | `B = 4` (MLUPS) | `B = 16` (MLUPS) | `B = 32` (MLUPS) | `B = 64` (MLUPS) | Peak Aggregate Env Steps/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Airfoil TRT `step()` (`160 × 64`) | **CUDA** | 1,190.5 | 4,174.9 | 12,914.1 | **17,292.2** (14.5×) | 14,294.4 (12.0×) | **1,688,694** |
| Airfoil TRT `step()` (`160 × 64`) | CPU OpenMP | 251.1 | 322.8 | 738.6 | 780.0 (3.1×) | **781.5** (3.1×) | **76,319** |
| Cylinder AFC LES+Sponge+Jet `step()` (`320 × 128`) | **CUDA** | 3,421.9 | 11,708.1 | **12,744.2** (3.7×) | 10,575.9 (3.1×) | 10,250.7 (3.0×) | **311,138** |
| Cylinder AFC LES+Sponge+Jet `step()` (`320 × 128`) | CPU OpenMP | 320.5 | 193.8 | **470.9** (1.5×) | 458.8 (1.4×) | 443.8 (1.4×) | **11,498** |
| Cylinder AFC `step_and_sample_forces(100, 100, 5)` (`320 × 128`) | **CUDA** | 4,732.3 | **11,156.1** (2.4×) | 7,997.4 (1.7×) | 8,199.7 (1.7×) | 7,802.5 (1.7×) | **272,365** |
| Cylinder AFC `step_and_sample_forces(100, 100, 5)` (`320 × 128`) | CPU OpenMP | 301.8 | 189.5 | 441.7 (1.5×) | **448.4** (1.5×) | 441.0 (1.5×) | **10,946** |

Selective 1× shared VRAM snapshot restore and batched `(B, 3, ny, nx)` DLPack GPU Tensor export on `320 × 128` (`iters=50`):

| Batch `B` | Payload (MB) | `restore_snapshot_masked` 10% (ms) | `restore_snapshot_masked` 100% (ms) | Pinned Host → GPU (ms) | Batched DLPack (ms) | DLPack Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| `16` | 7.50 | 0.115 | 0.220 | 2.274 | **0.170** | **13.4×** |
| `32` | 15.00 | 0.171 | 0.351 | 4.389 | **0.253** | **17.4×** |
| `64` | 30.00 | 0.177 | 0.718 | 8.334 | **0.370** | **22.5×** |

Shared-geometry 2nd-order Bouzidi curved boundaries on `320 × 128` AFC workloads (`LES + Sponge + Jet`, `warmup=100`, `steps=400`, `examples/benchmark_batched.py --backends cuda --batches 16 32 --curved-only`; `naca4_curved_links` extraction takes **`1.39 ms`** for `K = 306` links):

| Geometry (`320 × 128` AFC) | Batch `B` | Staircase `step()` (MLUPS) | Shared Bouzidi `step()` (MLUPS) | Overhead | Bouzidi `step_and_sample(100,100,5)` (MLUPS) | Same-Topology `restore_snapshot` 10% / 100% (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Cylinder AFC | `16` | 17,774.4 | **13,003.3** | 26.8% | **9,280.4** | 0.074 / 0.142 |
| Cylinder AFC | `32` | 18,551.3 | **14,057.4** | 24.2% | **9,189.6** | 0.082 / 0.234 |
| NACA 0012 AoA=20° AFC | `16` | 18,085.7 | **12,225.5** | 32.4% | **8,935.1** | 0.079 / 0.159 |
| NACA 0012 AoA=20° AFC | `32` | 20,971.4 | **17,063.8** | 18.6% | **11,460.7** | 0.080 / 0.235 |

```python
import torch
from aero_rl import SolverConfig, create_batched_solver

batched = create_batched_solver("cuda", SolverConfig(nx=320, ny=128, smagorinsky_cs=0.14), batch_size=32)
batched.step(100)
obs_gpu = torch.stack([
    torch.from_dlpack(batched.density_device()),
    torch.from_dlpack(batched.velocity_x_device()),
    torch.from_dlpack(batched.velocity_y_device()),
], dim=1)  # shape (B, 3, ny, nx), zero PCIe copy
```

### Design Note: Why 2D Batched, 3D Single-Instance?

On a single desktop GPU (RTX 4070 Ti SUPER: 66 SMs, 48 MB L2 cache, 672 GB/s GDDR6X), 2D and 3D LBM sit in completely different occupancy regimes:

- **2D grids under-utilize the GPU in single-instance mode:** `160 × 64` (40 blocks of 256 threads) and `320 × 128` (160 blocks) cannot fill 66 SMs or hide global-memory latency, capping single-instance throughput at `1,191–3,422 MLUPS`. Batching `B = 16–32` environments in one launch unlocks **3.7×–14.5×** higher GPU utilization (**`12,744–17,292 MLUPS`**, up to `1.69M env steps/s`).
- **3D grids already saturate the GPU in single-instance mode:** A practical 3D wind-tunnel or AFC domain such as `144 × 64 × 64` (2,304 blocks, ~45 MB ping-pong `f` footprint) already saturates all 66 SMs, the 48 MB L2 cache, and the 672 GB/s memory bus (`2,000–2,226 MLUPS` at 152 B/cell fused bandwidth). Packing multiple 3D grids onto one GPU immediately spills out of L2 and contends for the same DRAM bandwidth without net MLUPS gain while multiplying VRAM footprint (~60+ MB per slot).
- **Clean extensibility:** `aero-rl` implements `IBatchedSolver` for 2D where single-GPU speedup is dramatic, and focuses 3D on maximum single-instance fusion and physics fidelity—while reserving `nz` in `IBatchedSolver` / `BatchedFieldView` and 4D `(B, nz, ny, nx)` support in `dlpack_bridge.hpp` for future tiny-grid 3D or multi-GPU batching.

---

## 3. Deep RL Benchmarks

### 3.1 Multi-Algorithm Multi-Seed AFC (PPO / SAC / TD3 vs. CEM)

![Multi-Algorithm Multi-Seed AFC Benchmark](assets/afc_benchmark_summary.png)

Trained on `CylinderAFCEnv` (`Re = 100`, 3 seeds × 12,000 env steps, `randomize_phase=True`, 397-D dimensionless probe obs `history_len=2`) and evaluated deterministically across 4 shedding phases `(0, 325, 650, 975)` (`examples/benchmark_afc.py`):

| Algorithm | 4-Phase Return | Drag Reduction (%) | Lift RMS Suppression (%) | Control Effort $\|a\|_{\text{rms}}$ | Wall Time (s) |
|---|---:|---:|---:|---:|---:|
| **PPO** (`MlpPolicy`, 128×128) | `+10.28 ± 0.40` | **`+10.15 ± 0.13`** | `+51.12 ± 4.33` | `0.311 ± 0.051` | **`77.5 ± 1.5`** |
| **SAC** (`MlpPolicy`, 128×128) | **`+10.49 ± 0.10`** | `+9.06 ± 0.08` | `+57.63 ± 1.83` | **`0.151 ± 0.001`** | `161.6 ± 4.1` |
| **TD3** (`MlpPolicy`, 128×128) | `+9.91 ± 0.19` | `+8.53 ± 0.18` | **`+58.03 ± 2.50`** | `0.180 ± 0.015` | `111.7 ± 1.4` |
| **CEM (13-D Symmetry Prior)** | `+11.30` | `+10.20` | `+64.69` | `0.209` | `~48.0` |

### 3.2 GPU-Native Batched PPO vs. Single-Env SB3

![GPU-Native Batched PPO vs Single-Env SB3 PPO Benchmark](assets/batched_ppo_benchmark.png)

Driving `VectorizedCylinderAFCEnv(num_envs=16)` via `reset_gpu()` / `step_gpu()` keeps DLPack probe observations, sliding history buffers, GAE, and the `128×128` Actor-Critic MLP entirely in VRAM (`examples/benchmark_afc_batched.py`):

| Method & Regime | Timesteps | Throughput (env steps/s) | Train Wall Time (s) | 4-Phase Return | Drag Reduction (%) | Lift RMS Suppression (%) |
|---|---:|---:|---:|---:|---:|---:|
| **v0.3d Single-Env SB3 SAC** (`Re = 100`, 3 seeds) | 12,000 | 74 | 161.6 ± 4.1 | `+10.49 ± 0.10` | `+9.06 ± 0.08` | `+57.63 ± 1.83` |
| **v0.3d Single-Env SB3 PPO** (`Re = 100`, 3 seeds) | 12,000 | 155 | 77.5 ± 1.5 | `+10.28 ± 0.40` | `+10.15 ± 0.13` | `+51.12 ± 4.33` |
| **v0.4 Single-Env SB3 PPO** (`Re = 100`, 3 seeds) | 12,000 | 227 | 53.0 ± 1.8 | `+9.96 ± 0.64` | `+10.12 ± 0.14` | `+41.81 ± 7.72` |
| **GPU-Native Batched PPO (`B=16`)** (`Re = 100`, 3 seeds) | 25,600 | **1,100** (**7.1×** vs v0.3d) | **23.3 ± 0.5** (**3.3×** faster) | **`+10.58 ± 0.37`** | **`+10.19 ± 0.06`** | **`+53.04 ± 4.07`** |
| **v0.3d Single-Env SB3 SAC** (`Re = 800`, LES $C_s = 0.14$) | 14,000 | 71 | 197.3 | `+8.35` | `+25.03` | `+17.25` |
| **GPU-Native Batched PPO (`B=16`)** (`Re = 800`, LES $C_s = 0.14$) | 32,000 | **1,184** (**16.7×** vs SAC) | **27.0** (**7.3×** faster) | **`+8.60`** | **`+26.26`** | **`+24.05`** |

### 3.3 Wall-Mounted Surface Pressure POMDP (GRU-PPO vs. MLP-PPO)

![Wall-Mounted Surface Pressure POMDP Benchmark](assets/pomdp_gru_afc_benchmark.png)

Strict single-frame partial observability (`probe_layout="surface"`, 12 wall-mounted $C_p$ taps, zero wake probes, `history_len=1`) comparing memoryless MLP-PPO vs. full-VRAM **GPU-Native Batched GRU-PPO** (`examples/train_afc_recurrent.py` / `examples/benchmark_pomdp_afc.py`, `B=16`, 3 seeds mean ± std, 4-phase deterministic evaluation):

| Regime & Policy (`B=16`, 3 seeds) | 4-Phase Return | Drag Reduction (%) | Lift RMS Suppression (%) | Effort $\|a\|_{\text{rms}}$ | Throughput (steps/s) |
|---|---:|---:|---:|---:|---:|
| **`Re=100` Clean** — Surface MLP (`12p Cp, h=1`) | `+5.75 ± 0.89` | `+6.65 ± 0.38` | `+43.71 ± 4.52` | `0.304 ± 0.09` | `1,426` |
| **`Re=100` Clean** — **Surface GRU (`12p Cp, h=1`)** | **`+7.15 ± 0.87`** | **`+7.94 ± 0.43`** | `+40.66 ± 5.62` | `0.625 ± 0.07` | **`1,294`** |
| **`Re=100` Clean** — Wake Oracle (`66p p+u+v, h=2`) | `+9.61 ± 0.49` | `+10.06 ± 0.14` | `+40.98 ± 7.44` | `0.541 ± 0.11` | `1,409` |
| **`Re=100` Noisy ($\sigma_{C_p}=0.20$)** — Surface MLP (`h=1`) | `+4.97 ± 0.32` | `+6.33 ± 0.18` | `+17.39 ± 0.14` | `0.397 ± 0.04` | `1,357` |
| **`Re=100` Noisy ($\sigma_{C_p}=0.20$)** — **Surface GRU (`h=1`)** | **`+6.08 ± 0.17`** | **`+7.52 ± 0.29`** | `+7.23 ± 13.36` | `0.558 ± 0.06` | **`1,141`** |
| **`Re=800` LES Clean** — Surface MLP (`12p Cp, h=1`) | `+1.03 ± 1.05` | `+13.21 ± 2.26` | `+1.32 ± 5.04` | `0.857 ± 0.03` | `1,549` |
| **`Re=800` LES Clean** — **Surface GRU (`12p Cp, h=1`)** | **`+5.31 ± 0.84`** | **`+16.56 ± 0.34`** | **`+10.84 ± 4.11`** | `0.866 ± 0.00` | **`1,292`** |
| **`Re=800` LES Clean** — Wake Oracle (`66p p+u+v, h=2`) | `+17.03 ± 0.29` | `+25.88 ± 0.57` | `+19.11 ± 5.91` | `0.882 ± 0.02` | `1,368` |
| **`Re=800` LES Noisy ($\sigma_{C_p}=0.50$)** — Surface MLP (`h=1`) | `-0.49 ± 3.57` | `+13.56 ± 4.21` | `+1.60 ± 6.09` | `0.854 ± 0.01` | `1,559` |
| **`Re=800` LES Noisy ($\sigma_{C_p}=0.50$)** — **Surface GRU (`h=1`)** | **`+4.01 ± 0.95`** | **`+16.11 ± 0.88`** | **`+11.79 ± 5.58`** | `0.851 ± 0.03` | **`1,241`** |

### 3.4 High-AoA Stalled Airfoil Active Reattachment (Bouzidi DSJA, `v0.7.0`)

![High-AoA Stalled Airfoil Active Reattachment Summary](assets/airfoil_stall_afc_summary.png)

Driving `VectorizedAirfoilStallAFCEnv(num_envs=16, use_curved_boundary=True)` on `320 × 160` NACA 0015 (`AoA = 20°`, `chord = 48`, `Re_c = 1,500`, `RR + Smagorinsky LES Cs=0.15 + East Sponge + Shared 2nd-Order Bouzidi + Exact Discrete-ZNMF DSJA`, `n_substeps = 60`, `ramp_chunks = 3`, `max_steps = 80`) with pure-PyTorch full-VRAM PPO / full-episode BPTT GRU-PPO (`rollout_steps = 80`, `38,400` env steps = `480` full episodes per seed, 3 seeds, unified 4-phase `(0, 250, 500, 750)` deterministic evaluation, `examples/train_airfoil_stall_afc.py`):

| Policy / Baseline (`B=16`, 3 seeds) | 4-Phase Return | Mean $C_l$ ($\Delta C_l$) | Mean $C_d$ (Drag Red.) | Mean $L/D$ | Best Seed (Ret / $C_l$ / $L/D$) | Throughput (env steps/s) |
|---|---:|---:|---:|---:|---|---:|
| **Uncontrolled Deep Stall** | `+12.2` | `0.936` (`—`) | `0.539` (`—`) | `1.73` | `—` | `—` |
| **Static `+1` / `-1` (Anti-Cheat)** | `+11.9` / `+16.9` | `0.967` / `0.788` | `0.547` / `0.395` | `1.77` / `2.00` | `—` | `—` |
| **Open-Loop Optimal DSJA ($F^+ = 0.65$)** | `+62.2` | `1.217` (`+30.2%`) | `0.408` (`+24.4%`) | `2.98` | `—` | `—` |
| **Wake MLP-PPO (`49p p+u+v, h=5`)** | `+60.3 ± 14.0` | `1.141` (`+22.1%`) | `0.415` (`+23.0%`) | `2.73 ± 0.22` | `+80.1` / `1.396` (`+49.3%`) / `3.04` | `301` (`~128 s`/seed) |
| **Surface $C_p$ GRU-PPO (`14p Cp, h=1`)** | **`+65.8 ± 10.6`** | **`1.319` (`+41.0%`)** | `0.480` (`+10.9%`) | `2.77 ± 0.21` | **`+73.4` / `1.433` (`+53.2%`) / `3.03`** | **`1,289`** (peak **`1,813`**, `21.2 s`/seed) |

- **Time-Averaged Reattachment Verification (Best Surface $C_p$ GRU-PPO vs. Uncontrolled):** Recirculation area drops by **`-54%`** (`325 → 150` cells) while the leading-edge suction peak recovers from `-Cp = 1.55` (flat stalled plateau `~0.9`) to **`-Cp = 2.75`** using zero wake sensors.

### 3.5 GPU-Native RL Core (`v0.8a`) vs. Pure-NumPy ERA/OKID-LQG (Held-Out Phases)

![v0.8a GPU-Native RL Core vs Pure-NumPy ERA/OKID-LQG Held-Out Benchmark](assets/rl_v08a_benchmark.png)

All numbers below are measured on **strictly unseen Held-Out shedding phases** (`examples/benchmark_rl_v08a.py`, RTX 4070 Ti SUPER CUDA, `B = 16`, 3 seeds mean ± std). Training uses randomized phases; checkpoint selection, 13D CEM optimization, and ERA/OKID-LQG hyperparameter selection use **only** the 4 validation phases (`Re=100`: `(0, 325, 650, 975)`, `Re=800`: `(0, 260, 520, 780)`, `AoA=20°`: `(0, 250, 500, 750)`), while final evaluation is reported exclusively on the 4 midpoint held-out phases. All Asymmetric policies deploy strictly from wall-surface $C_p$ taps (`h=1`, zero wake sensors).

**Benchmark A — `Re = 100` Laminar Cylinder AFC (Held-Out Phases `(162, 487, 812, 1137)`):**

| Method | Held-Out Return | Drag Reduction (%) | Lift RMS Suppression (%) | Control Effort $\|a\|_{\text{rms}}$ | Train Time (s) / Throughput |
|---|---:|---:|---:|---:|---:|
| Uncontrolled | `-2.77` | `0.00` | `0.00` | `0.00` | `—` |
| **Pure-NumPy ERA/OKID-LQG** (Surface `12p`) | `+0.37` | `+2.39` | `+21.67` | `0.23` | `~3 s` (360-step PRBS) |
| **Pure-NumPy ERA/OKID-LQG** (Wake `66p` → 16 POD) | `+5.01` | `+6.35` | `+0.88` | `0.27` | `~3 s` (360-step PRBS) |
| 13D Hand-Crafted Symmetry CEM (Val-tuned) | `+11.74` | `+10.10` | `+77.02` | `0.12` | `~55 s` |
| **Equivariant Tanh-PPO** (Wake `h=2`, 3 seeds) | `+10.62 ± 0.10` | `+9.61 ± 0.19` | `+64.10 ± 0.90` | `0.13 ± 0.01` | **`30.3 ± 0.2 s`** (`1,266 sps`) |
| **Equivariant Batched SAC** (Wake `h=2`, 3 seeds) | **`+12.15 ± 0.01`** | **`+10.26 ± 0.03`** | **`+79.75 ± 1.40`** | **`0.07 ± 0.01`** | `121.5 ± 0.2 s` (`263 sps`) |

**Benchmark B — `Re = 800` Turbulent LES Wall-Surface $C_p$ POMDP (`12p, h=1`, Held-Out Phases `(130, 390, 650, 910)`):**

Uncontrolled baseline: `Ret = -24.23`, $C_d = 2.190$, $C_{l,\text{rms}} = 1.025$. **Wake Oracle Upper Bound** (`66p p+u+v, h=2`, Equiv. Tanh-PPO, 3 seeds): **`Ret = +15.94 ± 2.26`** (`Cd -23.24 ± 1.52%`, `Cl_rms -33.23 ± 2.19%`, `1,331 sps`).

| Regime & Surface-Only Policy (`12p Cp, h=1`, Zero Wake at Deployment) | Held-Out Return | Drag Reduction (%) | Lift RMS Suppression (%) | Effort $\|a\|_{\text{rms}}$ | Throughput (env steps/s) |
|---|---:|---:|---:|---:|---:|
| **Clean ($\sigma=0$)** — Pure-NumPy ERA/OKID-LQG | `-14.71` | `+8.51` | `-13.28` | `0.70` | `—` |
| **Clean ($\sigma=0$)** — v0.6b Surface GRU-PPO (vanilla) | `-0.30 ± 3.82` | `+9.20 ± 3.06` | `-1.66 ± 10.11` | `0.86 ± 0.01` | `1,302` |
| **Clean ($\sigma=0$)** — **Asym. Equiv. Tanh GRU-PPO + Aux** | **`+10.00 ± 0.21`** | `+17.28 ± 0.72` | **`+23.96 ± 5.49`** | **`0.60 ± 0.01`** | **`1,261`** (`60.9 s`/seed) |
| **Clean ($\sigma=0$)** — **Asym. Equiv. Batched SAC** | **`+11.57 ± 2.25`** | **`+19.17 ± 1.72`** | `+14.31 ± 4.65` | `0.76 ± 0.01` | `264` (`145.4 s`/seed) |
| **Noisy ($\sigma_{C_p}=0.50$)** — Pure-NumPy ERA/OKID-LQG | `-11.62` | `+14.81` | `-11.94` | `0.79` | `—` |
| **Noisy ($\sigma_{C_p}=0.50$)** — v0.6b Surface GRU-PPO (vanilla) | `-0.43 ± 2.76` | `+10.52 ± 2.37` | `-3.65 ± 2.15` | `0.82 ± 0.05` | `1,302` |
| **Noisy ($\sigma_{C_p}=0.50$)** — Asym. Equiv. Batched SAC (memoryless) | `+2.74 ± 4.96` | `+15.60 ± 4.22` | `+6.01 ± 2.34` | `0.74 ± 0.02` | `261` (`147.1 s`/seed) |
| **Noisy ($\sigma_{C_p}=0.50$)** — **Asym. Equiv. Tanh GRU-PPO + Aux** | **`+4.33 ± 1.77`** | **`+15.47 ± 1.12`** | **`+8.63 ± 5.67`** | **`0.61 ± 0.01`** | **`1,237`** (`62.1 s`/seed) |

- **Closing the Oracle Gap & Real-Time Force Observer:** On clean wall $C_p$, Asymmetric Batched SAC reaches **`72.6%`** of the full-wake Oracle (`1.38×` gap vs. `3.2×` in v0.6b) while Asymmetric Equivariant Tanh GRU-PPO + Aux reaches **`+10.00 ± 0.21`** (`±0.21` seed variance, best lift suppression `-24.0%`) and takes **#1 under heavy sensor noise ($\sigma_{C_p}=0.50$)**. Deploying solely from the 12 wall pressure taps on held-out phase `130`, the GRU hidden-state auxiliary observer reconstructs instantaneous aerodynamic forces with **$R^2(C_l) = 0.838$ ($r = 0.920$)** and **$R^2(C_d) = 0.518$ ($r = 0.728$)**.

**Benchmark C — `AoA = 20°` Stalled Airfoil Bouzidi DSJA (`14p Cp, h=1`, Held-Out Phases `(125, 375, 625, 875)`):**

| Method (Surface `14p Cp, h=1` Deployment) | Held-Out Return | Mean $C_l$ ($\Delta C_l$) | Mean $C_d$ (Drag Red.) | Mean $L/D$ ($\Delta L/D$) | Train Time (s) / Throughput |
|---|---:|---:|---:|---:|---:|
| Uncontrolled (Deep Stall) | `+12.15` | `0.93` (`—`) | `0.53` (`—`) | `1.74` (`—`) | `—` |
| **Pure-NumPy ERA/OKID-LQG** (Surface `14p`) | `+23.13` | `0.98` (`+5.6%`) | `0.51` (`+4.1%`) | `1.91` (`+10.0%`) | `~4 s` (360-step PRBS) |
| Open-Loop Optimal DSJA ($F^+ = 0.65$) | `+63.09` | `1.23` (`+31.8%`) | **`0.41`** (**`+23.3%`**) | `2.99` (`+71.8%`) | `—` |
| **Asym. Tanh GRU-PPO + Aux** (3 seeds) | **`+67.01 ± 2.69`** | `1.26 ± 0.12` (`+35.4%`) | `0.42 ± 0.03` (`+22.0%`) | `3.01 ± 0.07` (`+73.2%`) | **`56.1 ± 0.6 s`** (`1,369 sps`) |
| **Asym. Batched SAC** (3 seeds) | **`+86.09 ± 1.73`** | **`1.56 ± 0.02`** (**`+67.3%`**) | `0.52 ± 0.01` (`+3.5%`) | **`3.02 ± 0.02`** (**`+73.4%`**) | `134.1 ± 0.4 s` (`286 sps`) |

### 3.6 Cross-Re & Unsteady-Gust GPU-Native DR + Hot-Start Refill (`v0.8b` / `v0.9.1`)

![v0.8b Cross-Re and Unsteady-Gust GPU-Native DR Generalization and Hot-Start Refill Benchmark](assets/dr_generalization_v08b.png)

Using `IBatchedSolver::set_slot_flow_params(nu_b, u_inlet_b)` plus the **`v0.9.1` 8-slot log-$Re$ VRAM snapshot pool** (`save_snapshot_slot` / `restore_snapshot_slot_masked`), instantaneous step-mean gust dynamic-pressure normalization $q_\infty(t)$, and corrected episode-level $C_{l,\text{rms}}$ (`std(cl_mean[half:])`), `VectorizedCylinderAFCEnv` evolves **`B = 16` heterogeneous Reynolds numbers ($Re_b \in [100, 600]$) plus unsteady sinusoidal gusts ($A_g = \pm 12\%$, $T_g = 40$ steps) inside a single GPU launch** (`320 × 128`, `D = 20`, `RR + Smagorinsky LES Cs = 0.14 + East Sponge (32, 0.5) + Bouzidi 2nd-order curved cylinder`, **12 wall-mounted surface $C_p$ taps `h = 1`, completely blind to $Re_b$ and gust phase**, RTX 4070 Ti SUPER CUDA, 3 seeds `0, 1, 2`, Val phases `(100, 350, 600, 850)`, **Held-Out Unseen Test phases `(175, 425, 675, 925)`**, `examples/benchmark_dr_v08b.py`):

- **GPU-Native Batched DR Training Throughput (`B = 16`, `v0.9.1`):**
  - Fixed-`Re=200` Specialist (`Asym. Equiv. Tanh GRU-PPO + Aux`, `64k` steps): **`928.8 ± 121.8 env steps/s`** (`70.2 s`/seed)
  - **GPU-Native DR `Asym. Equiv. Tanh GRU-PPO + Aux`** (`Re ∈ [100, 600]` + `±12%` gust, `K=8` snapshot pool, `64k` steps): **`1,007.5 ± 115.4 env steps/s`** (`64.4 s`/seed)
  - **GPU-Native DR `Asym. Equiv. Batched SAC`** (`38.4k` steps): **`217.5 ± 20.3 env steps/s`** (`178.2 s`/seed)

**Held-Out 7-Re Generalization Sweep (Surface `12p Cp, h=1`, Zero $Re$ Input, 3 seeds mean ± std, `v0.9.1`):**

| Test $Re$ (Regime) | Unc. $C_d$ / $C_{l,\text{rms}}$ | Specialist (`Re=200`) Ret / $\Delta C_d$ / $\Delta C_{l,\text{rms}}$ | **DR GRU-PPO + Aux** Ret / $\Delta C_d$ / $\Delta C_{l,\text{rms}}$ | DR Batched SAC Ret / $\Delta C_d$ / $\Delta C_{l,\text{rms}}$ |
|---|---:|---|---|---|
| **`80`** *(OOD low)* | `1.776` / `0.258` | `+0.85 ± 0.05` / `+4.4%` / `+53.8%` | `-0.12 ± 0.31` / `+3.7%` / `+42.5%` | `-1.31 ± 1.23` / `+4.0%` / `-25.9%` |
| **`100`** *(in-dist)* | `1.716` / `0.315` | `+3.31 ± 0.10` / `+6.6%` / `+65.8%` | `+1.97 ± 0.22` / `+5.8%` / `+55.6%` | `-0.98 ± 2.16` / `+6.1%` / `-51.2%` |
| **`150`** *(in-dist)* | `1.657` / `0.449` | `+7.21 ± 0.25` / `+9.7%` / `+60.0%` | `+5.23 ± 0.30` / `+8.5%` / `+50.8%` | `+2.95 ± 1.96` / `+9.3%` / `-17.7%` |
| **`200`** *(Spec. train)* | `1.660` / `0.559` | **`+11.39 ± 0.45`** / **`+15.8%`** / `+45.8%` | **`+8.92 ± 1.44`** / `+14.2%` / `+42.7%` | `+5.38 ± 2.26` / `+14.2%` / `-13.6%` |
| **`300`** *(in-dist)* | `1.677` / `0.707` | `+14.54 ± 0.31` / `+18.3%` / `+12.6%` | **`+14.16 ± 0.66`** / `+18.4%` / **`+25.5%`** | `+11.92 ± 0.54` / **`+19.3%`** / `+10.0%` |
| **`500`** *(in-dist)* | `1.702` / `0.849` | `+11.87 ± 0.50` / `+22.9%` / `-2.1%` | **`+11.15 ± 1.70`** / `+20.4%` / **`+5.6%`** | `+9.37 ± 1.76` / `+19.2%` / `-3.9%` |
| **`800`** *(OOD LES)* | `1.738` / `0.900` | `+4.55 ± 3.30` / `+20.2 ± 3.9%` / `-14.8%` | `+2.53 ± 1.39` / **`+14.4 ± 0.8%`** / **`-3.8%`** | **`+5.37 ± 0.13`** / **`+20.5 ± 1.7%`** / `-9.4%` |

- **Key Takeaways (`v0.9.1`):** Adding the 8-slot log-$Re$ VRAM snapshot pool eliminates cross-$Re$ reset transients, boosting **DR GRU-PPO + Aux** at `Re = 200` (`+7.06 → +8.92`, `ΔCd +12.8% → +14.2%`) and `Re = 500` (`+10.14 → +11.15`, only method achieving positive lift suppression **`+5.6%`**), while achieving **`2.0×`** better lift suppression than the Specialist at `Re = 300` (**`+25.5%`** vs. `+12.6%`) and **`4.9×`** tighter drag variance / **`3.9×`** less lift amplification at OOD `Re = 800`. Meanwhile, **DR Batched SAC** achieves the top OOD `Re = 800` return (**`+5.37 ± 0.13`**, `ΔCd +20.5%`), whereas the fixed-`Re=200` Specialist retains an edge in the low-Re laminar regime (`Re = 80–200`) thanks to exact odd-reflection equivariance.

**Held-Out Unseen Bipolar `±25%` Gust Impulse (`Re = 200`, step-mean $q_\infty(t)$ normalized, corrected episode `Cl_rms`, 4 Held-Out phases, 0 divergences):**

| Policy (Surface `12p Cp, h=1`, 3 seeds) | Held-Out Return | Drag Reduction (%) | Episode $C_{l,\text{rms}}$ Red. (%) | Step $C_{l,\text{rms}}$ | Effort $\|a\|_{\text{rms}}$ |
|---|---:|---:|---:|---:|---:|
| Uncontrolled (`±25%` gust, $q_\infty(t)$ norm.) | `-12.39` | `0.00` | `0.00` (`0.658`) | `0.254` | `0.00` |
| Specialist (`Re=200`, Equiv. GRU-PPO + Aux) | **`-3.51 ± 0.73`** | `+6.72 ± 0.32` | `-19.05 ± 6.70` | `0.243` | **`0.30 ± 0.00`** |
| **DR GRU-PPO + Aux** (`Re∈[100,600]` + `±12%` sine) | `-4.14 ± 0.64` | `+6.65 ± 0.33` | `-21.23 ± 3.99` | **`0.237`** | `0.32 ± 0.02` |
| **DR Batched SAC** (`Re∈[100,600]` + `±12%` sine) | `-5.06 ± 2.89` | **`+8.82 ± 1.57`** | `-39.82 ± 9.97` | `0.313` | `0.51 ± 0.01` |

**Hot-Start Race-Free Neighborhood Refill (`v0.9.1` $f^{\text{neq}}$ Extrapolation vs. `v0.8b` Pure-$f^{\text{eq}}$ vs. Legacy Zero-Init, `ChannelNoSlip`, `AoA 4° → 8°` morph):**

| Case (Newly Exposed Fluid Cells) | `v0.7` Zero-Init (`×10⁻³`) | `v0.8b` Pure-$f^{\text{eq}}$ (`×10⁻³`) | **`v0.9.1` $f^{\text{neq}}$ Refill (`×10⁻³`)** | Reduction vs. Zero-Init |
|---|---:|---:|---:|---:|
| **2D NACA 0014 (`160×64`, `Re=100`, 20 cells)** — `t=0` / `t=1` | `14.52` / `9.70` | `0.00` / `7.295` | **`0.00`** / **`7.273`** | **`-100%`** (`t=0`) / **`-25.0%`** (`t=1`) |
| **3D Finite-Span Wing (`96×48×48`, `Re=100`, 130 cells)** — Peak max $|\Delta\rho|$ | `20.73` (`t=0`) | `18.07` (`t=1`) | **`17.02`** (`t=1`, `0.00` at `t=0`) | **`-17.9%`** peak |
| **3D Finite-Span Wing (`96×48×48`, `Re=100`, 130 cells)** — Peak RMS $|\Delta\rho|$ | `18.98` (`t=0`) | `9.16` (`t=1`) | **`8.64`** (`t=1`, `0.00` at `t=0`) | **`-54.5%`** RMS |

### 3.7 3D Sphere Four-Nozzle AFC Deep RL (`act_dim = 2`, `v0.9.1`)

Driving `Sphere3DAFCEnv` (`144×64×64`, `D = 16`, `Re = 500`, `TRT + Smagorinsky LES Cs = 0.18 + East Sponge (24, 0.5)`, `obs_dim = 674` raw 3D wake probes `h = 2`, **`act_dim = 2`** four-nozzle ZNMF jets) directly with the generalized multi-dim GPU-native `examples/_rl_core/` (`examples/train_sphere3d_afc.py --algo sac --backend cuda`, exact $y$-mirror `ReflectionOp` $(a_y, a_z) \mapsto (-a_y, +a_z)$, auto `target_entropy = -2.0`, `utd_ratio = 3.0`, `3,000` env steps = 50 episodes in `177.6 s` pure train on RTX 4070 Ti SUPER, evaluated deterministically on phases `(0, 500, 1000)` where `+500 / +1000` are strictly unseen during validation selection):

| Method (3D Sphere `Re=500`, 3-Phase Eval `0 / +500 / +1000`) | 3-Phase Return | Mean $C_d$ ($\Delta C_d$) | Mean $|C_\perp|$ (Red.) | $C_{\perp,\text{rms}}$ (Red. per Phase) | Effort $\|a\|_{\text{rms}}$ |
|---|---:|---:|---:|---|---:|
| **Uncontrolled** (`144×64×64`, LES $C_s=0.18$) | `-2.503` | `0.8244` (`—`) | `0.0517` (`—`) | `0.0520` (`—`) | `0.000` |
| **Multi-Dim Equiv. SAC (`_rl_core`, 3k steps / `178 s`)** | **`-1.603`** | **`0.8228` (`+0.19%`)** | **`0.0455` (`+12.1%`)** | **`0.0349` (`+32.9%` mean: `+18.5% / +42.3% / +36.1%`)** | `0.304` |

---

## 4. CFD Numerics Strengthening: NSCBC/Convective Outlets, Vreman SGS & HRR (`v0.9a` / `v0.9.1`)

![v0.9a Non-Reflecting Outlets, Vreman SGS and HRR Collision Benchmark](assets/cfd_numerics_v09a.png)

Measured on RTX 4070 Ti SUPER CUDA (`examples/benchmark_numerics_v09a.py --backend cuda`, `sm_89`). All **108 new CUDA kernels** (`d2q9/{outlet,batched_outlet,grad_collide,batched_grad_collide}.cu`, `d3q19/{outlet,grad_collide}.cu`) and all **154 existing single-pass fused bulk kernels** (`d2q9/{fused_step,batched_fused_step}.cu`, `d3q19/fused_step.cu`) compile with **0 bytes stack frame / 0 bytes local memory spill** (`nvcc --ptxas-options=-v`), and CPU vs. CUDA parity across all 2D/3D combinations (with Bouzidi + `ChannelMovingGround` + `HRR` + `Vreman` + `NSCBC`/`Convective`) stays within **`6.56e-7 – 1.19e-6`** (`force_diff <= 5.0e-7`).

- **`v0.9.1` East-Outlet Corner/Edge & 2nd-Order Half-Step Near-Wall Gradient Upgrade:** Upgrading `NSCBC` east-outlet corners/edges (`eval_lodi_ghost_dir_{2d,3d}`) preserves lateral wall BCs and samples true diagonal neighbor rows, pushing acoustic pulse energy suppression further to **`277.1×`** (2D, `5.43%` amp) and **`658.8×`** (3D, `3.49%` amp, `> 5×` better than `v0.9a`), slashing 2D Poiseuille east-corner velocity jump to **`0.11%`** (3D duct corner `1.04%`, edge `2.69%`, 2D MovingGround corner `2.39%`); upgrading `step_grad` near-wall stencils to exact 2nd-order half-step Lagrange gradients brings 2D/3D `HRR(0.5)` Couette near-wall error down to **`2.49e-6 / 2.44e-6`** while preserving exact **`0.0`** laminar `Vreman` eddy viscosity.

### 4.1 Acoustic Pulse Reflection & 3D Fastback Bluff-Body Convergence (`sponge=0`)

| Benchmark | `ZouHePressure` (default) | `Convective` (Lou et al. 2013) | `NSCBC` (LODI, $\sigma=0.25$) | `NSCBC` vs. `ZouHe` Gain |
|---|---:|---:|---:|---:|
| **2D Acoustic Pulse (`v0.9.1` corner-exact)** — Reflected $E_r / E_i$ (Amp.) | `81.79%` (`90.44%`) | `6.19%` (`24.88%`, `13.2×`) | **`0.295%`** (**`5.43%`**) | **`277.1×` lower energy** |
| **3D Acoustic Pulse (`v0.9.1` edge/corner-exact)** — Reflected $E_r / E_i$ (Amp.) | `80.38%` (`89.66%`) | `6.12%` (`24.74%`, `13.1×`) | **`0.122%`** (**`3.49%`**) | **`658.8×` lower energy** |
| **3D Fastback (`192×64×72`, `Re=1000`, Bouzidi)** — Tail $\sigma(C_d)$ (220-step env.) | `0.1438` | **`0.0205`** (`7.0×`) | **`0.0245`** | **`5.9×` lower std** (`4.7×` ptp) |
| **3D Fastback (`192×64×72`, $T_{\text{ac}}=1{,}330$)** — $\pm 5\%$ Settling Step | `> 4,400` | `1,700` | **`1,680`** | **`> 2.6×` faster settling** |

### 4.2 Zero Near-Wall Spurious Viscosity (`Vreman` vs. `Smagorinsky`) & High-$Re$ CUDA Throughput

2D developed Poiseuille (`140×12`, `ChannelNoSlip`, $Re=80$, $C_s=0.18$, `TRT` $\Lambda=3/16$):

| Model | Max Velocity Error $|u - u_{\text{exact}}| / u_{\max}$ | Relative $L_2$ Error | Apparent Viscosity $\nu_{\text{app}} / \nu$ | 2D / 3D Couette Diff vs. $C_s=0$ |
|---|---:|---:|---:|---:|
| **Laminar ($C_s = 0.00$)** | `0.053%` | `0.047%` | `0.9978` | `0.0` (reference) |
| **Vreman ($C_s = 0.18$)** | **`0.055%`** | **`0.049%`** | **`0.9970`** | **`0.0`** (exact $\nu_t \equiv 0$) |
| **Static Smagorinsky ($C_s = 0.18$)** | `0.699%` (`12.7×` worse) | `0.586%` (`12.1×` worse) | `1.0784` (`+8.2%` friction) | `2.34e-4 / 1.85e-4` (transient) |

RTX 4070 Ti SUPER CUDA sustained throughput (MLUPS, median of 3 runs) & high-$Re$ stability (`2D 192×96 Re=5,000` / `3D 80×40×40 Re=2,000`, `NSCBC`, `Cs=0.16`):

| Configuration | 3D `128×64×64` (MLUPS) | 2D `512×256` (MLUPS) | 2D Batched `320×128, B=16` (MLUPS) | High-$Re$ `2D 5k / 3D 2k` | CUDA Regs & Spill (`ptxas -v`) |
|---|---:|---:|---:|---|---|
| **`TRT` (default, single-pass)** | `2,385.4` | `9,123.6` | `—` | Diverges at step 192 | `36–78` regs · **0 B spill** |
| **`RR + Smag` (single-pass)** | **`3,149.4`** | **`10,510.2`** | **`13,813.8`** | Stable (`1,200 / 500`) | `36–78` regs · **0 B spill** |
| **`RR + Smag + NSCBC` (sparse east)** | **`2,982.2`** (`5.3%` oh) | `5,424.3` | **`10,348.8`** | Stable (`1,200 / 500`) | `+47–102` regs · **0 B spill** |
| **`RR + Vreman + NSCBC` (2-stage grad)** | **`1,550.8`** | `3,722.5` | `5,391.1` | Stable (`1,200 / 500`) | `37–70` regs · **0 B spill** |
| **`HRR + Vreman + NSCBC` ($\sigma=0.98$)** | **`1,573.2`** | `3,569.1` | **`5,496.5`** | Stable (`1,200 / 500`) | `37–70` regs · **0 B spill** |

---

## 5. Black-Box Shape Optimization: 2D CST & 3D Local B-Spline FFD (`v0.9b` / `v0.9.1`)

![v0.9b 2D CST and 3D Local B-Spline Shape Optimization Benchmark](assets/shape_opt_v09b.png)

All runs below use zero-`scipy`/zero-`torch` pure-NumPy optimizers (`examples/_opt_core/`: `DiagonalCEM`, Hansen 2016 full-covariance `CMAES`, and `v0.9.1` Matérn-5/2 `GPBayesianOptimizer` with noisy Plug-In EI, analytical profile $\hat\sigma_f^2$ + continuous $\eta$ tuning, and auto single-TR TuRBO for `dim >= 8`), equal CFD evaluation budgets, and independent cold-start verification (`examples/benchmark_shape_opt_v09b.py --backend cuda`, RTX 4070 Ti SUPER).

### 5.1 Benchmark A — 2D CST vs. NACA4 Airfoil (`256×112`, `c=48`, `Re=300`, `Bouzidi + NSCBC`, $t_{\max} \ge 12\%$)

Equal budget = `120` hot-start CFD evaluations (`25.6 s` total across all 5 runs); independent cold-start verification = `2,400` warmup + `1,000` averaging steps (locked chord, `|alpha| <= 15°`, `t_max >= 0.12`):

| Method (Independent Cold-Start Verification, `v0.9.1`) | $C_d$ | $C_l$ | $C_l / C_d$ (vs. NACA4) | Max Thickness $t_{\max}$ | $\alpha$ |
|---|---:|---:|---:|---:|---:|
| **Baseline NACA 0012** | `0.2569` | `0.0000` | `0.000` (`—`) | `12.0%` | `0.0°` |
| **4D NACA4 CMA-ES** ($t \ge 12\%$) | `0.3891` | `+0.8311` | `2.136` (`—`) | `13.6%` | `+15.0°` |
| **9D CST Diagonal CEM** | `0.4219` | `+1.0308` | **`2.443` (`+14.4%`)** | `12.1%` | `+14.7°` |
| **9D CST Full-Cov CMA-ES** | **`0.4147`** | `+1.0003` | **`2.412` (`+12.9%`)** | `13.5%` | `+15.0°` |
| **9D CST Plug-In EI / TuRBO GP-BO** *(best hot-start `2.74` at eval 32)* | `0.4991` | **`+1.1464`** | **`2.297` (`+7.5%`)** | `13.4%` | `+15.0°` |

### 5.2 Benchmark B — 3D Local B-Spline FFD Fastback (`192×64×72`, `Re_L=1,000`, `Bouzidi + NSCBC`)

- **NSCBC Per-Evaluation Speedup:** Eliminating the 1,330-step Zou-He longitudinal standing wave reduces evaluation steps from `1,560` (`ZouHe + Sponge`) to `640` (`NSCBC`, zero sponge), delivering a **`1.76×` real-hardware speedup** (`1.02 s → 0.58 s/eval`, full 4-method × 96-eval sweep in `166.6 s`).
- Equal budget = `96` evaluations (`V/V_0 >= 90%`, `>= 2`-cell ground clearance, locked $A_{\text{ref},0}$ / $L_0$); independent cold-start 6-DoF verification = `2,400` warmup + `1,200` Ladd-paired averaging steps:

| Method (Independent Cold-Start 6-DoF, `v0.9.1` corner-exact `NSCBC`) | $C_d$ (Change) | $C_l$ | Pitch $C_{mz}$ | Volume $V / V_0$ |
|---|---:|---:|---:|---:|
| **Baseline (25° Fastback + 4 Stilts)** | `1.6849` (`+0.0%`) | `+0.8342` | `-0.2736` | `100.0%` |
| **Global Bernstein 8D Diagonal CEM** | `1.5424` (`-8.5%`) | `+0.7043` | `-0.2946` | `90.1%` |
| **Local B-Spline 16D Diagonal CEM** | `1.5862` (`-5.9%`) | `+0.8169` | **`-0.2693`** | `90.2%` |
| **Local B-Spline 16D Full-Cov CMA-ES** | **`1.5299` (`-9.2%`)** | `+0.8957` | `-0.3449` | `91.3%` |
| **Local B-Spline 16D Plug-In EI / TuRBO GP-BO** | `1.6122` (`-4.3%`) | **`+0.6562`** | `-0.3148` | **`92.3%`** |
