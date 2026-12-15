# aero-rl

> **Status:** **v0.6a Complete (3D STL + C¹ FFD + 2nd-Order Bouzidi Aerodynamic Shape-Optimization RL Environment `STLShapeOptEnv`, version `0.5.0` pending full v0.6 release)** — Full **2D & 3D × Passive Shape / Active Flow Control** 7-environment suite adding **pure-NumPy 3D tensor-product Bernstein FFD (`ffd_3d.py` with precomputed basis caching, exact $C^0$/$C^1$ plane anchoring, strict $z$-symmetry & fold/volume guards)**, **general 3D STL + FFD + sparse Bouzidi RL environment (`STLShapeOptEnv`, locked reference scales, 1-step hydrostatic gauge offset, $\ge 2$-cell ride-height guard, Ladd paired 6-DoF wrenches, sub-ms 3D VRAM snapshot resets, 3D DLPack & `.vti`/`.vtp` export)**, and **GPU 3D automotive rear auto-shaping (`demo_stl_ffd_opt.py`: `2.98×` smoother 1D sub-grid drag with Bouzidi, cold-start CEM `Cd -7.4%` / `Cl -10.3%` at `V/V0 = 90.4%` on RTX 4070 Ti SUPER CUDA)**, built atop the untouched `v0.5.0` pure C++23 / optional CUDA single-pass fused D2Q9 & D3Q19 LBM core (**13,843 MLUPS** 2D / **5,810 MLUPS** 3D single-instance; **17,292 MLUPS** / **1.69M env steps/s** 2D batched; sparse Bouzidi 2nd-order curved boundaries at **3,141 MLUPS** with 0-byte local spill), 6-DoF multi-part wrenches, `ChannelMovingGround`, local 3rd-order `CollisionModel::RR`, Smagorinsky LES, 2D/3D Ladd synthetic jets, **1,100–1,184 env steps/s** GPU-Native Batched PPO, zero-copy NumPy & DLPack GPU Tensors, and ParaView-style PyVista 3D renders.

A lightweight **C++23 / Python Computational Fluid Dynamics (CFD) environment for Reinforcement Learning**, built on the Lattice Boltzmann Method (LBM) and exposed as a standard [Gymnasium](https://gymnasium.farama.org/) interface.

### Complete 2D / 3D × Passive / Active Environment Matrix

| Dimension | Passive Shape / Geometry Optimization | Closed-Loop Active Flow Control (ZNMF Synthetic Jets) |
|---|---|---|
| **2D (D2Q9)** | `AirfoilOptEnv` (NACA 4-digit airfoil) & `WakeControlEnv` (detached splitter plate) | `CylinderAFCEnv` ($\pm 90^\circ$ ZNMF jets, `ProbeArray` / `full_field` + 2D DLPack) & `VectorizedCylinderAFCEnv` (GPU-Native batched) |
| **3D (D3Q19)** | `STLShapeOptEnv` (arbitrary 3D STL + $C^1$ FFD + 2nd-order Bouzidi + 6-DoF + 3D DLPack) & `Wing3DOptEnv` (finite-span wing twist/taper) | `Sphere3DAFCEnv` (4-nozzle $\pm y/\pm z$ ZNMF jets, `ProbeArray3D` / `slices` + 3D DLPack) |

## Demo 0a: 3D STL + C¹ FFD + Bouzidi Automotive Rear Auto-Shaping (`STLShapeOptEnv`, `examples/demo_stl_ffd_opt.py`)

![3D STL + C1 FFD Automotive Rear Auto-Shaping Morph Animation (Surface Cp, Wake Q & FFD Lattice)](docs/assets/stl_ffd_optimization.gif)

![3D STL + C1 FFD Optimization Summary: Baseline vs CEM, Morph Heatmap, 1D Bouzidi Smoothness & Cold-Start 6-DoF](docs/assets/stl_ffd_optimization.png)

Pure-NumPy tensor-product Bernstein 3D FFD (`FFDLattice3D` / `FFDParameterization` in `ffd_3d.py`) coupled with `STLShapeOptEnv` and `v0.5c` sparse 2nd-order Bouzidi curved boundaries (`192 × 64 × 72`, `L = 64`, `Re_L = 1,000`, `CollisionModel.RR + Smagorinsky LES Cs=0.16 + ChannelMovingGround + East Sponge`, zero PyTorch). Anchor planes `fixed_i=(0, 1)` guarantee exact **$C^1$ tangent continuity** with the undeformed front half, strict `z_symmetric=True` preserves bilateral symmetry, locked initial reference area $A_{\text{ref},0}$ / length $L_0$ + volume constraint $V \ge 0.90 V_0$ + $\ge 2$-cell road-clearance guard eliminate reward hacking, and acoustic-period-aligned ($T_{\text{ac}} = 1,320$ steps) Ladd paired 6-DoF averaging with sub-ms 3D VRAM snapshots drives equal-budget (`6 × 16 = 96` evals) CEM vs. Random Search in **168.3 s** (~`1,727–1,767 MLUPS`) on RTX 4070 Ti SUPER CUDA:

| Configuration (Independent Cold-Start: `2,640` Warmup + `2,640` Avg Steps) | $C_d$ (Change) | $C_l$ (Change) | Pitch $C_{mz}$ | Volume $V / V_0$ | Throughput |
|---|---:|---:|---:|---:|---:|
| **Baseline (25° Fastback + 4 Stilts)** | `1.6915` | `+0.8255` | `-0.2819` | `100.0%` | `1,746 MLUPS` |
| **Random Search (96 evals, equal budget)** | `1.6374` (`-3.2%`) | `+0.5584` (`-32.4%`) | `-0.3207` | `92.8%` | `1,767 MLUPS` |
| **CEM 8D $C^1$-FFD (`demo_stl_ffd_opt.py`, Bouzidi)** | **`1.5664` (`-7.4%`)** | **`+0.7403` (`-10.3%`)** | **`-0.3020`** | **`90.4%`** | **`1,727 MLUPS`** |

- **1D FFD Sub-Grid Smoothness Ablation (13 fine sub-voxel steps):** 2nd-order Bouzidi cuts 2nd-difference drag roughness by **`2.98×`** (`0.01186` staircase $\to$ `0.00398` Bouzidi), removing voxel-step plateaus for clean RL shape gradients.
- **Drop-In External STL Mode:** Pass `--stl your_car.stl` to automatically orient, place, wrap a $C^1$ symmetric rear FFD box, optimize, and export ParaView `.vti` + `.vtp` (`Cp`, `disp_mag`, `body_id`).

```python
from aero_rl import STLShapeOptEnv

# Zero-config 3D STL + 8D C1-symmetric rear FFD + 2nd-order Bouzidi RL environment
env = STLShapeOptEnv(backend="cuda", use_curved_boundary=True, objective="aero_balance")
obs, info = env.reset(seed=42)                       # Warmup + sub-ms 3D VRAM snapshot
obs, reward, term, trunc, info = env.step(action)    # Deforms STL -> Bouzidi q -> 6-DoF RR+LES
gpu_flow = env.flow_gpu_tensor()                     # Zero-copy (4, nz, ny, nx) 3D DLPack tensor
vti_path, vtp_path = env.export_vtk("outputs/run")   # ParaView .vti flow + .vtp (Cp, disp_mag)
```

## Demo 0: Zero-Dependency STL 3D Virtual Wind Tunnel (`examples/wind_tunnel_stl.py` & `demo_ahmed_body.py`)

### Real External CAD Showcase — Aston Martin F1 AMR23 (`320 × 92 × 120`, 3.53M Cells, **2,181 MLUPS** CUDA)

![Aston Martin F1 AMR23 GPU 3D Virtual Wind Tunnel (Surface Cp + Animated 3D Flow Tracers)](docs/assets/stl_car_wind_tunnel.gif)

Drop any external Binary/ASCII `.stl` vehicle or aircraft CAD directly into `aero-rl` with zero `trimesh`/`vtk` core dependencies. On the **644,736-triangle Aston Martin F1 AMR23** (`load_stl` in `0.22 s`, thin-wall 3-axis majority + surface voxelization `include_surface=True` in `0.86 s`, preserving multi-element front/rear wings, Halo, T-cam, mirrors, and double-wishbone suspension), RTX 4070 Ti SUPER CUDA solves **5,020 steps in `8.13 s` (`2,181 MLUPS`)** under `CollisionModel.RR + Smagorinsky LES (Cs=0.18) + ChannelMovingGround + East Sponge`:

| Metric | Measured Value (`320 × 92 × 120`, `L = 132`, `Re_L = 2,000`, `u_inlet = 0.06`) |
|---|---|
| **Geometry & Mesh** | `644,736` triangles, `46,153` solid voxels, `A_front = 1,015.0`, blockage `9.19%` |
| **6-DoF Aerodynamics** | **`Cd = 2.0265`**, **`Cl = -0.0655`** (net F1 downforce), `Cs = +0.0093`, `Cm = +0.0027` |
| **GPU Performance** | **`2,181 MLUPS`** (`5,020` steps in **`8.13 s`** on RTX 4070 Ti SUPER, 0-byte local spill) |
| **ParaView Export** | Zero-dependency `.vti` (`rho/cp/mask/velocity/vorticity/q_criterion`) + `.vtp` (smooth `Cp`) |

```bash
# Run the GPU 3D virtual wind tunnel on ANY external .stl model (+ optional ParaView .vti/.vtp & Bouzidi --curved)
python examples/wind_tunnel_stl.py --stl your_model.stl --curved --export-vtk
# Example with explicit CAD axis orientation (e.g., nose along -y, roof along +z)
python examples/wind_tunnel_stl.py --stl path/to/aston_martin_amr23.stl \
  --name "Aston Martin F1 AMR23" --nose-axis=-y --up-axis=z --export-vtk
```

*(3D F1 model attribution: [`Aston Martin F1 AMR23 2023.stl`](https://commons.wikimedia.org/wiki/File:Aston_Martin_F1_AMR23_2023.stl) by **Redgrund** via Wikimedia Commons, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0). Third-party `.stl` files are not bundled in this repository; see [`docs/assets/stl_car_wind_tunnel.png`](docs/assets/stl_car_wind_tunnel.png) for the static HD cover.)*

### Multi-Part Academic Validation — 3D Ahmed Body Slant-Angle Sweep (`examples/demo_ahmed_body.py`)

![3D Ahmed Body Multi-Part Automotive Virtual Wind Tunnel (STL Cp + Q-Criterion)](docs/assets/ahmed_body_wind_tunnel.png)

Full zero-dependency CAD workflow (`save_stl_binary` $\to$ `load_stl` $\to$ `place_mesh_in_tunnel` $\to$ `voxelize_assembly(allow_ground_touch=True)`) on canonical Ahmed et al. (1984) proportions ($1.044 : 0.389 : 0.288 : 0.050$) on `256 × 88 × 104` (`L = 84`, blockage `8.2%`, `Re_L = 1,500`, `CollisionModel.RR`, `Cs = 0.16`, `ChannelMovingGround`) with multi-part `uint8` labels (`body_id = 1` main shell, `body_id = 2` four cylindrical stilts). Running at **~1,900 MLUPS** (`~8.1 s` per angle for 6,550 steps on RTX 4070 Ti SUPER CUDA; where `TRT` diverges at lower `Cs`, local 3rd-order `RR` runs stably with zero spill) with exact 1-step quiescent hydrostatic gauge-pressure correction and Ladd 2-step parity-filtered sampling:

| Rear Slant $\phi$ | Total $C_d$ | Body `id=1` $C_d$ (%) | 4 Stilts `id=2` $C_d$ (%) | Lift $C_l$ | Pitch $C_m$ | Slant $C_p$ | C-Pillar $\Gamma_C$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`15°`** | `1.4642` | `1.3426` (`91.7%`) | `0.1216` (`8.3%`) | `+0.8254` | `-0.2848` | `-0.528` | `0.514` |
| **`25°` (Vortex Peak)** | `1.4637` | `1.3421` (`91.7%`) | `0.1216` (`8.3%`) | **`+0.8278`** | `-0.2842` | `-0.508` | **`0.530`** |
| **`30°`** | `1.4622` | `1.3406` (`91.7%`) | `0.1216` (`8.3%`) | `+0.8148` | `-0.2866` | `-0.490` | `0.517` |
| **`35°` (Separated)** | **`1.4617`** | **`1.3400`** (`91.7%`) | `0.1217` (`8.3%`) | **`+0.7884`** (`-4.8%`) | `-0.2905` | **`-0.475`** | **`0.488`** (`-8.0%`) |

*(At `25°`, twin counter-rotating C-pillar longitudinal vortices roll cleanly down both slant edges, peaking $\Gamma_C = 0.530$ and lift $C_l = +0.828$; at `35°`, the upper vortex arch detaches into a separated wake, dropping $\Gamma_C$ by `-8.0%` and lift by `-4.8%` while stilt drag stays invariant at `0.1216–0.1217`. Standard ParaView `.vti` + `.vtp` files are exported with zero VTK/trimesh dependencies.)*

```python
from aero_rl import (
    BoundaryCondition, CollisionModel, SolverConfig, create_solver,
    export_solver_vti, export_vtp, load_stl, place_mesh_in_tunnel,
    sample_surface_cp, voxelize_assembly,
)

# Zero-dependency STL -> multi-part uint8 mask -> 3D RR + MovingGround -> ParaView .vti/.vtp
body, stilts = load_stl("car_body.stl"), load_stl("car_stilts.stl")
placed = place_mesh_in_tunnel(body, 256, 88, 104, target_length=84.0, ground_clearance=0.0)
mask = voxelize_assembly(
    [(placed.apply(stilts), 2), (placed.mesh, 1)], 256, 88, 104, allow_ground_touch=True
)
solver = create_solver("cuda", SolverConfig(
    nx=256, ny=88, nz=104, nu=0.0045, u_inlet=0.08, smagorinsky_cs=0.16,
    collision=CollisionModel.RR, boundary=BoundaryCondition.ChannelMovingGround,
))
solver.set_obstacle_mask(mask); solver.reset(); solver.step(3000)
parts = solver.compute_body_wrenches(*placed.ref_point)  # per-part 6-DoF (Fx..Mz)
cp = sample_surface_cp(placed.mesh, solver.density(), mask, u_inlet=0.08)
export_solver_vti("flow.vti", solver, mask=mask, include_vorticity=True)
export_vtp("surface.vtp", placed.mesh, cell_scalars={"Cp": cp})
```

### 2nd-Order Curved Boundaries — Sparse Bouzidi (2001) & STL Wall-Distance Extraction (`examples/demo_bouzidi_accuracy.py`)

![2D/3D Sparse Bouzidi 2nd-Order Spatial Convergence and Sub-Grid Drag Smoothness](docs/assets/bouzidi_convergence.png)

To eliminate voxel staircasing and provide smooth aerodynamic force gradients for sub-grid shape optimization (ready for v0.6 FFD-RL), `ISolver::set_curved_boundary_links()` implements **two-stage sparse Bouzidi (2001) overwrite kernels** with exact Mei-Yu-Shyy (2002) momentum exchange and true wall-intersection lever arms ($\mathbf{x}_w = \mathbf{x}_f + q_i \mathbf{c}_i$), keeping bulk single-pass fused kernels **100% untouched** (0-byte CUDA local spill across all 116 new sparse curved kernels, 0% regression when inactive). Pure-NumPy extractors (`cylinder_curved_links`, `sphere_curved_links`, `box_channel_curved_links`, and coarse-grid spatial-hash Möller–Trumbore `mesh_curved_links`) supply sub-grid wall distances $q_i \in (0, 1]$ with zero external dependencies (RTX 4070 Ti SUPER CUDA):

| Benchmark | Half-Way Staircase | Sparse Bouzidi (2001) | Improvement / Overhead |
|---|---:|---:|---:|
| **2D Offset Poiseuille** (`ny = 11..37`, $q_{\text{bot}}=0.25, q_{\text{top}}=0.35$) | order `1.04` (`min 3.19e-2`) | order **`2.16`** (`min 9.51e-4`) | **33.5×** lower error ($O(\Delta x^2)$) |
| **3D Circular Pipe** (`R = 4.8..13.8`, non-integer wall) | order `1.46` (`min 1.73e-2`) | order **`2.42`** (`min 6.98e-4`) | **24.7×** lower error ($O(\Delta x^2)$) |
| **3D Sphere Sub-Grid Shift** (`96×40×40`, `R = 6.2`, $\Delta x \in [0, 1]$) | `std 0.0302` / `ptp 0.1110` | **`std 0.0022`** / **`ptp 0.0070`** | **13.7×** lower std / **15.8×** lower ptp |
| **3D Throughput** (`128×64×64`, `RR+LES+Sponge`, `0.50%` curved cells) | **`3,394 MLUPS`** (untouched) | **`3,141 MLUPS`** | **7.4% overhead** (`0` B spill) |

## Demo 1: 3D Sphere Hairpin-Vortex Active Flow Control (`Sphere3DAFCEnv`, `Re = 500` LES)

![3D Sphere Hairpin-Vortex Closed-Loop Active Flow Control (PyVista Q-Criterion)](docs/assets/sphere3d_afc_3d.gif)

### 3D Hairpin-Vortex Multi-Phase Verification (`144 × 64 × 64`, `D = 16`, `Re = 500`, `smagorinsky_cs = 0.18`, `sponge=(24, 0.5)`)

Without LES (`smagorinsky_cs = 0` or `0.14`), 3D `Re = 500` diverges at step `384`. With 3D Smagorinsky LES (`cs = 0.18`, ~905 MLUPS on RTX 4070 Ti SUPER CUDA), the uncontrolled sphere sheds unsteady 3D hairpin vortices ($St = 0.1031$, $C_d = 0.8218$, $C_{l,\text{rms}} = 0.0329$, $C_{s,\text{rms}} = 0.0373$). An **11-parameter 90°-rotationally equivariant** closed-loop feedback policy sharing zero-bias weights across orthogonal `(y, z)` axes (zero PyTorch, trained via CEM with **0.31 ms** 3D VRAM snapshot resets) breaks up the 3D hairpin vortex arches and suppresses transverse forces across all 3 phases:

| Initial Phase Offset | Uncontrolled $\|C_\perp\| \to$ Controlled | Mean $\|C_\perp\|$ Change | Uncontrolled $C_{\perp,\text{rms}} \to$ Controlled | $C_{\perp,\text{rms}}$ Change |
|---|---:|---:|---:|---:|
| **`+0` steps (train phase)** | `0.0468` $\to$ **`0.0276`** | **`-41.07%`** | `0.0498` $\to$ **`0.0254`** | **`-49.12%`** |
| **`+500` steps (unseen)** | — | **`-47.89%`** | — | **`-62.58%`** |
| **`+1000` steps (unseen)** | — | **`-50.66%`** | — | **`-59.45%`** |

*(4-nozzle $\pm y/\pm z$ spherical-cap jets satisfy exact discrete 3D Ladd zero-net-mass-flux conservation with full momentum-exchange reaction forces; rendered via optional `[viz3d]` `PyVista` at a fixed 45° isometric camera using $\omega_x$-colored 3D Q-criterion isosurfaces and live blowing/suction nozzle cones, with automatic `render_3d` slice fallback.)*

## Demo 2: 2D Closed-Loop Active Flow Control & Multi-Algo RL Benchmark (`CylinderAFCEnv`)

![2D Cylinder Closed-Loop Synthetic-Jet Active Flow Control](docs/assets/cylinder_afc.gif)

### Uncontrolled Benchmark & Multi-Phase Closed-Loop Verification (`320 × 128`, `D = 20`, `Re = 100`, `sponge=(32, 0.5)`)

Uncontrolled zero-padded FFT benchmark (`8,000` LBM steps): **$St = 0.1914$** ($T = 1306.1$ steps, blockage $D/H = 15.6\%$), $C_{d,\text{mean}} = 1.7569$, $C_{l,\text{rms}} = 0.3644$. A 13-parameter zero-bias antisymmetric probe-feedback policy $a_t = \tanh(\mathbf{w}^\top \phi(o_t))$ trained in **51.5 s** on RTX 4070 Ti SUPER CUDA (using **0.05 ms** VRAM D2D snapshot resets, zero PyTorch) generalizes across all 4 quadrants of the vortex-shedding cycle:

| Initial Phase Offset | Uncontrolled $C_d \to$ Controlled $C_d$ | Drag Change | Uncontrolled $C_{l,\text{rms}} \to$ Controlled $C_{l,\text{rms}}$ | Lift RMS Change |
|---|---:|---:|---:|---:|
| **`+0` steps (train phase)** | `1.7678` $\to$ **`1.5853`** | **`-10.32%`** | `0.3491` $\to$ **`0.1116`** | **`-68.02%`** |
| **`+300` steps (unseen)** | `1.7714` $\to$ **`1.5960`** | **`-9.90%`** | `0.3403` $\to$ **`0.1427`** | **`-58.06%`** |
| **`+600` steps (unseen)** | `1.7550` $\to$ **`1.5754`** | **`-10.23%`** | `0.3512` $\to$ **`0.1143`** | **`-67.46%`** |
| **`+900` steps (unseen)** | `1.7739` $\to$ **`1.5963`** | **`-10.01%`** | `0.3448` $\to$ **`0.1358`** | **`-60.62%`** |

*(Symmetric $\pm 90^\circ$ Ladd zero-net-mass-flux synthetic jets include exact momentum-exchange jet reaction thrust to prevent reward hacking; steady-state RMS actuation is only $|a|_{\text{rms}} = 0.189$, elongating the recirculation bubble and suppressing shedding.)*

### Multi-Algorithm Multi-Seed Deep RL Benchmark (`examples/benchmark_afc.py`, `Re = 100`, 3 seeds × 12,000 env steps)

![Multi-Algorithm Multi-Seed AFC Benchmark (PPO / SAC / TD3 vs CEM)](docs/assets/afc_benchmark_summary.png)

All three deep RL algorithms train with `randomize_phase=True` (0.05 ms VRAM snapshot hot-resets across full shedding cycle) on raw 397-D dimensionless probe observations (`history_len=2`) and are evaluated deterministically across 4 evenly spaced shedding phases `(0, 325, 650, 975)` (RTX 4070 Ti SUPER CUDA):

| Algorithm | 4-Phase Return | Drag Reduction (%) | Lift RMS Suppression (%) | Control Effort $\|a\|_{\text{rms}}$ | Wall Time (s) |
|---|---:|---:|---:|---:|---:|
| **PPO** (`MlpPolicy`, 128×128) | `+10.28 ± 0.40` | **`+10.15 ± 0.13`** | `+51.12 ± 4.33` | `0.311 ± 0.051` | **`77.5 ± 1.5`** |
| **SAC** (`MlpPolicy`, 128×128) | **`+10.49 ± 0.10`** | `+9.06 ± 0.08` | `+57.63 ± 1.83` | **`0.151 ± 0.001`** | `161.6 ± 4.1` |
| **TD3** (`MlpPolicy`, 128×128) | `+9.91 ± 0.19` | `+8.53 ± 0.18` | **`+58.03 ± 2.50`** | `0.180 ± 0.015` | `111.7 ± 1.4` |
| **CEM (13-D Symmetry Prior, v0.3c)** | `+11.30` | `+10.20` | `+64.69` | `0.209` | `~48.0` |

### GPU-Native Batched PPO vs. Single-Env Deep RL (`examples/benchmark_afc_batched.py`, `B = 16`, Zero Full-Field PCIe)

![GPU-Native Batched PPO vs Single-Env SB3 PPO Benchmark](docs/assets/batched_ppo_benchmark.png)

Driving `VectorizedCylinderAFCEnv(num_envs=16)` directly via `reset_gpu()` / `step_gpu()` keeps batched DLPack probe observations, sliding history buffers, GAE, and the `128×128` Actor-Critic MLP entirely in VRAM with zero full-field D2H copies and `0.17 ms` selective snapshot resets. Evaluated on the exact same single-environment 4-phase deterministic protocol (RTX 4070 Ti SUPER CUDA):

| Method & Regime | Timesteps | Throughput (env steps/s) | Train Wall Time (s) | 4-Phase Return | Drag Reduction (%) | Lift RMS Suppression (%) |
|---|---:|---:|---:|---:|---:|---:|
| **v0.3d Single-Env SB3 SAC** (`Re = 100`, 3 seeds) | 12,000 | 74 | 161.6 ± 4.1 | `+10.49 ± 0.10` | `+9.06 ± 0.08` | `+57.63 ± 1.83` |
| **v0.3d Single-Env SB3 PPO** (`Re = 100`, 3 seeds) | 12,000 | 155 | 77.5 ± 1.5 | `+10.28 ± 0.40` | `+10.15 ± 0.13` | `+51.12 ± 4.33` |
| **v0.4 Single-Env SB3 PPO** (`Re = 100`, 3 seeds) | 12,000 | 227 | 53.0 ± 1.8 | `+9.96 ± 0.64` | `+10.12 ± 0.14` | `+41.81 ± 7.72` |
| **v0.4.0 GPU-Native Batched PPO (`B=16`)** (`Re = 100`, 3 seeds) | 25,600 | **1,100** (**7.1×** vs v0.3d) | **23.3 ± 0.5** (**3.3×** faster) | **`+10.58 ± 0.37`** | **`+10.19 ± 0.06`** | **`+53.04 ± 4.07`** |
| **v0.3d Single-Env SB3 SAC** (`Re = 800`, LES $C_s = 0.14$) | 14,000 | 71 | 197.3 | `+8.35` | `+25.03` | `+17.25` |
| **v0.4.0 GPU-Native Batched PPO (`B=16`)** (`Re = 800`, LES $C_s = 0.14$) | 32,000 | **1,184** (**16.7×** vs SAC) | **27.0** (**7.3×** faster) | **`+8.60`** | **`+26.26`** | **`+24.05`** |

### High-$Re$ Smagorinsky LES Turbulent Active Flow Control (`Re = 800`, `smagorinsky_cs = 0.14`)

![High-Re Smagorinsky LES Turbulent Cylinder Active Flow Control](docs/assets/cylinder_afc_les.gif)

Without Smagorinsky LES (`smagorinsky_cs = 0`), `Re = 800` diverges at step `1,160`. With register-level LES (`smagorinsky_cs = 0.14`, `sponge=(32, 0.5)`, uncontrolled $St = 0.2402$, $T = 1041$ steps, $C_d = 2.260$, $C_{l,\text{rms}} = 1.029$), both single-env **SAC** (`197.3 s`) and GPU-Native **Batched PPO (`B=16`)** (**27.0 s**, zero divergences) achieve strong 4-phase turbulent drag & lift suppression across `(0, 260, 520, 780)`:

| Configuration (`Re = 800`, LES $C_s = 0.14$) | 4-Phase Return | 4-Phase Mean $C_d$ | Drag Change | 4-Phase Mean $C_{l,\text{rms}}$ | Lift RMS Change |
|---|---:|---:|---:|---:|---:|
| **Uncontrolled LES** | `-33.99` | `2.2596` | — | `1.0287` | — |
| **SAC ZNMF AFC (`train_afc.py`, 14k steps, 197.3 s)** | `+8.35` | `1.6942` | `-25.03%` | `0.8497` | `-17.25%` |
| **GPU-Native Batched PPO (`train_afc_batched.py`, `B=16`, 32k steps, 27.0 s)** | **`+8.60`** | **`1.6660`** | **`-26.26%`** | **`0.7778`** | **`-24.05%`** |

## Demo 3: 3D Finite-Span Wing Optimization & Wingtip Vortices (`Wing3DOptEnv`)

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

## Demo 4: High-Resolution 2D Kármán Vortex Street Suppression (`WakeControlEnv`, `Re = 100`)

![2D Cylinder Karman Vortex Street Suppression](docs/assets/wake_control.gif)

### Cold-Start Wake Verification (`320 × 128`, `D = 20`, `Re = 100`, 15,000 LBM steps, 3,000-step trailing window)

| Configuration | Splitter Plate `(gap, L, α)` | System $C_{d,\text{mean}}$ | Lift $C_{l,\text{rms}}$ | Drag Change | Lift RMS Change |
|---|---|---:|---:|---:|---:|
| **Uncontrolled Cylinder** | — | `1.6950` | `0.3410` | — | — |
| **CEM Controlled (`demo_wake_control.py`)** | `(1.67D, 1.87D, +0.24°)` | **`1.4593`** | **`0.1433`** | **`-13.9%`** | **`-58.0%`** |

*(Total drag includes both the main cylinder and splitter plate via momentum exchange, preventing reward hacking; runs in ~57 s end-to-end on RTX 4070 Ti SUPER CUDA.)*

## Demo 5: 2D NACA Airfoil Optimization (`AirfoilOptEnv`, `Re = 100`)

![2D Airfoil Vorticity Optimization](docs/assets/airfoil_optimization.gif)

![CEM vs Random Optimization Summary](docs/assets/airfoil_optimization_summary.png)

### Cold-Start Steady Aerodynamic Verification (`160 × 64`, `chord = 32`, `Re = 100`, 1800 LBM steps, 600-step trailing avg)

| Policy | Airfoil Parameters `(m, p, t, α)` | $C_d$ | $C_l$ | $C_l / C_d$ | CPU Wall Time |
|---|---|---:|---:|---:|---:|
| **Baseline (NACA 0012)** | `(0.000, 0.40, 0.120, +0.0°)` | `0.5221` | `0.0000` | `0.0000` | — |
| **CEM (`demo_optimize_airfoil.py`)** | `(0.060, 0.20, 0.140, +14.2°)` | `0.7435` | `+1.0901` | **`+1.4661`** | `~29 s` |
| **PPO + Custom CNN (`train_ppo.py`, 2048 steps)** | `(0.009, 0.40, 0.080, +15.0°)` | `0.6259` | `+0.9976` | **`+1.5938`** | `~26 s` |

## CPU vs. CUDA Throughput Benchmark (`examples/benchmark_backends.py`)

Measured on WSL2 (Intel Core i7-14700KF 28-thread CPU + NVIDIA GeForce RTX 4070 Ti SUPER, `sm_89`, CUDA 13.0) with cylinder obstacle and TRT collision (`warmup=50`, `steps=400`, single-pass fused Pull-BC-Macro-Collide kernels with 0-byte spill; CPU vs. CUDA field parity `~1e-6` in `float32`):

| Grid (`nx × ny`) | Cells | CPU 1T (MLUPS) | CPU OpenMP (MLUPS) | CUDA (MLUPS) | Speedup vs 1T | Speedup vs OpenMP |
|---|---:|---:|---:|---:|---:|---:|
| `160 × 64` | 10,240 | 86.4 | 294.1 | **1654.9** | 19.1× | 5.6× |
| `256 × 128` | 32,768 | 89.1 | 523.0 | **4513.8** | 50.7× | 8.6× |
| `512 × 256` | 131,072 | 83.3 | 484.5 | **11943.7** | 143.4× | 24.7× |
| `1024 × 512` | 524,288 | 50.7 | 367.1 | **13842.7** | **272.9×** | **37.7×** |

### Zero-Copy GPU Tensor Export via DLPack (`torch.from_dlpack`, zero external C++ deps)

Exporting 3 macroscopic fields $(\rho, u_x, u_y)$ from the CUDA solver directly into a stacked `(3, ny, nx)` PyTorch CUDA Tensor (`iters=100`, RTX 4070 Ti SUPER):

| Grid (`nx × ny`) | Payload (MB) | Pinned Host -> GPU (ms) | DLPack Zero-Copy (ms) | Speedup |
|---|---:|---:|---:|---:|
| `320 × 128` | 0.47 | 0.186 | **0.084** | **2.2×** |
| `512 × 256` | 1.50 | 0.380 | **0.095** | **4.0×** |
| `1024 × 512` | 6.00 | 1.377 | **0.103** | **13.4×** |

### 3D D3Q19 Throughput & 4-Channel DLPack Benchmark (`examples/benchmark_backends.py --dim 3`)

Measured on the same RTX 4070 Ti SUPER (`sm_89`, CUDA 13.0) with a 3D sphere obstacle and TRT collision (`warmup=20`, `steps=120`; 3D CPU vs. CUDA field parity `~1e-6` across `rho/ux/uy/uz`):

| Grid (`nx × ny × nz`) | Cells | CPU 1T (MLUPS) | CPU OpenMP (MLUPS) | CUDA (MLUPS) | Speedup vs 1T | Speedup vs OpenMP |
|---|---:|---:|---:|---:|---:|---:|
| `64 × 32 × 32` | 65,536 | 21.7 | 145.9 | **5809.6** | **268.0×** | **39.8×** |
| `128 × 64 × 64` | 524,288 | 21.1 | 163.1 | **1995.0** | 94.7× | 12.2× |
| `192 × 96 × 96` | 1,769,472 | 19.8 | 154.6 | **1911.6** | 96.7× | 12.4× |

Exporting all 4 macroscopic fields $(\rho, u_x, u_y, u_z)$ directly into a stacked `(4, nz, ny, nx)` PyTorch CUDA Tensor (`iters=100`):

| Grid (`nx × ny × nz`) | Payload (MB) | Pinned Host -> GPU (ms) | DLPack Zero-Copy (ms) | Speedup |
|---|---:|---:|---:|---:|
| `64 × 32 × 32` | 1.00 | 0.302 | **0.093** | **3.2×** |
| `128 × 64 × 64` | 8.00 | 1.823 | **0.145** | **12.5×** |
| `192 × 96 × 96` | 27.00 | 6.761 | **0.271** | **25.0×** |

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

### Multi-Environment Batched Scaling Benchmark (`examples/benchmark_batched.py`)

Measured with `create_batched_solver("cuda" | "cpu", config, batch_size=B)` on the same Intel i7-14700KF + RTX 4070 Ti SUPER (`sm_89`, 48 MB L2, 0-byte local spill across all 48 batched kernels, L2-aware batch chunking for multi-step loops):

| Workload (`nx × ny`) | Backend | Single `ISolver` (MLUPS) | `B = 4` (MLUPS) | `B = 16` (MLUPS) | `B = 32` (MLUPS) | `B = 64` (MLUPS) | Peak Aggregate Env Steps/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Airfoil TRT `step()` (`160 × 64`) | **CUDA** | 1,190.5 | 4,174.9 | 12,914.1 | **17,292.2** (14.5×) | 14,294.4 (12.0×) | **1,688,694** |
| Airfoil TRT `step()` (`160 × 64`) | CPU OpenMP | 251.1 | 322.8 | 738.6 | 780.0 (3.1×) | **781.5** (3.1×) | **76,319** |
| Cylinder AFC LES+Sponge+Jet `step()` (`320 × 128`) | **CUDA** | 3,421.9 | 11,708.1 | **12,744.2** (3.7×) | 10,575.9 (3.1×) | 10,250.7 (3.0×) | **311,138** |
| Cylinder AFC LES+Sponge+Jet `step()` (`320 × 128`) | CPU OpenMP | 320.5 | 193.8 | **470.9** (1.5×) | 458.8 (1.4×) | 443.8 (1.4×) | **11,498** |
| Cylinder AFC `step_and_sample_forces(100, 100, 5)` (`320 × 128`) | **CUDA** | 4,732.3 | **11,156.1** (2.4×) | 7,997.4 (1.7×) | 8,199.7 (1.7×) | 7,802.5 (1.7×) | **272,365** |
| Cylinder AFC `step_and_sample_forces(100, 100, 5)` (`320 × 128`) | CPU OpenMP | 301.8 | 189.5 | 441.7 (1.5×) | **448.4** (1.5×) | 441.0 (1.5×) | **10,946** |

Selective 1× shared VRAM snapshot restore and batched `(B, 3, ny, nx)` DLPack GPU Tensor export on `320 × 128` (`iters=50`, RTX 4070 Ti SUPER):

| Batch `B` | Payload (MB) | `restore_snapshot_masked` 10% (ms) | `restore_snapshot_masked` 100% (ms) | Pinned Host -> GPU (ms) | Batched DLPack (ms) | DLPack Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| `16` | 7.50 | 0.115 | 0.220 | 2.274 | **0.170** | **13.4×** |
| `32` | 15.00 | 0.171 | 0.351 | 4.389 | **0.253** | **17.4×** |
| `64` | 30.00 | 0.177 | 0.718 | 8.334 | **0.370** | **22.5×** |

```python
import torch
from aero_rl import SolverConfig, create_batched_solver

# Advance B=32 independent 2D flow fields on one GPU with per-slot divergence isolation
batched = create_batched_solver("cuda", SolverConfig(nx=320, ny=128, smagorinsky_cs=0.14), batch_size=32)
batched.step(100)
# Direct (B, 3, ny, nx) CUDA tensor via batched DLPack (zero PCIe copy)
obs_gpu = torch.stack([
    torch.from_dlpack(batched.density_device()),
    torch.from_dlpack(batched.velocity_x_device()),
    torch.from_dlpack(batched.velocity_y_device()),
], dim=1)
```

#### Design Note: Why 2D Batched, 3D Single-Instance?

On a single desktop GPU (e.g. RTX 4070 Ti SUPER: 66 SMs, 48 MB L2 cache, 672 GB/s GDDR6X), 2D and 3D LBM sit in completely different occupancy regimes:

- **2D grids under-utilize the GPU in single-instance mode:** `160 × 64` (10,240 cells = 40 blocks of 256 threads) and `320 × 128` (40,960 cells = 160 blocks) cannot fill 66 SMs or hide global-memory latency, capping single-instance throughput at `1,191–3,422 MLUPS`. Batching `B = 16–32` environments in one launch unlocks **3.7×–14.5×** higher GPU utilization (`12,744–17,292 MLUPS`, up to `1.69M env steps/s`).
- **3D grids already saturate the GPU in single-instance mode:** A practical 3D wind-tunnel or AFC domain such as `144 × 64 × 64` (589,824 cells = 2,304 blocks of 256 threads, ~45 MB ping-pong `f` footprint) already saturates all 66 SMs, the 48 MB L2 cache, and the 672 GB/s memory bus in a single instance (`2,000–2,226 MLUPS` at 152 B/cell fused bandwidth; `128 × 64 × 64` hits `2,071 MLUPS` even with 3rd-order `RR + MovingGround + LES`). Packing multiple 3D grids onto one GPU would immediately spill out of L2 and contend for the same DRAM bandwidth without net MLUPS gain, while multiplying VRAM footprint (~60+ MB per 3D slot).
- **Anti-overengineering with clean future extensibility:** `aero-rl` deliberately implements `IBatchedSolver` for 2D where single-GPU speedup is dramatic, and keeps 3D focused on maximum single-instance fusion and physics fidelity—while reserving `nz` in `IBatchedSolver` / `BatchedFieldView` and 4D `(B, nz, ny, nx)` support in `dlpack_bridge.hpp` for future tiny-grid 3D or multi-GPU batching.

## Highlights

- **Zero-Dependency C++23 2D & 3D LBM Core (`src/core/`):** Pure C++23 D2Q9 (`nz == 1`) and standalone D3Q19 (`nz >= 4`, zero dimension templates per ADR-006) solvers using SoA memory layout, pre-allocated double buffering (zero heap allocations in `step()`), unified TRT/BGK and local 3rd-order Recursive Regularized (`CollisionModel::RR`) collisions, register-only Smagorinsky LES (`smagorinsky_cs`), quadratic east sponge outlet (`sponge_width`, `sponge_strength`), moving-ground road boundary (`BoundaryCondition::ChannelMovingGround`), sparse 2nd-order Bouzidi (2001) curved boundaries (`set_curved_boundary_links` with automatic narrow-gap fallback, Ladd moving-wall compatibility, Mei-Yu-Shyy momentum exchange, and exact $\mathbf{x}_f + q_i\mathbf{c}_i$ lever arms), sparse Ladd moving-wall / synthetic-jet BCs, Zou-He / Hecht-Harting inlet/outlet, 6-DoF aerodynamic wrenches (`compute_wrench`) and multi-part `uint8` (`1..255`) per-body decomposition (`compute_body_wrenches`), device-side Welford `step_and_sample_forces()`, and lazy single-slot VRAM D2D state snapshots (`save_snapshot` / `restore_snapshot`).
- **Pluggable CPU & Optional CUDA Backends:** Default build (`ENABLE_CUDA=OFF`) requires zero CUDA Toolkit/drivers. Enabling `-DENABLE_CUDA=ON` compiles both 2D (`src/core/cuda/d2q9/`) and 3D (`src/core/cuda/d3q19/`) GPU backends with flat SoA device buffers, zero-spill fused kernels, GPU `double` reductions, and pinned host lazy staging.
- **Zero-Copy Python & 2D/3D DLPack GPU Interop (`src/bindings/`):** Minimal `pybind11` glue (`aero_rl._core`, includes ONLY `solver_interface.hpp`, zero CUDA headers) exposing host NumPy read-only views (`(ny, nx)` / `(nz, ny, nx)`) plus zero-external-dependency DLPack device views (`*_device()`, compatible with `torch.from_dlpack` and `np.from_dlpack`) using CUDA Event stream ordering and GIL-safe lifetime management.
- **Zero-Dependency 3D STL CAD Import, Sub-Grid $q_i$ Extraction & ParaView VTK Export (`mesh_3d.py`, `curved_boundary.py`, `io_vtk.py`):** Pure stdlib + NumPy Binary/ASCII STL loader (exact byte-length binary disambiguation, immune to `"solid "` binary headers), exact 2D silhouette union `projected_area()`, mirror-symmetric `z`-slice scanline vectorized voxelization (`voxelize_mesh`, `voxelize_assembly` with `allow_ground_touch` plus `include_surface=True` 3-axis majority + surface rasterization for thin F1 wings/open-seam real CAD), analytical (`cylinder_curved_links`, `sphere_curved_links`, `box_channel_curved_links`) and spatial-hash Möller–Trumbore STL (`mesh_curved_links`) sub-grid wall-distance extractors, fluid-only trilinear surface pressure sampling (`sample_surface_cp`), and Little-Endian Base64 VTK XML `.vti` / `.vtp` export (`export_vti`, `export_solver_vti`, `export_vtp`, verified via `pyvista.read()`).
- **Parallel-Safe & Numerically Guarded:** Zero global mutable state (safe for `SubprocVecEnv` and per-instance CUDA streams), Release-safe divergence detection (`is_diverged()`), and lazy-imported rendering (`matplotlib`/`PIL`/`torch`/`pyvista` never loaded on `import aero_rl`).
- **Seven Ready-to-Run 2D & 3D CFD-RL Environments:** Complete 2D/3D × Passive/Active matrix — `STLShapeOptEnv` (arbitrary 3D STL + pure-NumPy $C^1$ Bernstein FFD + 2nd-order Bouzidi + 6-DoF wrenches + 3D DLPack & VTK export), `Sphere3DAFCEnv` (3D 4-nozzle ZNMF hairpin-vortex AFC with `ProbeArray3D`/`slices` + 3D DLPack `flow_gpu_tensor()`), `CylinderAFCEnv` (2D $\pm 90^\circ$ ZNMF AFC with `ProbeArray`/`full_field` + 2D DLPack `flow_gpu_tensor()`), `VectorizedCylinderAFCEnv` (GPU-Native batched AFC), `Wing3DOptEnv` (3D finite-span wing optimization), `WakeControlEnv` (2D detached splitter-plate wake suppression), and `AirfoilOptEnv` (2D NACA 4-digit optimization).

## Architecture

```text
aero-rl/
├── src/
│   ├── core/                     # Pure C++23 LBM core (zero Python / 3rd-party deps)
│   │   ├── solver_interface.hpp  # ISolver, FieldView, available_backends(), create_solver()
│   │   ├── batched_solver_interface.hpp # IBatchedSolver, BatchedFieldView, create_batched_solver()
│   │   ├── validation.hpp        # Shared internal config, relaxation & moving-wall validation
│   │   ├── factory.cpp           # Backend & dimension dispatch ("cpu"/"cuda", single & batched)
│   │   ├── cpu/                  # Default CPU backends + adaptive OpenMP thread helper
│   │   │   ├── d2q9/             # CPU 2D D2Q9 (single + batched solver sharing CpuGridSlice & fused step)
│   │   │   └── d3q19/            # CPU 3D D3Q19 (persistent OpenMP single-pass fused step, forces)
│   │   └── cuda/                 # Optional CUDA backends (-DENABLE_CUDA=ON) + shared cuda_utils.hpp
│   │       ├── d2q9/             # CUDA 2D D2Q9 (shared device_ops.cuh, single + L2-chunked batched kernels)
│   │       └── d3q19/            # CUDA 3D D3Q19 (SoA buffers, zero-spill 3D fused_step, reductions)
│   └── bindings/
│       ├── dlpack_bridge.hpp     # Zero-external-dep 2D/3D/batched DLPack C ABI & DeviceFieldView
│       ├── wall_velocity_bridge.hpp # Sparse 1D index / (K,2)/(K,3) moving-wall validation bridge
│       ├── curved_boundary_bridge.hpp # Sparse 2D/3D Bouzidi curved-link validation bridge
│       ├── batched_bridge.hpp    # IBatchedSolver bindings, masked ops & zero-copy (B, ny, nx) views
│       └── module.cpp            # Thin pybind11 zero-copy layer (depends ONLY on public solver interfaces)
├── python/aero_rl/               # 7 2D/3D envs (incl. STLShapeOptEnv), pure-NumPy 3D FFD (ffd_3d.py), 2D/3D probes, geometry, curved_boundary.py, zero-dep STL (mesh_3d.py) & VTK (io_vtk.py), and render
├── examples/                     # 3D STL+FFD auto-shaping (demo_stl_ffd_opt.py), external STL GPU wind tunnel (wind_tunnel_stl.py), Bouzidi convergence demo, 3D Ahmed Body, GPU-Native Batched PPO, 3D sphere AFC + PyVista, 2D AFC benchmarks, 3D wing, 2D wake/airfoil, MLUPS & batched benchmarks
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

# 2. Run zero-PyTorch demos (3D STL+FFD auto-shaping, external STL wind tunnel, Bouzidi 2nd-order benchmark, 3D Ahmed Body, 3D sphere AFC, 2D cylinder AFC, 3D wing, 2D wake splitter, 2D airfoil)
python examples/demo_stl_ffd_opt.py --backend auto --out-dir outputs/stl_ffd_opt
python examples/wind_tunnel_stl.py --stl your_model.stl --curved --export-vtk
python examples/demo_bouzidi_accuracy.py --backend auto
python examples/demo_ahmed_body.py --backend auto --out-dir outputs/ahmed_body
python examples/demo_sphere3d_afc.py --backend auto --out-dir outputs/sphere3d_afc
python examples/demo_cylinder_afc.py --backend auto --out-dir outputs/afc
python examples/demo_wing3d_opt.py --backend auto --out-dir outputs/wing3d
python examples/demo_wake_control.py --backend auto --out-dir outputs/wake
python examples/demo_optimize_airfoil.py --objective lift_to_drag --out-dir outputs/demo

# 3. (Optional) Install RL extras and run GPU-Native Batched PPO or SB3 deep RL benchmarks
pip install -e ".[rl]"   # Or install CPU/CUDA PyTorch wheel first for your hardware
python examples/train_afc_batched.py --num-envs 16 --reynolds 100 --backend auto --out-dir outputs/afc_batched
python examples/train_afc_batched.py --num-envs 16 --reynolds 800 --smagorinsky-cs 0.14 \
  --warmup-steps 10000 --eval-phases 0 260 520 780 --total-timesteps 32000 --backend auto
python examples/benchmark_afc_batched.py --backend auto
python examples/train_afc.py --algo sac --reynolds 100 --backend auto --out-dir outputs/afc_sac
python examples/benchmark_afc.py --algos ppo sac td3 --seeds 0 1 2 --total-timesteps 12000
python examples/train_ppo.py --device auto --n-envs 4 --total-timesteps 2048 --out-dir outputs/ppo

# 3b. (Optional) Install 3D perspective showcase extra (PyVista) and render orbiting 3D wing GIF
pip install "pyvista>=0.44"   # or: pip install -e ".[viz3d]"
python examples/render_wing3d_showcase.py --backend auto --out docs/assets/wing3d_showcase_3d.gif

# 4. Run 2D/3D single-instance and multi-environment batched scaling benchmarks
python examples/benchmark_backends.py
python examples/benchmark_backends.py --dim 3
python examples/benchmark_batched.py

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
- [x] **v0.3a — Smagorinsky LES (2D+3D, CPU+CUDA) & Device-Side Force Aggregation:** Zero-extra-memory register-level Smagorinsky LES (`smagorinsky_cs`, rationalized TRT update, 0-byte spill on CUDA, stabilizes `Re=1600` 2D / `Re=800` 3D), zero-allocation `step_and_sample_forces()` / `ForceStats` with GPU Welford kernel (`2.00×` faster sampling), and project version sync to `0.3.0`
- [x] **v0.3b — 2D+3D Moving Wall / Synthetic Jets, Sponge Outlet & VRAM Snapshots:** Symmetric Ladd moving-wall & momentum-exchange correction (`set_wall_velocity_cells`, verified on 2D/3D Couette, Magnus lift, and ZNMF conservation), quadratic east sponge layer (`sponge_width`, `sponge_strength`), and lazy single-slot VRAM D2D state snapshots (`0.05 ms` 2D / `0.31 ms` 3D restore)
- [x] **v0.3c — Reusable Flow Probes & Closed-Loop Active Flow Control (`CylinderAFCEnv`):** Zero-copy dimensionless `ProbeArray` / `cylinder_wake_probes` / `ProbeHistoryBuffer`, `CylinderAFCEnv` ($\pm 90^\circ$ discrete ZNMF jets, ramped actuation, VRAM snapshot hot-resets, `probes`/`full_field` observations + 2D DLPack `flow_gpu_tensor()`), and zero-PyTorch closed-loop CEM demo (`St=0.1914`, `Cd -10.32%`, `Cl_rms -68.02%`, verified across 4 shedding phases)
- [x] **v0.3d (`v0.3.0` Release) — Deep RL Multi-Algo Benchmark & High-$Re$ LES AFC Showcase:** Unified SB3 `ppo`/`sac`/`td3` trainer (`examples/train_afc.py`) and 3-algo × 3-seed benchmark suite (`examples/benchmark_afc.py`, `Re=100`: PPO `Cd -10.15%`, SAC return `+10.49` / `|a|=0.151`, TD3 `Cl_rms -58.03%`), plus end-to-end `Re=800` Smagorinsky LES (`Cs=0.14`) SAC turbulent AFC (`Cd -25.03%`, `Cl_rms -17.25%`, zero divergence) and publication-ready visuals (`afc_benchmark_summary.png`, `cylinder_afc_les.gif`)
- [x] **v0.3.1 — 3D Active Flow Control (`Sphere3DAFCEnv`, `ProbeArray3D`) & PyVista 3D Hairpin-Vortex Showcase:** Zero C++/CUDA algorithm edits; 4-fold `y/z` symmetric `ProbeArray3D` / `sphere_wake_probes`, 4-nozzle discrete 3D ZNMF spherical-cap jets (`_afc_utils_3d.py`), `Sphere3DAFCEnv` (`144×64×64`, `Re=500`, `Cs=0.18`, `0.31 ms` 3D VRAM snapshot resets, `probes`/`slices` obs + 3D DLPack `flow_gpu_tensor()`), 11-param 90°-equivariant CEM demo (`|C_perp| -41.1%–-50.7%`, `C_perp_rms -49.1%–-62.6%` across 3 phases), and ParaView-style PyVista Q-criterion 3D comparison GIF (`sphere3d_afc_3d.gif`), completing the full 2D/3D × Passive/Active 5-environment matrix
- [x] **v0.4a — Single-Instance HPC Fusion (2D/3D CUDA + CPU OpenMP):** Zero public API/Python/binding edits; Prologue + single-pass fused `Pull-BC-Macro-Collide` + Epilogue with inline Zou-He/Hecht-Harting, zero intermediate macro writes, explicit-scalar 0-byte-spill 3D CUDA kernels (36–48 regs 2D / 48–78 regs 3D), fused post-collision `step_and_sample_forces()`, persistent 1-barrier CPU OpenMP teams with pure-fluid SIMD interior sweeps & SMT-aware adaptive thread caps, plus shared `src/core/validation.hpp` — boosting RTX 4070 Ti SUPER to **13,843 MLUPS** (2D, `4.1×`) / **5,810 MLUPS** (3D, `4.2×`) and CPU OpenMP up to **523 MLUPS** (2D, `19.9×`) / **163 MLUPS** (3D, `11.2×`)
- [x] **v0.4b — Single-GPU Multi-Environment Batched Parallel Engine (`IBatchedSolver`):** Added pure C++23 `batched_solver_interface.hpp`, 2D `BatchedCudaSolver` (`[B][Q][N]` / `[B][N]` layout, shared `device_ops.cuh`, 0-byte-spill batched kernels, L2-aware batch chunking, per-slot divergence isolation, batched device-side Welford force stats, and 1× shared VRAM snapshot with parallel `restore_snapshot_masked`), 2D `BatchedCpuSolver` (zero-copy contiguous `[B][N]` views + outer batch-level OpenMP sharing `CpuGridSlice`), and 4D-capable batched DLPack `(B, ny, nx)` export — reaching **17,292 MLUPS** (`1.69M env steps/s` on `160×64`), **12,744 MLUPS** on `320×128` LES+sponge+jet AFC, **0.12–0.18 ms** selective VRAM snapshot restores, and **22.5×** faster batched DLPack export at `B = 64`
- [x] **v0.4c (`v0.4.0` Release) — GPU-Native Vectorized AFC (`VectorizedCylinderAFCEnv`) & Pure-PyTorch Batched PPO:** Zero C++/CUDA core edits (version synced to `0.4.0`); Gymnasium `VectorEnv` with 1× slot-0 cold warmup, sorted-differential staggered phase randomization, `SAME_STEP` masked VRAM autoresets with exact truncation bootstrapping (`final_obs_gpu`), and zero-full-field-D2H GPU-Native DLPack probes (`reset_gpu`/`step_gpu`/`probe_obs_gpu`); pure-PyTorch CleanRL-style Batched PPO (`examples/train_afc_batched.py`, `B=16`) achieves **1,100 env steps/s** (**7.1×** vs v0.3d PPO / **4.85×** vs v0.4 single-env PPO; `Re=100` 3-seed return **`+10.58`**, `Cd -10.19%`, `Cl_rms -53.04%` in **23.3 s**) and **1,184 env steps/s** on `Re=800` LES (`Cd -26.26%`, `Cl_rms -24.05%` in **27.0 s**, **7.3×** faster wall time than v0.3d SAC)
- [x] **v0.5a — Engineering Wind-Tunnel Physics Core Upgrade (6-DoF Wrenches, Multi-Part `uint8` Masks, `ChannelMovingGround` & 3rd-Order `RR`):** 100% backward-compatible physics foundation for upcoming STL 3D virtual wind tunnels — preserves raw `uint8` obstacle part labels (`0` = fluid, `1..255` = body ID) across all 2D/3D CPU/CUDA single & 2D batched backends; adds `WrenchResult`, `BodyWrenchResult`, `compute_wrench(ref_x, ref_y, ref_z=0)`, and `compute_body_wrenches(...)` using exact half-way wall midpoints ($\mathbf{x}_w = \mathbf{x}_f + 0.5\mathbf{c}_i$, lazy 12 KB warp-aggregated GPU reduction); adds `BoundaryCondition::ChannelMovingGround` (moving bottom road at `u_inlet`, free-slip sky/sides, Zou-He/Hecht-Harting inlet/outlet); adds local 3rd-order Recursive Regularized `CollisionModel::RR` (Coreixas et al. 2017 orthogonalized D3Q19 dual Hermite basis, compatible with Smagorinsky LES & east sponge, **0-byte local spill** across all 193 CUDA kernels with 3D `RR` at 56–64 regs, reaching **2,071 MLUPS** 3D `128×64×64` and **12,876 MLUPS** 2D batched `B=16` under `RR + MovingGround + LES` while stabilizing 3D `Re=500` sphere where both `BGK` and `TRT` diverge)
- [x] **v0.5b — Zero-Dependency STL 3D CAD Import, ParaView VTK Export & Real-CAD / Ahmed Body Virtual Wind Tunnels:** Zero edits to `src/core/` or `src/bindings/` and zero new core dependencies (stdlib + NumPy only); adds `mesh_3d.py` / `_mesh_core.py` (robust Binary/ASCII STL loader with exact byte-size check, non-overlapping 2D silhouette `projected_area()`, mirror-symmetric `z`-slice scanline vectorized voxelization with `allow_ground_touch` plus `include_surface=True` 3-axis majority + surface rasterization for thin-walled real-world CAD, multi-part `voxelize_assembly`, `place_mesh_in_tunnel`, and fluid-only trilinear `sample_surface_cp`), `io_vtk.py` (Little-Endian Base64 VTK XML `.vti` / `.vtp` + `export_solver_vti`, verified via `pyvista.read()`), reusable `examples/wind_tunnel_stl.py` + `_stl_viz.py` (validated on 644k-tri CC BY 4.0 Aston Martin F1 AMR23 at **2,181 MLUPS** on `320×92×120` with `Cd=2.0265`, `Cl=-0.0655` downforce, `stl_car_wind_tunnel.gif`/`.png`), and multi-part `examples/demo_ahmed_body.py` (`256×88×104` at **1,900 MLUPS**, `25°` C-pillar vortex vs. `35°` separated wake, `Body 91.7% / Stilts 8.3%`)
- [x] **v0.5c (`v0.5.0` Release) — 2D/3D Sparse Bouzidi 2nd-Order Curved Boundaries & STL Sub-Grid $q_i$ Extraction:** Syncs version to **`0.5.0`**; extends `ISolver` with `set_curved_boundary_links()` / `clear_curved_boundaries()` and shared `validation.hpp` packing (`M × (Q-1)` unique near-wall cells) using two-stage sparse overwrite kernels (bulk fused kernels 100% untouched, **0-byte local spill** across all 116 new 2D/3D CUDA curved kernels, 0% regression when inactive) with automatic narrow-gap fallback, Ladd moving-wall terms, exact Mei-Yu-Shyy (2002) momentum exchange & $\mathbf{x}_f + q_i\mathbf{c}_i$ lever arms, and full snapshot save/restore support; adds pure-NumPy `curved_boundary.py` (`cylinder_curved_links`, `sphere_curved_links`, `box_channel_curved_links`, and spatial-hash Möller–Trumbore `mesh_curved_links`) plus `--curved` in `wind_tunnel_stl.py`; verified `2.16` (2D Poiseuille, `33.5×` lower error) and `2.42` (3D circular pipe, `24.7×` lower error) convergence orders, **13.7×** lower 3D sphere sub-grid drag jitter (`bouzidi_convergence.png`), and only **7.4%** CUDA overhead (`3,394 → 3,141 MLUPS` on `128×64×64` `RR+LES+Sponge`)
- [x] **v0.6a — 3D STL + $C^1$ FFD + 2nd-Order Bouzidi Aerodynamic Optimization RL (`STLShapeOptEnv`):** Zero edits to `src/core/` or `src/bindings/` and zero new core dependencies (version held at `0.5.0` until v0.6 release); adds pure-NumPy tensor-product Bernstein 3D FFD (`ffd_3d.py` + `_fastback_mesh.py`: `FFDLattice3D`, `FFDParameterization` with precomputed basis caching, $C^0$/$C^1$ plane anchoring, strict $z$-symmetry, fold/volume guards, and canonical 25° fastback preset `make_fastback_body_meshes`), general `STLShapeOptEnv` (`stl_opt_env.py` + `_stl_opt_utils.py`: locked baseline $A_{\text{ref},0}/L_0$, $\ge 2$-cell road-clearance guard, 1-step hydrostatic offset, Ladd paired 6-DoF wrenches, sub-ms 3D VRAM snapshot resets, 3D DLPack `flow_gpu_tensor()`, and `.vti`/`.vtp` `export_vtk()`), and GPU demo (`demo_stl_ffd_opt.py` + `_ffd_viz.py`, `--stl` external CAD support): RTX 4070 Ti SUPER CUDA (`192×64×72`, `L=64`, `Re_L=1000`, `RR+LES+Bouzidi+MovingGround`, ~`1,727–1,767 MLUPS`) confirms **`2.98×`** smoother 1D sub-grid drag with Bouzidi and independent cold-start CEM reduction of **`Cd -7.4%`** (`1.6915 → 1.5664`) & **`Cl -10.3%`** (`+0.8255 → +0.7403`) at `V/V0 = 90.4%`, exporting visually inspected `stl_ffd_optimization.png` (372 KB) and `stl_ffd_optimization.gif` (580 KB)

## Documentation

- [docs/PROGRESS.md](docs/PROGRESS.md) — Current development snapshot, next tasks, and open questions.
- [docs/DECISIONS.md](docs/DECISIONS.md) — Concise Architecture Decision Records (ADRs).
