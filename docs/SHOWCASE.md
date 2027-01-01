# Showcase & Results Gallery

[← Back to README](../README.md) · [Benchmarks](BENCHMARKS.md) · [Usage & CLI](USAGE.md) · [Architecture Decisions](DECISIONS.md)

Complete visual gallery, cold-start verification tables, and minimal code examples across all 9 Gymnasium environments and CFD wind-tunnel workflows in `aero-rl`.

- [1. 3D STL CAD, 2nd-Order Bouzidi & C1 FFD Auto-Shaping](#1-3d-stl-cad-2nd-order-bouzidi--c1-ffd-auto-shaping)
  - [1.1 3D STL + C1 FFD Automotive Rear Auto-Shaping (`STLShapeOptEnv`)](#11-3d-stl--c1-ffd-automotive-rear-auto-shaping-stlshapeoptenv)
  - [1.2 Real External CAD Wind Tunnel — Aston Martin F1 AMR23](#12-real-external-cad-wind-tunnel--aston-martin-f1-amr23)
  - [1.3 Multi-Part Academic Validation — 3D Ahmed Body](#13-multi-part-academic-validation--3d-ahmed-body)
  - [1.4 2D/3D Sparse Bouzidi 2nd-Order Curved Boundaries](#14-2d3d-sparse-bouzidi-2nd-order-curved-boundaries)
  - [1.5 2D CST Airfoils, 3D Local B-Spline FFD & Pure-NumPy CMA-ES / GP-BO (`v0.9.0`)](#15-2d-cst-airfoils-3d-local-b-spline-ffd--pure-numpy-cma-es--gp-bo-v090)
- [2. Closed-Loop Active Flow Control (2D & 3D)](#2-closed-loop-active-flow-control-2d--3d)
  - [2.1 High-AoA Stalled Airfoil Active Reattachment (`AirfoilStallAFCEnv` & `VectorizedAirfoilStallAFCEnv`)](#21-high-aoa-stalled-airfoil-active-reattachment-airfoilstallafcenv--vectorizedairfoilstallafcenv)
  - [2.2 Wall-Mounted Surface Pressure POMDP + GRU-PPO (2D Cylinder)](#22-wall-mounted-surface-pressure-pomdp--gru-ppo-2d-cylinder)
  - [2.3 3D Sphere Hairpin-Vortex Control (`Sphere3DAFCEnv`)](#23-3d-sphere-hairpin-vortex-control-sphere3dafcenv)
  - [2.4 2D Cylinder Synthetic-Jet Control (`CylinderAFCEnv`)](#24-2d-cylinder-synthetic-jet-control-cylinderafcenv)
- [3. Classical 2D/3D Shape & Wake Optimization](#3-classical-2d3d-shape--wake-optimization)
  - [3.1 3D Finite-Span Wing Optimization (`Wing3DOptEnv`)](#31-3d-finite-span-wing-optimization-wing3doptenv)
  - [3.2 2D Kármán Vortex Street Suppression (`WakeControlEnv`)](#32-2d-kármán-vortex-street-suppression-wakecontrolenv)
  - [3.3 2D NACA Airfoil Optimization (`AirfoilOptEnv`)](#33-2d-naca-airfoil-optimization-airfoiloptenv)

---

## 1. 3D STL CAD, 2nd-Order Bouzidi & C1 FFD Auto-Shaping

### 1.1 3D STL + C1 FFD Automotive Rear Auto-Shaping (`STLShapeOptEnv`)

![3D STL + C1 FFD Automotive Rear Auto-Shaping Morph Animation](assets/stl_ffd_optimization.gif)

![3D STL + C1 FFD Optimization Summary](assets/stl_ffd_optimization.png)

Pure-NumPy tensor-product Bernstein 3D FFD (`FFDLattice3D` / `FFDParameterization` in `python/aero_rl/ffd_3d.py`) coupled with `STLShapeOptEnv` and sparse 2nd-order Bouzidi curved boundaries (`192 × 64 × 72`, `L = 64`, `Re_L = 1,000`, `CollisionModel.RR + Smagorinsky LES Cs=0.16 + ChannelMovingGround + East Sponge`, zero PyTorch):

- Anchor planes `fixed_i=(0, 1)` guarantee exact **$C^1$ tangent continuity** with the rigid front half; `z_symmetric=True` enforces bilateral symmetry.
- Permanently locked baseline reference area $A_{\text{ref},0}$ / length $L_0$, volume constraint $V \ge 0.90 V_0$, and $\ge 2$-cell road-clearance guard eliminate reward hacking.
- Acoustic-period-aligned ($T_{\text{ac}} = 1,320$ steps) Ladd paired 6-DoF averaging with sub-ms 3D VRAM snapshots runs equal-budget (`6 × 16 = 96` evals) CEM vs. Random Search in **168.3 s** (~`1,727–1,767 MLUPS`) on RTX 4070 Ti SUPER CUDA.

| Configuration (Independent Cold-Start: `2,640` Warmup + `2,640` Avg Steps) | $C_d$ (Change) | $C_l$ (Change) | Pitch $C_{mz}$ | Volume $V / V_0$ | Throughput |
|---|---:|---:|---:|---:|---:|
| **Baseline (25° Fastback + 4 Stilts)** | `1.6915` | `+0.8255` | `-0.2819` | `100.0%` | `1,746 MLUPS` |
| **Random Search (96 evals, equal budget)** | `1.6374` (`-3.2%`) | `+0.5584` (`-32.4%`) | `-0.3207` | `92.8%` | `1,767 MLUPS` |
| **CEM 8D $C^1$-FFD (`examples/demo_stl_ffd_opt.py`, Bouzidi)** | **`1.5664` (`-7.4%`)** | **`+0.7403` (`-10.3%`)** | **`-0.3020`** | **`90.4%`** | **`1,727 MLUPS`** |

- **1D FFD Sub-Grid Smoothness Ablation (13 sub-voxel steps):** 2nd-order Bouzidi reduces 2nd-difference drag roughness by **`2.98×`** (`0.01186` staircase → `0.00398` Bouzidi).
- **Drop-In External STL Mode:** Pass `--stl your_car.stl` to automatically orient, place, wrap a $C^1$ symmetric rear FFD box, optimize, and export ParaView `.vti` + `.vtp` (`Cp`, `disp_mag`, `body_id`).

```python
from aero_rl import STLShapeOptEnv

env = STLShapeOptEnv(backend="cuda", use_curved_boundary=True, objective="aero_balance")
obs, info = env.reset(seed=42)                       # Warmup + sub-ms 3D VRAM snapshot
obs, reward, term, trunc, info = env.step(action)    # Deforms STL -> Bouzidi q -> 6-DoF RR+LES
gpu_flow = env.flow_gpu_tensor()                     # Zero-copy (4, nz, ny, nx) 3D DLPack tensor
vti_path, vtp_path = env.export_vtk("outputs/run")   # ParaView .vti flow + .vtp (Cp, disp_mag)
```

---

### 1.2 Real External CAD Wind Tunnel — Aston Martin F1 AMR23

![Aston Martin F1 AMR23 GPU 3D Virtual Wind Tunnel](assets/stl_car_wind_tunnel.gif)

Drop any external Binary/ASCII `.stl` vehicle or aircraft CAD directly into `aero-rl` (`examples/wind_tunnel_stl.py`) with zero `trimesh`/`vtk` core dependencies. On the **644,736-triangle Aston Martin F1 AMR23** (`load_stl` in `0.22 s`, thin-wall 3-axis majority + surface voxelization `include_surface=True` in `0.86 s`, capturing multi-element front/rear wings, Halo, T-cam, mirrors, and double-wishbone suspension), RTX 4070 Ti SUPER CUDA solves **5,020 steps in `8.13 s` (`2,181 MLUPS`)** under `CollisionModel.RR + Smagorinsky LES (Cs=0.18) + ChannelMovingGround + East Sponge`:

| Metric | Measured Value (`320 × 92 × 120`, `L = 132`, `Re_L = 2,000`, `u_inlet = 0.06`) |
|---|---|
| **Geometry & Mesh** | `644,736` triangles, `46,153` solid voxels, `A_front = 1,015.0`, blockage `9.19%` |
| **6-DoF Aerodynamics** | **`Cd = 2.0265`**, **`Cl = -0.0655`** (net F1 downforce), `Cs = +0.0093`, `Cm = +0.0027` |
| **GPU Performance** | **`2,181 MLUPS`** (`5,020` steps in **`8.13 s`** on RTX 4070 Ti SUPER, 0-byte local spill) |
| **ParaView Export** | Zero-dependency `.vti` (`rho/cp/mask/velocity/vorticity/q_criterion`) + `.vtp` (smooth `Cp`) |

*(3D F1 model attribution: [`Aston Martin F1 AMR23 2023.stl`](https://commons.wikimedia.org/wiki/File:Aston_Martin_F1_AMR23_2023.stl) by **Redgrund** via Wikimedia Commons, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0). Third-party `.stl` files are not bundled in this repository; see [`assets/stl_car_wind_tunnel.png`](assets/stl_car_wind_tunnel.png) for the static HD cover.)*

---

### 1.3 Multi-Part Academic Validation — 3D Ahmed Body

![3D Ahmed Body Multi-Part Automotive Virtual Wind Tunnel](assets/ahmed_body_wind_tunnel.png)

Full zero-dependency CAD workflow (`save_stl_binary` → `load_stl` → `place_mesh_in_tunnel` → `voxelize_assembly(allow_ground_touch=True)`) on canonical Ahmed et al. (1984) proportions ($1.044 : 0.389 : 0.288 : 0.050$) on `256 × 88 × 104` (`L = 84`, blockage `8.2%`, `Re_L = 1,500`, `CollisionModel.RR`, `Cs = 0.16`, `ChannelMovingGround`, **~1,900 MLUPS**, `~8.1 s`/angle for 6,550 steps) with multi-part `uint8` labels (`body_id = 1` main shell, `body_id = 2` four cylindrical stilts), 1-step quiescent hydrostatic gauge correction, and Ladd 2-step parity-filtered sampling (`examples/demo_ahmed_body.py`):

| Rear Slant $\phi$ | Total $C_d$ | Body `id=1` $C_d$ (%) | 4 Stilts `id=2` $C_d$ (%) | Lift $C_l$ | Pitch $C_m$ | Slant $C_p$ | C-Pillar $\Gamma_C$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`15°`** | `1.4642` | `1.3426` (`91.7%`) | `0.1216` (`8.3%`) | `+0.8254` | `-0.2848` | `-0.528` | `0.514` |
| **`25°` (Vortex Peak)** | `1.4637` | `1.3421` (`91.7%`) | `0.1216` (`8.3%`) | **`+0.8278`** | `-0.2842` | `-0.508` | **`0.530`** |
| **`30°`** | `1.4622` | `1.3406` (`91.7%`) | `0.1216` (`8.3%`) | `+0.8148` | `-0.2866` | `-0.490` | `0.517` |
| **`35°` (Separated)** | **`1.4617`** | **`1.3400` (`91.7%`)** | `0.1217` (`8.3%`) | **`+0.7884`** (`-4.8%`) | `-0.2905` | **`-0.475`** | **`0.488`** (`-8.0%`) |

```python
from aero_rl import (
    BoundaryCondition, CollisionModel, SolverConfig, create_solver,
    export_solver_vti, export_vtp, load_stl, place_mesh_in_tunnel,
    sample_surface_cp, voxelize_assembly,
)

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

---

### 1.4 2D/3D Sparse Bouzidi 2nd-Order Curved Boundaries

![2D/3D Sparse Bouzidi Spatial Convergence and Sub-Grid Drag Smoothness](assets/bouzidi_convergence.png)

`ISolver::set_curved_boundary_links()` and `IBatchedSolver::set_curved_boundary_links_all()` implement **two-stage sparse Bouzidi (2001) overwrite kernels** with exact Mei-Yu-Shyy (2002) momentum exchange and true wall-intersection lever arms ($\mathbf{x}_w = \mathbf{x}_f + q_i \mathbf{c}_i$), keeping bulk single-pass fused kernels **100% untouched** (0-byte CUDA local spill across all sparse curved kernels, 0% regression when inactive). Pure-NumPy extractors (`cylinder_curved_links`, `sphere_curved_links`, `box_channel_curved_links`, `naca4_curved_links`, `wing3d_curved_links`, and spatial-hash Möller–Trumbore `mesh_curved_links`) supply sub-grid $q_i \in (0, 1]$ across **all 9/9 Gymnasium environments** via `use_curved_boundary` (`examples/demo_bouzidi_accuracy.py`, RTX 4070 Ti SUPER CUDA):

| Benchmark | Half-Way Staircase | Sparse Bouzidi (2001) | Improvement / Overhead |
|---|---:|---:|---:|
| **2D Offset Poiseuille** (`ny = 11..37`, $q_{\text{bot}}=0.25, q_{\text{top}}=0.35$) | order `1.04` (`min 3.19e-2`) | order **`2.16`** (`min 9.51e-4`) | **33.5×** lower error ($O(\Delta x^2)$) |
| **3D Circular Pipe** (`R = 4.8..13.8`, non-integer wall) | order `1.46` (`min 1.73e-2`) | order **`2.42`** (`min 6.98e-4`) | **24.7×** lower error ($O(\Delta x^2)$) |
| **3D Sphere Sub-Grid Shift** (`96×40×40`, `R = 6.2`, $\Delta x \in [0, 1]$) | `std 0.0302` / `ptp 0.1110` | **`std 0.0022`** / **`ptp 0.0070`** | **13.7×** lower std / **15.8×** lower ptp |
| **3D Throughput** (`128×64×64`, `RR+LES+Sponge`, `0.50%` curved cells) | **`3,394 MLUPS`** (untouched) | **`3,141 MLUPS`** | **7.4% overhead** (`0` B spill) |

---

### 1.5 2D CST Airfoils, 3D Local B-Spline FFD & Pure-NumPy CMA-ES / GP-BO (`v0.9.0`)

![2D CST and 3D Local B-Spline Shape Optimization with Pure-NumPy CMA-ES and GP-BO](assets/shape_opt_v09b.png)

Pure-NumPy **Kulfan (2008) 2D CST** (`python/aero_rl/cst.py`, `cst_curved_links` 40-round bisection Bouzidi), **Clamped Uniform 3D B-Spline FFD** (`FFDLattice3D(basis="bspline")`, exact IEEE-zero support outside `[u_i, u_{i+p+1}]`), and zero-`scipy`/zero-`torch` black-box optimizers (`aero_rl.opt`: `DiagonalCEM`, Hansen 2016 full-covariance `CMAES`, Matérn-5/2 `GPBayesianOptimizer`) combined with `v0.9a` `OutletModel.NSCBC` (`examples/benchmark_shape_opt_v09b.py`, RTX 4070 Ti SUPER CUDA):

- **2D CST Airfoil (`256×112`, `c=48`, `Re=300`, `RR + Bouzidi + NSCBC`, locked $t_{\max} \ge 12\%$, `120` evals):** All three 9D CST optimizers break past 4D NACA CMA-ES (`L/D = 2.136`) under independent cold-start verification — reaching **`L/D = 2.443` (`+14.4%`, CEM)**, **`2.412` (`+12.9%`, CMA-ES)**, and **`2.181` (`Cl = +1.12`, GP-BO)** — while GP-BO achieves the fastest early sample efficiency (peaking at eval ~40).
- **3D Local B-Spline Fastback (`192×64×72`, `L=64`, `Re_L=1,000`, `RR + LES + MovingGround + Bouzidi + NSCBC`, zero sponge, `96` evals, $V \ge 0.90 V_0$):** Switching from `ZouHe + Sponge` (`1,560` substeps) to `NSCBC` (`640` substeps) accelerates each 3D evaluation by **`1.84×`** (`0.79 s → 0.43 s/eval`). Under independent cold-start 6-DoF verification, **16D Local B-Spline Full-Covariance CMA-ES** achieves the strongest drag reduction (**`Cd = 1.5430`, `-6.9%`**, `V/V_0 = 91.4%`), beating both Global Bernstein 8D CEM (`1.5615`, `-5.8%`, `90.0%`) and Local B-Spline 16D CEM (`1.5791`, `-4.7%`).

```python
from aero_rl import (
    AirfoilOptEnv, AirfoilParams, FFDLattice3D, OutletModel, fit_naca4_to_cst,
)

# 2D CST airfoil optimization with Bouzidi 2nd-order boundaries, NSCBC & >=12% thickness floor
env = AirfoilOptEnv(
    param_mode="cst", cst_order=3, min_thickness_ratio=0.12,
    use_curved_boundary=True, outlet=OutletModel.NSCBC, backend="cuda",
)
# 3D local-support Clamped B-Spline FFD (exact 0.0 motion outside knot support [u_i, u_{i+p+1}])
lattice = FFDLattice3D((0, 0, 0), (1, 1, 1), n_cp=(6, 2, 2), basis="bspline", degree=(2, 1, 1))
cst_init = fit_naca4_to_cst(AirfoilParams(m=0.0, t=0.12), order=3)
```

*(See [Benchmarks → Black-Box Shape Optimization (`v0.9b` / `v0.9.1`)](BENCHMARKS.md#5-black-box-shape-optimization-2d-cst--3d-local-b-spline-ffd-v09b--v091) for full cold-start tables.)*

---

## 2. Closed-Loop Active Flow Control (2D & 3D)

### 2.1 High-AoA Stalled Airfoil Active Reattachment (`AirfoilStallAFCEnv` & `VectorizedAirfoilStallAFCEnv`)

![High-AoA Stalled Airfoil Active Reattachment Surface Cp GRU-PPO](assets/airfoil_stall_afc.gif)

![High-AoA Stalled Airfoil Active Reattachment Summary](assets/airfoil_stall_afc_summary.png)

Built on `v0.7`'s **shared-geometry 2D batched Bouzidi** (`IBatchedSolver::set_curved_boundary_links_all`, `17,064 MLUPS`) and pure-NumPy **`naca4_curved_links`**, `AirfoilStallAFCEnv` and `VectorizedAirfoilStallAFCEnv` place a deeply stalled **NACA 0015** airfoil at **$\alpha = 20^\circ$, $Re_c = 1,500$** (`320 × 160`, `c = 48`, `CollisionModel.RR + Smagorinsky LES Cs=0.15 + ChannelFreeSlip + East Sponge + 2nd-Order Bouzidi`). An upper-surface **Dual Synthetic Jet Actuator (DSJA)** (`x/c ∈ [0.06, 0.16]` & `[0.20, 0.30]`) balances Slot 2's wall-normal velocity against Slot 1 using the exact per-link Ladd/Bouzidi discrete flux factor $\alpha(q)$ (single-step mass drift `< 1e-6`, 100-step drift `< 6e-6`, preventing acoustic drift and static-thrust cheating).

Unified **4-phase deterministic evaluation** (`phase_steps = 0, 250, 500, 750` spanning one shedding period $T_{\text{shed}} \approx 1,000$, RTX 4070 Ti SUPER CUDA, 3 seeds × 38,400 steps, `B = 16`, `examples/train_airfoil_stall_afc.py`):

| Controller (`320×160`, NACA 0015 $\alpha=20^\circ$, $Re_c=1500$, Bouzidi ON) | 4-Phase Return | $C_l$ ($\Delta C_l$) | $C_d$ (Drag Red.) | $L/D$ ($\Delta L/D$) | Best-Seed $L/D$ / $C_l$ |
|---|---:|---:|---:|---:|---:|
| **Uncontrolled Deep Stall** | `+12.2` | `0.936` (`—`) | `0.539` (`—`) | `1.73` (`—`) | `—` |
| **Static `+1` (Anti-Cheat)** | `+11.9` | `0.967` (`+3.5%`) | `0.547` (`-1.5%`) | `1.77` (`+2.3%`) | `—` |
| **Static `-1` (Anti-Cheat)** | `+16.9` | `0.788` (`-15.8%`) | `0.395` (`+26.7%`) | `2.00` (`+15.6%`) | `—` |
| **Open-Loop Optimal Periodic DSJA ($F^+ = 0.65$)** | `+62.2` | `1.217` (`+30.2%`) | **`0.408` (`+24.4%`)** | **`2.98` (`+72.1%`)** | `—` |
| **GPU-Native Wake MLP-PPO (`49p`, `h=5`, 3 seeds)** | `+60.3 ± 14.0` | `1.141` (`+22.1%`) | `0.415` (`+23.0%`) | `2.73 ± 0.22` | **`3.04` / `1.396` (`+49.3%`, Ret `+80.1`)** |
| **Wall-Surface $C_p$ POMDP GRU-PPO (`14p Cp`, `h=1`, 3 seeds)** | **`+65.8 ± 10.6`** | **`1.319` (`+41.0%`)** | `0.480` (`+10.9%`) | `2.77 ± 0.21` | **`3.03` / `1.433` (`+53.2%`, Ret `+73.4`)** |

- **Real Wall-Sensor Reattachment:** Using **only 14 wall-mounted $C_p$ taps** (`airfoil_surface_probes`, zero wake probes, `history_len=1`), Surface GRU-PPO beats both Open-Loop optimal $F^+=0.65$ (`+62.2`) and Wake MLP-PPO (`+60.3`) on 3-seed mean return (**`+65.8 ± 10.6`**), cuts the time-averaged recirculation bubble by **`-54%`** (`325 → 150` cells), and restores a **~2× stronger leading-edge suction peak** (`-Cp = 2.75` vs. stalled `1.55` plateau) while reaching up to **`1,813 env steps/s`** (`21.2 s` per 38,400-step seed).

```python
from aero_rl import VectorizedAirfoilStallAFCEnv

env = VectorizedAirfoilStallAFCEnv(
    num_envs=16, backend="cuda", use_curved_boundary=True, probe_layout="surface", history_len=1
)
obs_gpu, info = env.reset_gpu(seed=0)                        # 1x slot-0 warmup + 0.08 ms VRAM broadcast
obs_gpu, rew_gpu, term_gpu, trunc_gpu, info = env.step_gpu(action_gpu)
```

*(See [Benchmarks → Stalled Airfoil Reattachment](BENCHMARKS.md#34-high-aoa-stalled-airfoil-active-reattachment-bouzidi-dsja-v070) for per-seed throughput and wall-clock details.)*

---

### 2.2 Wall-Mounted Surface Pressure POMDP + GRU-PPO (2D Cylinder)

![Surface-Only Wall Pressure Sensor POMDP GRU-PPO Closed-Loop Suppression](assets/surface_pomdp_afc.gif)

Passing `probe_layout="surface"` to `CylinderAFCEnv` or `VectorizedCylinderAFCEnv` removes all downstream wake probes and places **12 mirror-paired wall-adjacent pressure taps** (`cylinder_surface_probes`, avoiding the $\pm 90^\circ$ synthetic-jet slots, defaulting to single-channel `("pressure",)` with optional VRAM-resident Gaussian noise `obs_noise_std`). Under strict single-frame partial observability (`history_len=1`), our pure-PyTorch full-VRAM **GPU-Native Batched GRU-PPO** (`examples/train_afc_recurrent.py`, **`1,241–1,294 env steps/s`**) acts as a learned nonlinear filter:

- At `Re = 100` clean, Surface GRU recovers **79%** of the full-wake Oracle's drag reduction (`+7.15` vs `+5.75` MLP return; best seed `+8.17`, `Cd -8.44%`, `Cl_rms -48.32%`).
- Under chaotic turbulent `Re = 800` LES (`Cs = 0.14`), memoryless MLP fails to suppress lift fluctuations (`+1.3%`) and collapses under sensor noise (`-0.49 ± 3.57`), while Surface GRU holds **`+5.31` clean / `+4.01` noisy return**, **`-16.1–16.6%` drag**, and **`7–8×` stronger lift suppression**.

*(See [Benchmarks → Wall-Surface POMDP](BENCHMARKS.md#33-wall-mounted-surface-pressure-pomdp-gru-ppo-vs-mlp-ppo) for the full 3-seed × 4-regime table and 4-panel chart.)*

---

### 2.3 3D Sphere Hairpin-Vortex Control (`Sphere3DAFCEnv`)

![3D Sphere Hairpin-Vortex Closed-Loop Active Flow Control](assets/sphere3d_afc_3d.gif)

Without LES (`smagorinsky_cs = 0` or `0.14`), 3D `Re = 500` diverges at step `384`. With 3D Smagorinsky LES (`cs = 0.18`, `144 × 64 × 64`, `D = 16`, `sponge=(24, 0.5)`), the uncontrolled sphere sheds unsteady 3D hairpin vortices ($St = 0.1031$, $C_d = 0.8218$, $C_{l,\text{rms}} = 0.0329$, $C_{s,\text{rms}} = 0.0373$). An **11-parameter 90°-rotationally equivariant** closed-loop policy driving 4-nozzle $\pm y/\pm z$ discrete ZNMF jets (`examples/demo_sphere3d_afc.py`, zero PyTorch, `0.31 ms` 3D VRAM snapshot resets) suppresses transverse forces across all 3 phases:

| Initial Phase Offset | Uncontrolled $\|C_\perp\| \to$ Controlled | Mean $\|C_\perp\|$ Change | Uncontrolled $C_{\perp,\text{rms}} \to$ Controlled | $C_{\perp,\text{rms}}$ Change |
|---|---:|---:|---:|---:|
| **`+0` steps (train phase)** | `0.0468` → **`0.0276`** | **`-41.07%`** | `0.0498` → **`0.0254`** | **`-49.12%`** |
| **`+500` steps (unseen)** | — | **`-47.89%`** | — | **`-62.58%`** |
| **`+1000` steps (unseen)** | — | **`-50.66%`** | — | **`-59.45%`** |

---

### 2.4 2D Cylinder Synthetic-Jet Control (`CylinderAFCEnv`)

![2D Cylinder Closed-Loop Synthetic-Jet Active Flow Control](assets/cylinder_afc.gif)

Uncontrolled `320 × 128`, `D = 20`, `Re = 100`, `sponge=(32, 0.5)` benchmark: **$St = 0.1914$** ($T = 1306.1$ steps, blockage `15.6%`), $C_{d,\text{mean}} = 1.7569$, $C_{l,\text{rms}} = 0.3644$. A 13-parameter antisymmetric probe-feedback policy (`examples/demo_cylinder_afc.py`, zero PyTorch, **51.5 s** on CUDA, steady RMS effort $|a|_{\text{rms}} = 0.189$) generalizes across all 4 quadrants of the shedding cycle:

| Initial Phase Offset | Uncontrolled $C_d \to$ Controlled $C_d$ | Drag Change | Uncontrolled $C_{l,\text{rms}} \to$ Controlled $C_{l,\text{rms}}$ | Lift RMS Change |
|---|---:|---:|---:|---:|
| **`+0` steps (train phase)** | `1.7678` → **`1.5853`** | **`-10.32%`** | `0.3491` → **`0.1116`** | **`-68.02%`** |
| **`+300` steps (unseen)** | `1.7714` → **`1.5960`** | **`-9.90%`** | `0.3403` → **`0.1427`** | **`-58.06%`** |
| **`+600` steps (unseen)** | `1.7550` → **`1.5754`** | **`-10.23%`** | `0.3512` → **`0.1143`** | **`-67.46%`** |
| **`+900` steps (unseen)** | `1.7739` → **`1.5963`** | **`-10.01%`** | `0.3448` → **`0.1358`** | **`-60.62%`** |

#### High-$Re$ Turbulent LES Active Flow Control (`Re = 800`, `smagorinsky_cs = 0.14`)

![High-Re Smagorinsky LES Turbulent Cylinder Active Flow Control](assets/cylinder_afc_les.gif)

Without LES (`smagorinsky_cs = 0`), `Re = 800` diverges at step `1,160`. With register-level LES (`Cs = 0.14`, uncontrolled $St = 0.2402$, $C_d = 2.260$, $C_{l,\text{rms}} = 1.029$), both single-env **SAC** (`197.3 s`) and GPU-Native **Batched PPO (`B=16`)** (**27.0 s**, zero divergences) achieve strong 4-phase suppression across `(0, 260, 520, 780)`:

| Configuration (`Re = 800`, LES $C_s = 0.14$) | 4-Phase Return | 4-Phase Mean $C_d$ | Drag Change | 4-Phase Mean $C_{l,\text{rms}}$ | Lift RMS Change |
|---|---:|---:|---:|---:|---:|
| **Uncontrolled LES** | `-33.99` | `2.2596` | — | `1.0287` | — |
| **SAC ZNMF AFC (`examples/train_afc.py`, 14k steps, 197.3 s)** | `+8.35` | `1.6942` | `-25.03%` | `0.8497` | `-17.25%` |
| **GPU-Native Batched PPO (`examples/train_afc_batched.py`, `B=16`, 32k steps, 27.0 s)** | **`+8.60`** | **`1.6660`** | **`-26.26%`** | **`0.7778`** | **`-24.05%`** |

*(See [Benchmarks → Deep RL](BENCHMARKS.md#3-deep-rl-benchmarks) for multi-algorithm PPO/SAC/TD3 and Batched PPO scaling comparisons.)*

---

## 3. Classical 2D/3D Shape & Wake Optimization

### 3.1 3D Finite-Span Wing Optimization (`Wing3DOptEnv`)

![3D Finite-Span Wing Perspective Showcase](assets/wing3d_showcase_3d.gif)

*(Fixed 45° isometric ParaView-style render via optional `[viz3d]` `PyVista` on a `128 × 64 × 64`, `Re = 100` CUDA D3Q19 run: smooth analytical CAD wing skin, nested red/blue $\omega_x$ wingtip vortex tubes, and seamless-loop flow-tracer comets; `Cl/Cd = +0.92`, `Cs = -3.8e-7`.)*

![3D Finite-Span Wing Tri-View Optimization](assets/wing3d_optimization.gif)

Cold-start 3D verification (`96 × 48 × 48`, `c = 18`, `b = 26`, `AR = 1.44`, `Re = 80`, 2,000 steps, 400-step trailing avg; constant-area taper keeps $S_{\text{ref}} = b \cdot \bar{c}$ invariant; ~23 s on CUDA):

| Policy | 3D Wing Params `(m, α, twist, λ)` | $C_d$ | $C_l$ | $C_l / C_d$ | Spanwise $C_s$ |
|---|---|---:|---:|---:|---:|
| **Baseline (NACA 0016 Straight)** | `(0.000, +0.0°, +0.0°, 1.00)` | `0.5599` | `0.0000` | `0.0000` | `+6.4e-08` |
| **Random Search (48 evals)** | `(0.011, +14.0°, +7.5°, 0.67)` | `0.6715` | `+0.4193` | `+0.6244` | `+4.3e-08` |
| **CEM (`examples/demo_wing3d_opt.py`)** | `(0.044, +14.6°, +6.1°, 0.80)` | `0.6791` | `+0.4481` | **`+0.6599`** | `-1.2e-07` |

---

### 3.2 2D Kármán Vortex Street Suppression (`WakeControlEnv`)

![2D Cylinder Karman Vortex Street Suppression](assets/wake_control.gif)

Cold-start wake verification (`320 × 128`, `D = 20`, `Re = 100`, 15,000 steps, 3,000-step trailing window; total drag includes both cylinder and splitter plate; ~57 s on CUDA):

| Configuration | Splitter Plate `(gap, L, α)` | System $C_{d,\text{mean}}$ | Lift $C_{l,\text{rms}}$ | Drag Change | Lift RMS Change |
|---|---|---:|---:|---:|---:|
| **Uncontrolled Cylinder** | — | `1.6950` | `0.3410` | — | — |
| **CEM Controlled (`examples/demo_wake_control.py`)** | `(1.67D, 1.87D, +0.24°)` | **`1.4593`** | **`0.1433`** | **`-13.9%`** | **`-58.0%`** |

---

### 3.3 2D NACA Airfoil Optimization (`AirfoilOptEnv`)

![2D Airfoil Vorticity Optimization](assets/airfoil_optimization.gif)

![CEM vs Random Optimization Summary](assets/airfoil_optimization_summary.png)

Cold-start steady verification (`160 × 64`, `chord = 32`, `Re = 100`, 1,800 steps, 600-step trailing avg):

| Policy | Airfoil Parameters `(m, p, t, α)` | $C_d$ | $C_l$ | $C_l / C_d$ | CPU Wall Time |
|---|---|---:|---:|---:|---:|
| **Baseline (NACA 0012)** | `(0.000, 0.40, 0.120, +0.0°)` | `0.5221` | `0.0000` | `0.0000` | — |
| **CEM (`examples/demo_optimize_airfoil.py`)** | `(0.060, 0.20, 0.140, +14.2°)` | `0.7435` | `+1.0901` | **`+1.4661`** | `~29 s` |
| **PPO + Custom CNN (`examples/train_ppo.py`, 2048 steps)** | `(0.009, 0.40, 0.080, +15.0°)` | `0.6259` | `+0.9976` | **`+1.5938`** | `~26 s` |
