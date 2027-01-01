# Changelog

All notable changes to **aero-rl** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2027-01-01

### Added
- **Public Pure-NumPy Optimizers (`aero_rl.opt`):** Promoted `CMAES`, `DiagonalCEM`, `GPBayesianOptimizer` (noisy Plug-In EI, analytical profile variance, ARD, and auto 16D TuRBO), `erf_approx`, and `normal_cdf` into the installable pure-NumPy `aero_rl.opt` subpackage (zero `scipy`/`torch`/`cma`/`botorch`), with stateless GP kernel/math primitives cleanly factored into `_gp_kernel.py`.
- **Public Lazy-Loaded RL & LQG Subpackage (`aero_rl.rl`):** Promoted pure-NumPy ERA/OKID-LQG (`ERALQGController`, `ERAModel`, `solve_dare_numpy`, `fit_okid_era`, `build_lqg_from_model`, `dare_residual`, `generate_prbs_excitation`, `collect_sysid_trajectory`, `identify_and_tune_era_lqg` — zero `torch`/`scipy`) alongside PEP 562 lazy-loaded PyTorch GPU-Native RL modules (`TanhNormal`, `ScaledBeta`, `RunningReturnNormalizer`, `ReflectionOp`, `build_cylinder_reflection_op`, `build_sphere3d_y_reflection_op`, `AsymmetricActorCriticMLP`, `AsymmetricActorCriticGRU`, `PPOv2Config`, `train_ppo_v2`, `SACConfig`, `SquashedGaussianActor`, `TwinQCritic`, `BatchedSACAgent`, `train_sac_batched`, `VRAMReplayBuffer`, `resolve_real_next`) with actionable `pip install "aero-rl[rl]"` guidance when PyTorch is absent.
- **PEP 561 Typing & Package Modularity:** Added `python/aero_rl/py.typed`, factored batched DR snapshot-pool and unsteady-gust helpers from `vec_cylinder_afc_env.py` into `BatchedDRGustController` (`_afc_dr.py`), added `tests/python/test_public_subpackages.py`, and extended Linux wheel packaging smoke tests to verify `py.typed`, `aero_rl.opt`, and `aero_rl.rl`.
- **Gymnasium Registry (`gym.make("AeroRL/...")`):** Added `aero_rl.registry` (`register_envs`, `list_registered_envs`, `REGISTERED_ENV_IDS`) and `[project.entry-points."gymnasium.envs"]` covering all 9 environments (including native `vector_entry_point` support for `VectorizedCylinderAFCEnv` and `VectorizedAirfoilStallAFCEnv`).
- **GitHub Actions CI, Community Files & Interactive Tutorial:** Added Linux CPU & wheel CI (`ci.yml`), tag/scheduled macOS ARM64 CI (`macos-ci.yml`), community release metadata (`CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md`, `.github/` templates), and `notebooks/01_quickstart_cfd_rl.ipynb`.

## [0.9.1] - 2026-12-25

### Fixed & Refined
- **NSCBC Corners & Wall-Aware Gradients:** Refined 2D/3D (single-instance and 2D-batched) `NSCBC` east-outlet corners/edges (`277×` / `659×` acoustic reflection reduction) and upgraded `step_grad` near-wall velocity gradients to 2nd-order half-step stencils (`HRR` Couette error `2.5e-6`, exact `0.0` spurious laminar Vreman viscosity).
- **Non-Equilibrium Hot-Start Refill:** Added two-pass $f^{\text{neq}}$ neighborhood extrapolation across all 4 backends to reduce shape-deformation density spikes.
- **Batched Domain Randomization Pool & Gust Normalization:** Expanded `IBatchedSolver` to a 32-slot lazy snapshot pool with async mask-upload synchronization, added instantaneous mean-velocity gust dynamic pressure normalization $q_\infty(t)$, and refined episode-level $C_{l,\text{rms}}$ reporting.
- **TuRBO GP-BO & Multi-Dim RL Core:** Upgraded pure-NumPy `GPBayesianOptimizer` with noisy Plug-In EI, analytic profile variance, continuous $\eta$ refinement, and 16D single-trust-region TuRBO; generalized `examples/_rl_core/` to arbitrary `act_dim >= 1` with PPO value clipping and added `examples/train_sphere3d_afc.py`.

## [0.9.0] - 2026-12-24

### Added
- **CFD Numerics (`v0.9a`):** 2D/3D (single-instance and 2D-batched) non-reflecting `OutletModel.NSCBC` and `OutletModel.Convective` east outlets, zero-near-wall-viscosity `SubgridModel.Vreman` LES, and `CollisionModel.HRR` collision with zero CUDA local spill.
- **Shape Parameterization & Optimizers (`v0.9b`):** Pure-NumPy local-support clamped 3D B-Spline FFD (`FFDLattice3D(basis="bspline")`), 2D CST airfoils (`cst.py`) with 2nd-order Bouzidi support in `AirfoilOptEnv`, and pure-NumPy `CMAES` / `GPBayesianOptimizer` (`examples/_opt_core/`).
- **Benchmarks:** Added `examples/benchmark_numerics_v09a.py` and `examples/benchmark_shape_opt_v09b.py`.

## [0.8.0] - 2026-12-21

### Added
- **GPU-Native RL Core & Linear Control (`v0.8a`):** Zero-copy privileged state (`return_privileged_state=True`), modular PyTorch RL core (`TanhNormal`, asymmetric GRU-PPO with auxiliary physics observer, equivariant batched SAC), and pure-NumPy `ERA/OKID-LQG` baseline (`examples/_rl_core/`, `examples/benchmark_rl_v08a.py`).
- **Per-Slot DR & Full Bouzidi Coverage (`v0.8b`):** Per-slot `nu`/`u_inlet` Domain Randomization in `IBatchedSolver` (`set_slot_flow_params`), race-free two-pass neighbor refill for deforming bodies, `wing3d_curved_links`, and optional `use_curved_boundary` across all 9 environments (`examples/benchmark_dr_v08b.py`).

## [0.7.0] - 2026-12-18

### Added
- **Batched Curved Boundaries (`v0.7a`):** Shared-geometry 2D sparse Bouzidi curved boundaries on `IBatchedSolver` (CPU & CUDA) and pure-NumPy `naca4_curved_links`.
- **High-AoA Stalled Airfoil AFC (`v0.7b`):** `AirfoilStallAFCEnv`, `VectorizedAirfoilStallAFCEnv`, `airfoil_surface_probes`, `airfoil_wake_probes`, discrete ZNMF dual synthetic jet actuation (DSJA), and `examples/train_airfoil_stall_afc.py`.

## [0.6.0] - 2026-12-16

### Added
- **3D STL FFD Optimization (`v0.6a`):** Pure-NumPy 3D Bernstein `FFDLattice3D`, `FFDParameterization`, `make_fastback_body_meshes`, `STLShapeOptEnv` with 2nd-order Bouzidi curved boundaries, and `examples/demo_stl_ffd_opt.py`.
- **Wall-Pressure POMDP AFC (`v0.6b`):** `cylinder_surface_probes`, VRAM observation noise (`obs_noise_std`), GPU-native batched GRU-PPO (`examples/train_afc_recurrent.py`, `examples/benchmark_pomdp_afc.py`), and modular documentation (`docs/SHOWCASE.md`, `docs/BENCHMARKS.md`, `docs/USAGE.md`).

## [0.5.0] - 2026-12-14

### Added
- **Engineering Physics (`v0.5a`):** 6-DoF wrenches (`compute_wrench`), multi-part `uint8` obstacle IDs (`compute_body_wrenches`), `BoundaryCondition.ChannelMovingGround`, and 3rd-order `CollisionModel.RR`.
- **STL Virtual Wind Tunnel & VTK (`v0.5b`):** Zero-dependency Binary/ASCII STL loader & 3-axis thin-wall voxelizer (`mesh_3d.py`), Base64 VTK `.vti`/`.vtp` export (`io_vtk.py`), `examples/wind_tunnel_stl.py`, and `examples/demo_ahmed_body.py`.
- **2nd-Order Curved Boundaries (`v0.5c`):** 2D/3D sparse Bouzidi boundaries (`set_curved_boundary_links`), spatial-hash `mesh_curved_links`, analytical curved link extractors (`curved_boundary.py`), and `examples/demo_bouzidi_accuracy.py`.

## [0.4.0] - 2026-12-12

### Added
- **Single-Pass Kernel Fusion (`v0.4a`):** Fused 2D/3D CUDA (0-byte local spill) and persistent OpenMP CPU LBM stepping, plus unified `src/core/validation.hpp`.
- **2D Batched Solver (`v0.4b`):** `IBatchedSolver`, `create_batched_solver`, L2-aware chunked `BatchedCudaSolver`, `BatchedCpuSolver`, 4D batched DLPack export, and masked snapshot restoration.
- **GPU-Native Vectorized AFC (`v0.4c`):** `VectorizedCylinderAFCEnv` and full-VRAM batched PPO (`examples/train_afc_batched.py`, `examples/benchmark_afc_batched.py`).

## [0.3.1] - 2026-12-12

### Added
- 3D flow probes (`ProbeArray3D`, `sphere_wake_probes`), 4-nozzle 3D ZNMF active flow control environment (`Sphere3DAFCEnv`), and PyVista 3D hairpin-vortex showcase (`examples/demo_sphere3d_afc.py`).

## [0.3.0] - 2026-12-11

### Added
- 2D/3D Smagorinsky LES (`smagorinsky_cs`) and device-side Welford force aggregation (`ForceStats`, `step_and_sample_forces`).
- 2D/3D Ladd moving walls / synthetic jets (`set_wall_velocity_cells`), east sponge layer (`sponge_width`, `sponge_strength`), and VRAM state snapshots (`save_snapshot` / `restore_snapshot`).
- 2D `ProbeArray`, `ProbeHistoryBuffer`, `CylinderAFCEnv`, and multi-algorithm AFC benchmarks (`examples/demo_cylinder_afc.py`, `examples/train_afc.py`, `examples/benchmark_afc.py`).

## [0.2.0] - 2026-12-10

### Added
- Standalone 3D D3Q19 CPU and optional CUDA solver (`src/core/{cpu,cuda}/d3q19/`), 3D Python bindings, and 3D zero-copy DLPack export.
- `Wing3DOptEnv`, 3D tri-view rendering (`render_3d.py`), optional `[viz3d]` PyVista showcase (`examples/render_wing3d_showcase.py`), and symmetric `d2q9/` / `d3q19/` core layout.

## [0.1.0] - 2026-12-10

### Added
- Initial release: pure C++23 D2Q9 CPU and optional CUDA LBM core, zero-copy `pybind11` NumPy views & 2D DLPack export, `AirfoilOptEnv`, `WakeControlEnv`, CEM/PPO demos, and CTest/Pytest suites.

[Unreleased]: https://github.com/0jiyejia0/aero-rl/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/0jiyejia0/aero-rl/compare/v0.9.1...v1.0.0
[0.9.1]: https://github.com/0jiyejia0/aero-rl/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/0jiyejia0/aero-rl/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/0jiyejia0/aero-rl/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/0jiyejia0/aero-rl/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/0jiyejia0/aero-rl/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/0jiyejia0/aero-rl/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/0jiyejia0/aero-rl/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/0jiyejia0/aero-rl/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/0jiyejia0/aero-rl/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/0jiyejia0/aero-rl/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/0jiyejia0/aero-rl/releases/tag/v0.1.0
