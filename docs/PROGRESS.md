# Project Progress (`aero-rl`)

> **用途：** 对内进度快照与新会话接力棒。每次新开对话可直接 `@docs/PROGRESS.md` 同步上下文。保持精简，只保留最新状态，不写流水账。

## 1. Current Phase

- **阶段：** **v0.4a 完成（单实例 HPC 极限加速：2D/3D CUDA 单 Pass 核融合 + CPU OpenMP 持久化融合与带宽修复 + 公共参数校验抽离）**——严格零改动 `solver_interface.hpp`、`src/bindings/` 与 `python/aero_rl/`，全部物理精度与 pre-collision 状态契约 100% 保持不变；RTX 4070 Ti SUPER 吞吐跃升至 **13,843 MLUPS**（2D `1024×512`，4.1×）/ **5,810 MLUPS**（3D `64×32×32`，4.2×），2D/3D AFC（LES+海绵+动壁面）分别提速 **3.22×**（6,082 MLUPS）与 **2.44×**（2,226 MLUPS），CPU OpenMP 消除中小网格负加速并飙升至最高 **523 MLUPS**（2D，19.9×）/ **163 MLUPS**（3D，11.2×）。
- **当前目标：** 下一里程碑 `v0.4b`（基于 2D/3D DLPack `flow_gpu_tensor()` 的 GPU-native CNN 策略训练与多环境并行批量求解）。

## 2. Completed

- [x] **Phase 0（骨架与规范）**：项目目录结构、三层规则体系（`GEMINI.md`、`.agents/rules/`）与项目文档。
- [x] **Phase 1（构建配置 + C++23 CPU D2Q9 核心 + CTest）**：`CMakeLists.txt`、`pyproject.toml`、`.gitignore`、`src/core/` 与 4 项物理校验 CTest 零告警通过。
- [x] **Phase 2（pybind11 零拷贝绑定与打包）**：`src/bindings/module.cpp`（`aero_rl._core`，只读零拷贝 NumPy 视图 + `base` 生命周期绑定、GIL 释放、严格掩码校验、后端 `ValueError` 映射）及 Conda `aero-rl` 环境可编辑安装。
- [x] **Phase 3（Gymnasium 翼型环境、几何与渲染）**：`geometry.py`、`env.py`（`AirfoilOptEnv`）、`render.py` 及完整单元测试。
- [x] **Phase 4（RL 基线与可视化 Demo）**：零 PyTorch CEM Demo（冷启动 `Cl/Cd = +1.466`）、可选 `[rl]` 组 SB3 PPO + 32K 参数轻量 CNN（冷启动 `Cl/Cd = +1.594`）、`docs/assets/` 效果图/GIF 与 `README.md` 展示。
- [x] **Phase 5B（可选 CUDA 2D D2Q9 后端）**：`src/core/cuda/`（`-DENABLE_CUDA=ON`，静态链接 `cudart_static`、`mutable` Pinned 懒同步、GPU 双精度规约），CPU/CUDA 逐场精度 `~1e-6`，RTX 4070 Ti SUPER 实测 **4,288.6 MLUPS**（**114.4×** vs 1T CPU）。
- [x] **Phase 5A（高分辨率 2D 圆柱卡门涡街抑制控制 `WakeControlEnv`）**：
  - 零改动 `src/core/` 与 `src/bindings/`，保持 `env.py` 不变。
  - `python/aero_rl/geometry.py` 新增 `SplitterParams` 与 `cylinder_splitter_mask`（强制与主圆柱零重叠与边界安全边距校验）。
  - 独立新建 `python/aero_rl/wake_env.py`（`WakeControlEnv`，默认 `320 × 128`、`D = 20`、`Re = 100`、`+0.5` 轻微偏心触发涡街、`force_sample_stride = 5` 尾窗采样计算系统总 `cd_mean` 与 `cl_rms`，`reward = -(cd_mean + 2.0 * cl_rms)`），CPU 与 CUDA 均通过 `check_env`。
  - 新增 `tests/python/test_wake_env.py`（覆盖几何守卫、CPU/CUDA `check_env`、独立观测内存、发散保护与无控制高分辨率涡街起振校验）与 `examples/demo_wake_control.py`（RTX 4070 Ti SUPER 56.8 s 实跑：冷启动 15,000 步复核 `Cd` 降 **-13.9%**、`Cl_rms` 降 **-58.0%**，导出 1.4 MB 上下对照涡量 GIF `docs/assets/wake_control.gif` 并挂入 `README.md`）。
- [x] **Phase 5C-1（零外部依赖 DLPack 零拷贝 GPU Tensor 导出）**：
  - `ISolver` 最小扩展：`density_device()` / `velocity_x_device()` / `velocity_y_device()`、`device_id()` 与纯 C++ 整型句柄 `sync_for_external_stream(std::uintptr_t)`；CUDA 后端在 `CudaBuffers` 预创建无计时 `cudaEvent_t`，用 `cudaEventRecord` + `cudaStreamWaitEvent` 实现非阻塞流与 PyTorch 默认流/自定义流间的纯 GPU 侧无阻塞排序。
  - 新增 `src/bindings/dlpack_bridge.hpp`（内联标准 DLPack C ABI，零外部库与零 CUDA 头文件依赖）与 `DeviceFieldView`（`__dlpack__`、`__dlpack_device__`、`.shape`/`.device`/`.device_id`/`.data_ptr`，PyCapsule `"dltensor"`/`"used_dltensor"` 清理，以及 `Py_IsInitialized()` + `gil_scoped_acquire` 保护的 `deleter`）。
  - `aero-rl` Conda 环境升级至 `torch 2.11.0+cu128`（RTX 4070 Ti SUPER `torch.cuda.is_available() == True`，保持 `pyproject.toml` 零强依赖）；新增 `tests/python/test_dlpack.py` 实测 CPU/CUDA 指针位级一致、自定义流 CNN 前向反向零竞态与 `del solver` 后显存安全。
  - `examples/benchmark_backends.py` 新增观测导出延迟实测：3 通道 `(3, ny, nx)` GPU 观测在 `320×128` / `512×256` / `1024×512` 下由 Pinned Host 往返 `0.210 / 0.436 / 1.501 ms` 降至 DLPack `0.093 / 0.094 / 0.105 ms`（最高 **14.3×** 加速）；`examples/train_ppo.py` 新增 `--device auto|cpu|cuda` 并通过 GPU 端到端冒烟验证。
- [x] **v0.2a（3D D3Q19 CPU + 可选 CUDA 核心、3D pybind11/DLPack、物理校验与 Benchmark）**：
  - 统一接口最小扩展：`SolverConfig::nz = 1` 与 `ForceResult::fz = 0.0` 追加至末尾保持 100% 位置参数向后兼容；`factory.cpp` 按 `nz == 1`（2D）/ `nz >= 4`（3D）透明分派并对 `nz ∈ {0, 2, 3}` 抛错；`ISolver` 新增 `velocity_z()` / `velocity_z_device()`（2D 零分配返回空视图，Python 绑定层抛 `ValueError`）。
  - 独立新建 `src/core/cpu/d3q19/` 与 `src/core/cuda/d3q19/`（ADR-006，零维度模板）：19 速对称配对 SoA 双缓冲、统一 TRT/BGK 9 对碰撞、四外边界（含 `ChannelFreeSlip` `y/z` 侧面与 4 条 `y+z` 棱角复合镜面反射）、Hecht-Harting (2010) 3D Zou-He 速度入口/恒压出口、按权重层级分组求和消除 `float32` 向上舍入偏置、`double` 3D 动量交换 `(fx, fy, fz)` 与质量归约；CUDA 端采用零 `f_local[19]` 寄存器溢出的融合 `stream_and_macro_3d`、4 场 Pinned 懒同步与 Event 跨流同步。
  - `src/bindings/module.cpp` 适配 3D C 连续 `(nz, ny, nx)` `uint8` 掩码校验与 `velocity_z[_device]()`；零改动复用 `dlpack_bridge.hpp` 3D 分支直接导出 `(nz, ny, nx)` CUDA Tensor 并通过自定义流 `Conv3d` 前向反向零竞态测试。
  - 物理与一致性验证：新增 `test_3d_physics`（四边界静止流、自由滑移均匀流、周期/封闭腔质量守恒、发散检测与 3D 圆球 `Re=40` `Cd=2.154`、$|F_y|/F_x, |F_z|/F_x \sim 10^{-7}$ 严格对称）、`test_3d_cpu_cuda_parity`（全边界 + 热启动形变 3D CPU/CUDA 四场误差 `~1e-6`、`rel_mass_err ~1e-8`）及 `tests/python/test_3d_solver.py`。
  - 3D Benchmark（`examples/benchmark_backends.py --dim 3`，RTX 4070 Ti SUPER）：`64×32×32` / `128×64×64` / `192×96×96` 实测 **1,372.5 / 931.6 / 794.9 MLUPS**（最高 **144.5×** vs 1T CPU）；4 通道 `(4, nz, ny, nx)` GPU 观测导出由 `0.369 / 2.404 / 8.283 ms` 降至 DLPack `0.098 / 0.170 / 0.340 ms`（最高 **24.4×** 加速）。
- [x] **v0.2b（3D 有限展长机翼优化环境 `Wing3DOptEnv`、正交三视图切片渲染与 GPU Demo）**：
  - 零改动 `src/core/` 与 `src/bindings/`，独立新建 `python/aero_rl/geometry_3d.py`（`sphere_mask`、`Wing3DParams` 与等面积梢根比 `wing3d_mask`：强制 6 面边距、厚度下限、位级 `z` 对称并返回精确 `planform_area` 防缩小面积作弊）。
  - 独立新建 `python/aero_rl/render_3d.py`（零整场拷贝计算 XY $\omega_z$、XZ $|\mathbf{u}|$ 叠加机翼投影轮廓、YZ 下游横流 $\omega_x$ 叠加共享尺度箭头直观呈现 3D 翼尖涡对；函数内延迟导入 `matplotlib`）。
  - 独立新建 `python/aero_rl/wing3d_env.py`（`Wing3DOptEnv`，默认 `96×48×48`、`c=18`、`b=26`、`Re=80`、`force_sample_stride=5`；采用 221 KB 紧凑三正交切片 `Dict` 观测 + 延迟 `torch` 的 3D DLPack `flow_gpu_tensor()`；CPU & CUDA 双后端通过 `check_env`）并在 `__init__.py` 公开导出。
  - 新增 `tests/python/test_wing3d_env.py` 与 `examples/demo_wing3d_opt.py`（RTX 4070 Ti SUPER CUDA 23 s 实跑：冷启动 2,000 步复核基准直机翼 `Cl/Cd=0.000` → Random `+0.6244` → CEM **`+0.6599`**、`Cs = -1.2e-7`，导出 2×3 正交三视图翼尖涡对比动图 `docs/assets/wing3d_optimization.gif` 并挂入 `README.md`）。
- [x] **v0.2.0 封版润色（`src/core/` 对称目录整理 + 可选 PyVista 3D 透视展示动图）**：
  - 任务 A（纯路径整理，零物理/API 变更）：将现有 2D CPU 7 文件移入 `src/core/cpu/d2q9/`、2D CUDA 8 文件移入 `src/core/cuda/d2q9/`（`cuda_utils.hpp` 留顶层供 2D/3D 共享），与 `d3q19/` 平级对称并列；同步更新 `CMakeLists.txt` 与 `factory.cpp`，`src/bindings/` 零改动。
  - 任务 B（可选 `[viz3d]` 3D 透视动图）：`pyproject.toml` 新增独立可选组 `viz3d = ["pyvista>=0.44"]`；新增 `examples/render_wing3d_showcase.py`（延迟导入 `pyvista`，`128×64×64`, `Re=100` RTX 4070 Ti SUPER CUDA 稳态跑出 `Cl/Cd=+0.9170`, `Cs=-3.76e-7`），固定经典 45° 等轴测视角渲染解析 CAD 光滑机翼 + 双层半透明红蓝 $\omega_x$ 翼尖涡管 + 沿三维螺旋流线按局部速度推进的无缝循环发光示踪流带，导出 `docs/assets/wing3d_showcase_3d.gif`（1.17 MB, 36 帧）并挂入 `README.md`。
- [x] **v0.3a（Smagorinsky LES 2D+3D CPU/CUDA + `ISolver` 区间受力聚合 + 版本号同步 `0.3.0`）**：
  - **最小接口扩展与版本对齐**：`SolverConfig` 末尾追加 `smagorinsky_cs = 0.0f`（校验有限且 `>= 0`）；新增 `ForceStats` 与 `ISolver::step_and_sample_forces(total_steps, sample_window, sample_stride = 1)`（Python 绑定释放 GIL 并公开导出 `ForceStats`）；同步 `CMakeLists.txt`、`pyproject.toml`、`python/aero_rl/__init__.py` 与 `test_bindings.py` 版本号至 `0.3.0`。
  - **零额外全局内存 Smagorinsky LES**：在 `d2q9/` 与 `d3q19/` CPU/CUDA 碰撞核中按宿主 `smag_coeff > 0` 分派独立 LES 路径（`cs == 0` 路径完全不动、零性能回退）；寄存器内由相反配对偶非平衡分量累加 $\Pi_{\alpha\beta}^{\text{neq}}$（含非对角项系数 2），采用分子有理化公式 $\tau_{+,\text{eff}} - 0.5 = 3\nu + \Delta\tau$ 消除低粘 TRT `float32` 抵消误差，并让 `f_0` 与所有配对共用局部 $\omega_{+,\text{eff}}$ 保持精确质量守恒；3D CUDA 采用两遍扫描避免 `f_local[19]` 溢出，`nvcc --ptxas-options=-v` 实测 2D/3D LES 核仅占 `46`/`48` 寄存器、`0` 字节 local spill（RTX 4070 Ti SUPER 3D `128×64×64` LES 达 `765.6 MLUPS` vs. 无 LES `798.1 MLUPS`，仅 4.1% 开销）。
  - **零堆分配区间受力聚合**：CPU 端与 CUDA 端均采用 `double` 单遍 Welford 算法计算均值与去均值脉动 RMS；CUDA 端新增 1 线程设备端 Welford 核与 40B/56B 固定缓冲消除逐样本主机同步（`WakeControlEnv` `320×128` 240 样本窗口提速 **2.00×**）；`env.py`、`wake_env.py`、`wing3d_env.py` 已复用该接口并与逐次采样严格对齐。
  - **高雷诺数与一致性验证**：新增 `test_les_and_force_stats` 与 `tests/python/test_les_and_force_stats.py`，验证 2D 圆柱 `Re=1600`（BGK/TRT 无 LES 均发散，开启 LES 稳跑 1000 步）与 3D 圆球 `Re=800`（Channel/Periodic 无 LES 发散，开启 LES 稳跑 500 步），以及 2D/3D CPU vs. CUDA LES（TRT & BGK）逐场误差 `~1e-6–6e-6`。
- [x] **v0.3b（2D+3D 对称 Ladd 动壁面/合成射流 + 可选海绵出口 + 轻量单槽状态快照）**：
  - **Ladd 动壁面与受力防作弊**：`ISolver` 新增 `set_wall_velocity_cells(indices, ux, uy, uz, count)`（原子替换语义，严格校验越界/重复/固体格/亚声速 $|\mathbf{u}_w|<0.5$）与 `clear_wall_velocities()`；Pull 迁移叠加固定 $\rho_0$ 的 $+6w_i\rho_0(\mathbf{c}_i\cdot\mathbf{u}_w)$ 保证对称射流 ZNMF，动量交换受力同步叠加 $+6w_k\rho_0(\mathbf{c}_k\cdot\mathbf{u}_w)$ 自动计入射流反推力与动壁面切应力；Python 绑定（`wall_velocity_bridge.hpp`）同时支持 1D 扁平索引 `(K,)` 与 `(K, 2)/(K, 3)` 坐标数组；懒分配 + `template <bool kMovingWall>` 静态特化确保未激活时零显存与零 MLUPS 回退（`nvcc --ptxas-options=-v` 实测所有 2D/3D 核 0 字节 spill）。
  - **可选海绵层出口**：`SolverConfig` 追加 `sponge_width = 0`、`sponge_strength = 0.0f`，在东出口 `x >= nx - sponge_width` 叠加二次递增 $\Delta\tau_{\text{sponge}}(x)$ 并自然兼容层流、TRT 与 Smagorinsky LES（三路分派：原有层流核零改动 / 单遍海绵核 / LES+海绵核）；同步将 CPU 碰撞核抽离至 `collide.hpp/.cpp`。
  - **轻量单槽状态快照**：`ISolver` 新增 `save_snapshot()`、`restore_snapshot()`、`has_snapshot()`（懒分配，保存 `f_curr`/宏观场/`mask`/`step_count`/稀疏壁面速度，发散时拒存，恢复后清发散标志并置 `host_fields_dirty_ = true`）；CUDA 端全程 VRAM D2D `cudaMemcpyAsync`，实测恢复延迟 2D `320×128` **0.051 ms**、3D `128×64×64` **0.313 ms**。
  - **物理校验与奇偶一致性**：新增 `test_ladd_moving_wall`（2D/3D Couette 解析解 `~5e-7–1.4e-6`、冲量-动量定理误差 `~4.5e-6`、2D Magnus 升力 6 位有效数字反对称、2D/3D ZNMF 质量误差 `~2e-6–3e-6`）、`test_sponge_and_snapshot` 与 `tests/python/test_moving_wall_sponge_snapshot.py`；2D/3D 联合开启 Ladd+Sponge+LES+Snapshot 时 CPU vs. CUDA 逐场误差 `~1e-6–1.8e-6`。
- [x] **v0.3c（通用流场探针 `probes.py` + 闭环主动流控环境 `CylinderAFCEnv` + 零 PyTorch 抑涡 Demo）**：
  - **零改动 C++/CUDA/绑定**：严守仅增改 Python 侧代码与文档，零破坏既有 3 个环境与几何/渲染 API，继续保持 `import aero_rl` 零 `matplotlib`/`PIL`/`torch` 强依赖。
  - **流场探针模块（`python/aero_rl/probes.py`）**：新增 `ProbeArray`（只读 `(M, 2)` 整数坐标、严格流体与边界校验、零整场拷贝采样、动压/来流速度/特征长度无量纲化，支持 `pressure/ux/uy/vorticity` 局部 4 邻域中心差分）、`cylinder_wake_probes`（默认 66 点精确上下镜像近壁环+尾迹网格，自动避开固体/边格/海绵层）与 `ProbeHistoryBuffer`（首帧铺满防冷启阶跃、返回独立拷贝）。
  - **闭环主动流控环境（`python/aero_rl/cylinder_afc_env.py` + `_afc_utils.py` + `render.py` 扩展）**：默认 `320×128, D=20, u=0.08, Re=100, TRT, sponge=(32, 0.5)`，`cy=0.5*(ny-1)` 精确对称圆柱 + $\pm 90^\circ$ 余弦/均匀剖面严格离散 ZNMF 合成射流（每槽 5 个镜像表面格点）、`n_substeps=100 / ramp_chunks=5` 步内线性斜坡防声波 + 并行方差精确受力合并、首次预热触发涡街并保存亚毫秒快照 + 后续同 seed 位级可复现相位重置、`obs_mode="probes"|"full_field"` 双轨观测 + 2D DLPack `flow_gpu_tensor(device_id=None)` 与叠加探针/射流箭头渲染；全部公开符号已在 `__init__.py` 导出。
  - **无控 $Re=100$ 基准校验与闭环抑涡 Demo（`examples/demo_cylinder_afc.py`）**：零 PyTorch、RTX 4070 Ti SUPER CUDA 实跑 51.5 s：无控基准零填充 FFT 实测 $St=0.1914$（$T=1306.1$ 步）、$C_d=1.7569$、$C_{l,\text{rms}}=0.3644$；13 维零偏置奇对称探针反馈策略 $a_t=\tanh(\mathbf{w}^\top\phi(o_t))$ 经 12 轮 CEM 优化实现 **$C_d$ 降 -10.32%**（`1.7678 → 1.5853`）、**$C_{l,\text{rms}}$ 降 -68.02%**（`0.3491 → 0.1116`）、稳态控制能耗仅 $|a|_{\text{rms}}=0.189$，并在 4 个不同初始脱落相位均泛化至 `-9.9%–-10.3%` 减阻与 `-58.1%–-68.0%` 升力抑制；导出 1.33 MB 对比动图 `docs/assets/cylinder_afc.gif` 并挂入 `README.md`。
  - **测试覆盖**：新增 `tests/python/test_probes.py`、`tests/python/test_cylinder_afc_env.py` 与 `test_examples.py` 冒烟测试（共新增 19 项 Pytest，覆盖 CPU/CUDA 双模式 `check_env`、离散 ZNMF 质量守恒、快照热启复现、并行方差受力对齐、`flow_gpu_tensor` DLPack 与延迟导入守卫）。
- [x] **v0.3d（v0.3.0 封版收官：多算法多种子深 RL 基准 + 高雷诺数 LES 湍流主动流控演示）**：
  - **零改动核心包**：严守零改动 `src/core/`、`src/bindings/` 与 `python/aero_rl/`；所有深 RL 脚本隔离在 `examples/` 并配备 `pip install -e ".[rl]"` 友好导入提示。
  - **统一训练与多种子基准套件**：新增 `examples/train_afc.py`（支持 `ppo`/`sac`/`td3`、随机相位训练 `randomize_phase=True`、`--device auto` 为 PPO 自动分派 CPU MLP 提速 1.44× 并消除告警 / 为 SAC&TD3 分派 CUDA MLP、对齐横轴 `_AFCEvalCallback` 学习曲线回调、确定性 4 相位评测与 JSON/GIF 导出）与 `examples/benchmark_afc.py`（多种子聚合、横向对比 Uncontrolled 与 13 维 CEM 基线并导出论文级双联图 `docs/assets/afc_benchmark_summary.png`，109.4 KB）。
  - **$Re=100$ 3 算法 × 3 种子 CUDA 实跑基准**（RTX 4070 Ti SUPER，统一 `12,000` 步，4 相位 `(0, 325, 650, 975)` 均值 ± 标准差）：**PPO** `return +10.28±0.40, Cd -10.15±0.13%, Cl_rms -51.12±4.33%, |a|=0.311, 77.5s`；**SAC** `return +10.49±0.10, Cd -9.06±0.08%, Cl_rms -57.63±1.83%, |a|=0.151, 161.6s`；**TD3** `return +9.91±0.19, Cd -8.53±0.18%, Cl_rms -58.03±2.50%, |a|=0.180, 111.7s`（对照 13 维对称先验 CEM：`return +11.30, Cd -10.20%, Cl_rms -64.69%`）。
  - **高雷诺数 Smagorinsky LES 湍流主动流控（$Re=800, C_s=0.14$）**：验证无 LES（$C_s=0$）在第 1,160 步发散；开启 LES 后稳态无控 $St=0.2402, T=1041$ 步、$C_d=2.260, C_{l,\text{rms}}=1.029$；SAC 训练 14,000 步（197.3 s，零发散）实现 4 相位 `(0, 260, 520, 780)` 均值 **$C_d$ 降 -25.03%**（`2.260 → 1.694`）、**$C_{l,\text{rms}}$ 降 -17.25%**（`1.029 → 0.850`），导出 `docs/assets/cylinder_afc_les.gif`（1.32 MB / 27 帧）并完成目检。
  - **封版整理与冒烟测试**：更新 `pyproject.toml` 描述为 `2D & 3D LBM CFD environment`、同步 `README.md` 与 `DECISIONS.md`（ADR-020）、在 `test_examples.py` 补充 `train_afc` + `benchmark_afc` CPU 冒烟测试并清理临时 `outputs/`。
- [x] **v0.3.1（3D 主动流动控制 `Sphere3DAFCEnv`、`ProbeArray3D` 与 PyVista 3D 发卡涡对比动图）**：
  - **零改动 C++/CUDA 核心与绑定**：`src/core/` 与 `src/bindings/` 零改动；项目版本号统一同步至 `0.3.1`（`CMakeLists.txt`、`pyproject.toml`、`__init__.py`、`test_bindings.py`），并保持 `import aero_rl` 零 `matplotlib`/`PIL`/`torch`/`pyvista` 强依赖。
  - **3D 探针与四嘴 ZNMF 射流模块**：新增 `python/aero_rl/probes_3d.py`（`ProbeArray3D` 只读 `(M, 3)` 坐标零整场拷贝采样 + `sphere_wake_probes` 按四元组 `[(+z,+y), (+z,-y), (-z,+y), (-z,-y)]` 输出 76–80 个严格 `y/z` 双向镜像流体探针）与 `python/aero_rl/_afc_utils_3d.py`（D3Q19 18 邻域表面格提取、`±y/±z` 四嘴各 20 格精确镜像与离散 3D ZNMF 单位速度、`merge_force_stats_3d` 并行方差精确合并）。
  - **3D 圆球闭环主动流控环境（`python/aero_rl/sphere3d_afc_env.py`）**：默认 `144×64×64, D=16, u=0.08, Re=500, TRT, smagorinsky_cs=0.18, sponge=(24, 0.5)`（实测 `cs=0/0.14` 于 384 步发散，`cs=0.18` 以 ~905 MLUPS 稳定跑通并留足 5D 尾迹）、2D 连续动作 `(a_y, a_z)` 步内平滑斜坡、0.31 ms 3D VRAM 快照热启与同 seed 位级可复现相位重置、`obs_mode="probes"|"slices"` 双轨观测、3D DLPack `flow_gpu_tensor(device_id=None)` 与 `render_3d` 三视图渲染；公开导出 `ProbeArray3D`、`sphere_wake_probes`、`Sphere3DAFCEnv`。
  - **3D 发卡涡闭环控涡 Demo 与 PyVista 对比动图（`examples/demo_sphere3d_afc.py` + `_sphere3d_viz.py`）**：零 PyTorch，11 维 90° 旋转等变零偏置探针反馈策略（正交 `y/z` 轴共享权重）在 RTX 4070 Ti SUPER CUDA 上经 10 轮 CEM 优化（370 s）：无控 $Re=500$ LES 基准 $St=0.1031, C_d=0.8218, C_{l,\text{rms}}=0.0329, C_{s,\text{rms}}=0.0373$；闭环四嘴射流在 3 个相位（`+0 / +500 / +1000` 步）均将横向力幅值 `|C_perp|` 压低 **-41.1% ~ -50.7%**、横向力脉动 `C_perp_rms` 压低 **-49.1% ~ -62.6%**（`|a|_rms=0.247`）；固定 45° 等轴测 PyVista Q-criterion（$\omega_x$ 红蓝着色）+ 四嘴动态红/青锥体 + 同步底部遥测导出 `docs/assets/sphere3d_afc_3d.gif`（941.5 KB，零 VTK 告警，支持无 PyVista 降级 `render_3d` 切片）。
  - **测试覆盖**：新增 `tests/python/test_probes_3d.py`、`tests/python/test_sphere3d_afc_env.py` 与 `test_examples.py` 3D AFC 冒烟测试（共新增 15 项 Pytest）。
- [x] **v0.4a（单实例 HPC 极限加速：2D/3D CUDA 单 Pass 核融合 + CPU OpenMP 融合与带宽修复 + 公共参数校验抽离）**：
  - **严格零改动边界**：`src/core/solver_interface.hpp`、`src/bindings/` 与 `python/aero_rl/` 零改动；对外 pre-collision `f_curr` + 同步宏观场契约 100% 不变；默认 `ENABLE_CUDA=OFF` 与 `ENABLE_OPENMP=OFF` 均零告警编译。
  - **公共校验抽离（`src/core/validation.hpp`）**：统一四后端的 `SolverConfig`、`RelaxationParams`、掩码、采样参数及稀疏动壁面校验，消除四处维护分叉并大幅瘦身 `cuda/*/solver.cpp`。
  - **2D/3D CUDA 单 Pass 核融合（`src/core/cuda/{d2q9,d3q19}/fused_step.cu`）**：实现 Prologue → 单 Pass `pull_bc_macro_collide`（内联 Zou-He/Hecht-Harting、中间步省去全局宏观场写回，流量压至 72 B/152 B）→ Epilogue；按 `<CollisionMode, BoundaryCondition, kMovingWall>` 静态特化并采用显式标量 `f0..f18` + 编译期方向折叠 + 32 位坐标，`nvcc --ptxas-options=-v` 实测全部 2D（`36–48` 寄存器）与 3D（`48–78` 寄存器，含全融合 3D LES+动壁面）核函数均 **0 字节 stack frame / 0 字节 local spill**；`momentum_exchange_force` 新增 `kFromPostCollision` 模板使 `step_and_sample_forces` 即使在 `stride=1` 下亦全程不断开融合。
  - **2D/3D CPU 融合与持久 OpenMP（`src/core/cpu/omp_utils.hpp` + `step_fused.hpp/.cpp`）**：单外层 `#pragma omp parallel` 配合奇偶缓冲切换将每步压至 1 次 `omp barrier`；基于 `row_near_solid` 标志在纯流体内部行启用无分支 SIMD 扫描；`choose_omp_threads()` 严守 `OMP_NUM_THREADS` 同时在小网格按单元/行数裁剪、在高核 SMT 宿主默认留 ~1/3 逻辑核余量消除抢占卡顿；同步在持久并行区内融合 `step_and_sample_forces`。
  - **实测吞吐与验证**：RTX 4070 Ti SUPER 2D 达 `1655 / 4514 / 11944 / 13843 MLUPS`（最高 **4.38×**）、3D 达 `5810 / 1995 / 1912 MLUPS`（最高 **4.17×**），2D/3D AFC（LES+海绵+动壁面）达 `6082 / 2226 MLUPS`（**3.22× / 2.44×**）；CPU OpenMP 2D 达 `294 / 523 / 485 / 367 MLUPS`（最高 **19.9×**）、3D 达 `146 / 163 / 155 MLUPS`（最高 **11.2×**），CTest 耗时由 `56.1 s` 缩至 `6.4 s`；新增 `test_fused_step_equivalence` 验证 2D/3D 全边界/LES/海绵/动壁面/OpenMP 的 `step(1)×N == step(N)` 与 `stride=1/5` 精确对齐。
- **当前代码与测试状态：** `build/` CTest（9/9）、`build-cuda/` CTest（11/11）、`ruff check python/ tests/ examples/` 与 `pytest tests/python/`（130/130）全部零告警全绿。

## 3. Next Up

1. **v0.4b（规划）**：基于 2D/3D DLPack `flow_gpu_tensor()` 的 GPU-native CNN/MLP PPO 策略训练、高雷诺数 LES 湍流闭环主动流控基准与多环境并行批量求解。

## 4. Open Questions / Blockers

- 无阻塞；2D D2Q9 + 3D D3Q19 双维度 CPU/CUDA 求解器（含 Smagorinsky LES、Ladd 动壁面/合成射流、海绵出口、设备端 Welford 聚合与 VRAM D2D 快照）、2D/3D DLPack 零拷贝导出、四大 Gymnasium 环境（2D 翼型、2D 被动抑涡、2D 合成射流闭环 AFC、3D 有限展长机翼）、CEM/PPO 基线与 README 可视化展示已全部就绪。
