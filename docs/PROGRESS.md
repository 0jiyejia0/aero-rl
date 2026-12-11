# Project Progress (`aero-rl`)

> **用途：** 对内进度快照与新会话接力棒。每次新开对话可直接 `@docs/PROGRESS.md` 同步上下文。保持精简，只保留最新状态，不写流水账。

## 1. Current Phase

- **阶段：** **v0.3b 完成**（2D D2Q9 + 3D D3Q19 CPU/CUDA 四后端全面对等的 Ladd 动壁面/合成射流边界、可选海绵层出口与显存 D2D 轻量单槽状态快照全线就绪）。
- **当前目标：** 下一轮聚焦 `v0.3c`（基于本轮动壁面合成射流 + 亚毫秒快照热启的 `CylinderAFCEnv` 主动流控环境与流场探针模块）。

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
- **当前代码与测试状态：** `build/` CTest（8/8）、`build-cuda/` CTest（10/10）、`ruff check python/ tests/ examples/` 与 `pytest tests/python/`（95/95）全部零告警全绿。

## 3. Next Up

1. **v0.3c**：`CylinderAFCEnv` 主动流控（合成射流抑涡）Gymnasium 环境与流场探针观测模块（复用本轮 Ladd 动壁面、海绵出口与亚毫秒 VRAM 快照热启）。
2. **v0.4（规划）**：基于 3D DLPack `flow_gpu_tensor()` 的 GPU-native 3D CNN PPO 策略训练与多环境并行批量求解。

## 4. Open Questions / Blockers

- 无阻塞；2D D2Q9 + 3D D3Q19 双维度 CPU/CUDA 求解器、2D/3D DLPack GPU 零拷贝导出、三大 Gymnasium 环境（2D 翼型、2D 涡街抑制、3D 有限展长机翼）、CEM/PPO 基线与 README 可视化展示已全部就绪。
