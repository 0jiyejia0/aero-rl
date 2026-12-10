# Project Progress (`aero-rl`)

> **用途：** 对内进度快照与新会话接力棒。每次新开对话可直接 `@docs/PROGRESS.md` 同步上下文。保持精简，只保留最新状态，不写流水账。

## 1. Current Phase

- **阶段：** **v0.2a（独立 3D D3Q19 核心求解器：CPU + 可选 CUDA + 3D pybind11/DLPack + 物理校验与 Benchmark）** 已完成 → 2D D2Q9 与 3D D3Q19 双维度 CPU/CUDA 后端与零拷贝 DLPack 导出全线就绪，下一阶段按需开启 **v0.2b（3D Gymnasium 环境与 3D 渲染）**
- **当前目标：** 在零破坏现有 2D D2Q9 路径、严守 ADR-006（无维度模板黑魔法）与 `src/bindings/` 零 CUDA 头文件红线的前提下，落地完整 3D D3Q19 CPU/CUDA 双后端、3D `(nz, ny, nx)` 只读零拷贝 NumPy / DLPack GPU 导出及全套物理一致性验证。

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
- **当前代码与测试状态：** `build/` CTest（5/5）、`build-cuda/` CTest（7/7）、`ruff check python/ tests/ examples/` 与 `pytest tests/python/`（48/48）全部零告警全绿；全部源码与测试文件严格满足单文件 ≤ 300 行、单函数 ≤ 50 行规范。

## 3. Next Up

1. **v0.2b（可选演进）**：基于已就绪的 3D D3Q19 CPU/CUDA 求解器与 3D DLPack 零拷贝导出构建 3D Gymnasium 环境（如 3D 翼型/钝体减阻）与 3D 切片/等值面可视化。

## 4. Open Questions / Blockers

- 无阻塞；2D D2Q9 + 3D D3Q19 双维度 CPU/CUDA 求解器、2D/3D DLPack GPU Tensor 零拷贝导出、双 2D Gymnasium 环境、CEM/PPO 基线与文档展示已全部就绪。
