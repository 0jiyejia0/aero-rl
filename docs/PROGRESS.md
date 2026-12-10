# Project Progress (`aero-rl`)

> **用途：** 对内进度快照与新会话接力棒。每次新开对话可直接 `@docs/PROGRESS.md` 同步上下文。保持精简，只保留最新状态，不写流水账。

## 1. Current Phase

- **阶段：** Phase 5C-1（零外部依赖 DLPack 零拷贝 GPU Tensor 导出）已完成 → 2D CPU/CUDA 双后端、双环境与零拷贝 GPU Tensor 互操作全线就绪，下一阶段按需开启 **v0.2 / Phase 5C-2（独立 3D D3Q19 求解器）**
- **当前目标：** 在严守 `src/bindings/` 零 CUDA 头文件依赖与 100% 向后兼容既有 NumPy 只读视图的前提下，打通了 `CUDA VRAM -> DLPack -> PyTorch GPU Tensor` 零 PCIe 往返导出与跨流 Event 同步链路。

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
- **当前代码与测试状态：** `build/` CTest（4/4）、`build-cuda/` CTest（5/5）、`ruff check python/ tests/ examples/` 与 `pytest tests/python/`（42/42）全部零告警全绿；全部源码与测试文件严格满足单文件 ≤ 300 行、单函数 ≤ 50 行规范。

## 3. Next Up

1. **Phase 5C-2 / v0.2（可选演进）**：基于预留的 `FieldView::nz` 与独立实现路线（ADR-006）探索 3D D3Q19 CPU/CUDA 求解器。

## 4. Open Questions / Blockers

- 无阻塞；2D CPU/CUDA 求解器、DLPack GPU Tensor 零拷贝导出、双 Gymnasium 环境、CEM/PPO 基线与文档展示已全部就绪。
