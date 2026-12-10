# Project Progress (`aero-rl`)

> **用途：** 对内进度快照与新会话接力棒。每次新开对话可直接 `@docs/PROGRESS.md` 同步上下文。保持精简，只保留最新状态，不写流水账。

## 1. Current Phase

- **阶段：** Phase 5A（第二 CFD-RL 场景：高分辨率 2D 圆柱卡门涡街抑制控制 `WakeControlEnv`）已完成 → 2D CPU/CUDA 双后端与双环境闭环全线收官，后续按需推进 **Phase 5C（3D D3Q19 / DLPack GPU 导出）**
- **当前目标：** 在零改动 `src/core/` 与 `src/bindings/` 的前提下验证了架构通用性，完成了 `WakeControlEnv`、高分辨率 GPU 抑涡 Demo 与全套 C++/CUDA/Python 验证。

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
- **当前代码与测试状态：** `build/` CTest（4/4）、`build-cuda/` CTest（5/5）、`ruff check python/ tests/ examples/` 与 `pytest tests/python/`（37/37）全部零告警全绿；全部源码与测试文件严格满足单文件 ≤ 300 行、单函数 ≤ 50 行规范。

## 3. Next Up

1. **Phase 5C（可选演进）**：基于预留的 `FieldView::nz` 与独立实现路线（ADR-006）探索 3D D3Q19 求解器，或为 GPU RL 训练端新增 DLPack 零拷贝 `torch.Tensor` 导出。

## 4. Open Questions / Blockers

- 无阻塞；2D CPU/CUDA 求解器、双 Gymnasium 环境、CEM/PPO 基线与文档展示已全部就绪。
