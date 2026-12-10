# Architecture Decision Records (`aero-rl`)

> **用途：** 记录关键架构拍板与取舍（每条控制在 3 行左右），防止后续迭代忘记当初考量而破坏设计边界。

---

### ADR-001: 三层严格架构隔离
- **决策：** 严格划分 `src/core/`（纯 C++23 物理核）、`src/bindings/`（极薄 pybind11 胶水层）、`python/aero_rl/`（Gymnasium 环境、几何与渲染）。
- **原因：** 物理核心零 Python 与外部第三方依赖，编译快、可独立 CTest 验证，且不受上层 RL 框架变动影响。
- **边界：** `src/bindings/` 只能包含 `solver_interface.hpp`，严禁直接 include `src/core/cpu/` 或未来任何具体后端头文件，也不写物理逻辑。

### ADR-002: 可插拔后端接口与反过度设计
- **决策：** 通过 `ISolver` 抽象接口与 `create_solver(backend, config)` 工厂解耦后端，默认 `ENABLE_CUDA=OFF` 编译纯 CPU 版本；MVP 阶段不建任何 `.cu` 空桩或提前写 GPU 分配器。
- **原因：** LBM 每次 `step(n)` 粒度粗，虚函数分派开销可忽略，且未来接入 CUDA 时上层 Gymnasium 代码和测试用例无需改动，可直接用 CPU 结果校验 CUDA 精度。
- **边界：** `solver_interface.hpp` 保持 NVCC 兼容的简洁 C++ 语法；具体实现与工厂分发隔离在 `.cpp` 中。

### ADR-003: SoA 内存布局、行主序约定与热循环零分配
- **决策：** D2Q9 分布函数采用 SoA 布局（`f[9][nx * ny]`）加预分配双缓冲（`f_curr`, `f_next`）；网格索引统一 C 行主序（2D `y * nx + x`，未来 3D `(z * ny + y) * nx + x`）。
- **原因：** SoA 同时利于 CPU SIMD 自动向量化与未来 GPU 合并访存；双缓冲确保 `step()` 热循环零堆分配；统一行主序直接对齐 NumPy `(ny, nx)`，从根源消除转置 Bug。
- **边界：** 所有求解器状态封装在实例内部，严禁全局可变状态，保证多环境并行安全。

### ADR-004: 混合精度与 Release 级数值安全
- **决策：** 在 `src/core/solver_interface.hpp` 统一定义 `using Scalar = float;` 用于场存储与热循环计算；全局标量归约（总质量、动量交换受力求和）允许使用 `double`；`is_diverged()` 必须在 Release 构建下同样生效。
- **原因：** LBM 为内存带宽受限型计算，`float` 可减半带宽并翻倍 SIMD 吞吐；归约用 `double` 防止大量格子求和漂移；RL 探索可能生成极端几何导致流场发散，不能仅靠 debug `assert`。
- **边界：** 严禁在热循环里混入隐式 `double` 常量拖慢向量化；检测到非有限值或 `rho <= 0` 时置位 `diverged_` 并交由上层环境安全终止回合。

### ADR-005: 物理量归属与零拷贝/所有权边界
- **决策：** 动量交换受力在 C++ 后端内部计算，涡量等派生诊断场在 Python 层基于零拷贝速度视图用 NumPy 现算；C++ 通过只读零拷贝视图暴露宏观场（$\rho, u_x, u_y$），但 `env.reset()/step()` 返回给外部 RL 的 `observation` 必须拥有独立内存。
- **原因：** 动量交换依赖 9 个分布函数 $f_i$，绝不能把 $f_i$ 拷回 Python；涡量在 2D 下 NumPy 中心差分耗时极低，不放进 C++ 可省内存且减少未来 3D/CUDA 的维护负担；`observation` 独立内存可防止 ReplayBuffer 中缓存的旧观测被下一次 `solver.step()` 原地覆写。
- **边界：** `ISolver` 只暴露最小完备宏观场，不在中间 reward/渲染步骤做多余 `.copy()`。

### ADR-006: 可读性优先与 2D → 3D 演进路线
- **决策：** 优先编写标准、直白、易审阅的代码，禁止无注释黑魔法；`FieldView` 预留 `nz = 1` 且速度接口按分量命名（`velocity_x`/`velocity_y`），但未来扩展 3D 时采用独立实现，不用复杂 `template<int Dim, int Q>` 硬揉 2D 与 3D。
- **原因：** D2Q9 与 D3Q19/D3Q27 的碰撞展开、边界条件与几何处理差异巨大，强行模板合并会显著降低可读性与维护性；预留 `nz = 1` 和扁平 `uint8_t` 掩码则几乎零成本即可保证接口平滑演进。
- **边界：** 确需使用底层技巧或物理公式（如 `py::capsule` 生命周期、Zou-He 边界、平衡态公式）时，必须在代码旁用简短注释说明原理与目的。

### ADR-007: Phase 1 碰撞模型、风洞边界与受力归一化边界
- **决策：** CPU 核心同步支持 `BGK` 与 `TRT`（统一对称/反对称成对碰撞核，默认 `TRT` $\Lambda = 0.25$）；风洞默认采用 Zou-He 速度入口 + Zou-He 恒压出口 + 上下自由滑移（`ChannelFreeSlip`），另提供 `ChannelNoSlip`、`Periodic`、`ClosedBox`；C++ `compute_forces()` 仅输出障碍物原始合力 `(fx, fy)`，无量纲 $C_d / C_l$ 由 Python 层按任务特征长度 $L_{\text{ref}}$ 归一化。
- **原因：** TRT 在中雷诺数与不规则 RL 障碍物下稳定性远优于 BGK 且代码增量极小；自由滑移上下边界在紧凑网格下避免壁面边界层阻塞与入口四角速度跳变；原始力与 $L_{\text{ref}}$ 解耦避免动态掩码切换导致参考尺度过期或 `u_inlet = 0` 除零歧义。
- **边界：** `compute_forces()` 仅统计 `mask != 0` 障碍物连杆，不计入外边界壁面阻力；在反射性 Zou-He 通道中测量稳态/准稳态气动力时应对采样窗口做时间平均以滤除初始声波。

### ADR-008: pybind11 零拷贝生命周期绑定与 Python 侧异常/掩码契约
- **决策：** 扩展模块命名为 `aero_rl._core`（由 `aero_rl/__init__.py` 重导出）；宏观场视图以 Python `ISolver` 对象作为 NumPy `base` 绑定生命周期并调用 `setflags(write=False)`；`step()` 与 `compute_forces()` 释放 GIL；`create_solver()` 将不可用后端统一映射为 `ValueError`；`set_obstacle_mask()` 严格要求 2D `(ny, nx)`、`uint8`、C 连续数组（类型错误抛 `TypeError`，形状/连续性错误抛 `ValueError`）。
- **原因：** NumPy `base` 原生兼容 `std::unique_ptr<ISolver>` 且无需额外 `shared_ptr`/`py::capsule` 堆分配，同时覆盖派生切片生命周期；拒绝隐式强转与拷贝可从源头避免转置或截断 Bug；`pyproject.toml` 设置 `build-dir = "_skbuild/{wheel_tag}"` 配合 `CMakeLists.txt` 的 `pybind11` 回退定位，确保 `editable.rebuild = true` 与独立 `build/` 互不冲突。
- **边界：** `src/bindings/module.cpp` 严禁 include `src/core/cpu/` 或承载物理逻辑；非 CPU 的 `FieldView` 显式拒绝构造 NumPy 视图（留待未来 CUDA/DLPack 接入）。

### ADR-009: Phase 3 2D 翼型优化环境语义、独立观测与延迟渲染
- **决策：** 首个 RL 环境 `AirfoilOptEnv` 采用 NACA 4 位数参数化（强制厚度下限 `t >= 0.08` 与边界安全边距），默认 `160 × 64` 网格、弦长 `32`、`Re = 100`；默认单步采用温和增量形变 + 保留流场热启动（`reset_flow_on_step=False`），每步 `200` 子步配尾部 `100` 步均值归一化 $C_d/C_l$；观测采用 `Dict({"flow", "params"})` 独立内存数组；`render.py` 对 `matplotlib`/`PIL` 做函数内延迟导入。
- **原因：** 热启动增量形变构成连续序贯 MDP、避免每步冷启动声波冲击并提速 3–4 倍；厚度下限防止 RL 退化成零厚度线段作弊；`Dict` 观测同时适配 CNN 与 MLP 策略且独立所有权杜绝 ReplayBuffer 缓冲覆写；延迟导入确保纯训练/推理进程不背负绘图库开销。
- **边界：** `geometry.py`（含 `cylinder_mask`）与 `render.py`（含 `compute_vorticity`）与具体 RL 任务解耦，便于后续无缝复用至圆柱绕流等第二环境；`env.py` 严禁使用全局 `np.random`，发散时必须返回有限观测与惩罚并置 `terminated=True`。

### ADR-010: Phase 4 双轨 RL 基线、轻量 CNN 提取器与多进程 OpenMP 隔离
- **决策：** `examples/` 提供零重依赖 CEM Demo（`demo_optimize_airfoil.py`）与可选 `[rl]` 依赖的 SB3 PPO 脚本（`train_ppo.py`）；PPO 采用自定义 3 层步长卷积 + `AdaptiveAvgPool2d((2, 4))` 特征提取器（`FlowParamsExtractor`，~32K 参数）拼接归一化参数分支；多进程向量化使用 `SubprocVecEnv(start_method="spawn")` 并强制 `OMP_NUM_THREADS=1`；所有基线统一通过独立冷启动 `1800` 步（尾窗 `600` 步均值）复核真实 `Cd / Cl / Cl/Cd`。
- **原因：** CEM 保证用户装完 `dev` 即可零 PyTorch 体验完整气动优化闭环；自定义 CNN 避免 SB3 将 `4 × 64 × 160` 流场直接 Flatten 进百万级参数 MLP 且对网格分辨率无关；`spawn` + 单线程 OpenMP 避免 Linux `fork()` 死锁与 CPU 线程争抢；冷启动稳态复核排除热启动瞬态偏差。
- **边界：** `torch` 与 `stable-baselines3` 严格隔离在 `[project.optional-dependencies] rl`，不污染核心包与 `dev`；`AirfoilOptEnv` 物理参数边界裁剪在 `float64` 中完成，避免 `np.float32(0.08)` 舍入跌破 `MIN_THICKNESS`。

### ADR-011: Phase 5B 可选 CUDA 2D 后端、Pinned 懒同步与静态 cudart 链接
- **决策：** 保持 `ENABLE_CUDA=OFF` 为默认；`ENABLE_CUDA=ON` 时编译 `src/core/cuda/`（`.cu` 用 `cuda_std_20`、`.cpp` 保持 `cxx_std_23`、静态链接 `CUDA::cudart_static`）并公开 `available_backends()`；GPU 端采用扁平 SoA 双缓冲、融合寄存器宏观场与发散检测的 `stream_and_macro_kernel`、256 线程共享内存 `double` 规约 + `atomicAdd`、每 `64` 步及 `step()` 末尾同步 4B 发散标志；`const noexcept` 宏观场视图通过 `mutable` Pinned Staging Buffer 按需懒同步并返回 `DeviceType::CPU` 的 `FieldView`（`solver.device()` 返回 `DeviceType::CUDA`）。
- **原因：** 静态链接 `cudart_static` 免去 Python 运行时配置 `LD_LIBRARY_PATH`；融合宏观场更新省去一轮完整显存遍历，在 RTX 4070 Ti SUPER 上达到 `4,288.6 MLUPS`（接近理论显存带宽上限）；固定地址 Pinned 懒同步使 `module.cpp`、`AirfoilOptEnv(backend="cuda")` 与 `render.py` 零代码改动即可复现 `~1e-6` 级 CPU/CUDA 数值一致性。
- **边界：** `src/bindings/module.cpp` 仍严禁 include `src/core/cpu/` 或 `src/core/cuda/`；懒同步内部若遇 CUDA API 错误绝不吞错，打印 `stderr`、置位 `diverged_ = true` 并返回 `data = nullptr` 交由上层显式报错。

### ADR-012: Phase 5A 高分辨率卡门涡街抑涡环境（`WakeControlEnv`）与分离板控制
- **决策：** 独立新建 `python/aero_rl/wake_env.py`（不向接近 300 行的 `env.py` 追加代码，零改动 `src/core/` 与 `src/bindings/`）；控制机构选用 3 维下游可调分离板（`gap_ratio ∈ [0.15, 2.50]`、`length_ratio ∈ [0.50, 3.00]`、`angle_deg ∈ [-15°, 15°]`），主圆柱设 `+0.5` 轻微偏心在默认 `320 × 128`（`D = 20`、`Re = 100`）下稳定起振；尾窗受力按 `force_sample_stride = 5` 间隔采样估算系统总 `cd_mean` 与 `cl_rms`，联合奖励 `-(cd_mean + 2.0 * cl_rms)`。
- **原因：** 先导 GPU 实测显示双小圆柱会显著拉高总阻力，而下游分离板能同步实现总减阻（`-13.9%`）与大幅抑振（`Cl_rms -58.0%`）且最优解在参数内部；间隔采样减少 5 倍 GPU 同步次数并覆盖完整涡脱落周期；C++ 动量交换统计系统总受力天然防止 RL 作弊。
- **边界：** `cylinder_splitter_mask` 显式禁止分离板与主圆柱像素重叠及越出外边界安全边距；`WakeControlEnv` 与 `AirfoilOptEnv` 共享统一的独立所有权 `Dict({"flow", "params"})` 观测契约与 `float64` 参数边界裁剪。
