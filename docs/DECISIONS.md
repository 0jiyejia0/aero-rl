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

### ADR-013: Phase 5C-1 零外部依赖 DLPack 导出、Event 跨流同步与 GIL 安全释放
- **决策：** `ISolver` 新增零 D2H 拷贝的原生设备视图 `density_device()` / `velocity_x_device()` / `velocity_y_device()`、`device_id()` 以及接收 `std::uintptr_t` 的 `sync_for_external_stream()`；`src/bindings/dlpack_bridge.hpp` 直接内联标准 DLPack v0 C ABI（零第三方头文件），通过 `DeviceFieldView` 暴露 `__dlpack__` / `__dlpack_device__`；CUDA 端使用预分配 `cudaEvent_t`（`cudaEventDisableTiming`）在非阻塞求解流与外部消费流（`1=legacy`、`2=per-thread`、`>2=cudaStream_t`）间建立纯 GPU 侧依赖；`DLManagedTensor::deleter` 必须先检查 `Py_IsInitialized()` 并获取 `py::gil_scoped_acquire` 再 `Py_DECREF(owner)`。
- **原因：** 以纯 C++ 整型透传流句柄让 `src/bindings/` 继续严守零 `<cuda_runtime_api.h>` 红线；`cudaStreamNonBlocking` 不与默认流隐式同步，显式 Event 等待可在零主机停顿下彻底杜绝 PyTorch 读到未完成显存的竞态；PyTorch ATen 可能在无 GIL 线程或退出阶段销毁 Tensor，GIL 守卫可避免崩溃，同时保留未消费 `"dltensor"` PyCapsule 析构器防泄漏。
- **边界：** 100% 保持既有 `density()` / `velocity_x()` / `velocity_y()` 只读 NumPy 视图不变；`DeviceFieldView` 为零拷贝视图（传 `copy=True` 或跨设备 `dl_device` 抛 `BufferError`，CUDA 下传 `stream=0` 或 `< -1` 按 DLPack 规范抛 `ValueError`），上层若需跨 `step()` 持久快照应显式 `.clone()` 或 `torch.stack()`。

### ADR-014: v0.2a 独立 3D D3Q19 CPU/CUDA 求解器、Hecht-Harting 进出口与分组求和
- **决策：** 遵循 ADR-006，在独立子目录 `src/core/cpu/d3q19/` 与 `src/core/cuda/d3q19/` 实现 D3Q19 求解器（零维度模板）；`SolverConfig::nz = 1` 与 `ForceResult::fz = 0.0` 追加至结构体与 Python 构造参数末尾，`factory.cpp` 按 `nz == 1` (2D) / `nz >= 4` (3D) 透明分派；`ISolver::velocity_z[_device]()` 在 2D 返回空视图零分配并在 Python 绑定层抛 `ValueError`；3D 通道进出口采用 Hecht & Harting (2010) 3D Zou-He 配合半步侧壁（`ChannelFreeSlip` 顺序复合 `kFlipY`/`kFlipZ` 处理 `y/z` 面与 4 条 `y+z` 棱角）；宏观密度与边界求和采用同量级权重分组（面/棱分量先求和再加 $f_0$）并在 CUDA `stream_and_macro_3d` 逐对累加至寄存器（避免 `f_local[19]` 寄存器溢出）。
- **原因：** 独立目录保持 2D 代码路径零侵入且全部文件/函数严格控制在 300/50 行内；Hecht-Harting 精确保持均匀流且无 Ladd 入口阻塞背压速度漂移，单格局部即可融合 GPU 宏量更新；权重分组求和消除 19 项 `float32` 顺序累加的向上 1-ULP 偏置，使静止流达到精确零速度且 CPU/CUDA 四场一致性达 `~1e-6`、圆球 `Re=40` `y/z` 对称误差 `~1e-7`。
- **边界：** `src/bindings/` 仍严禁 include 任何具体后端或 CUDA 头文件，`dlpack_bridge.hpp` 零改动复用 `(nz, ny, nx)` 分支；3D BGK 在 Hecht-Harting 入口下的线性稳定下限约 $\tau \approx 0.545$，低粘流优先使用默认 TRT（$\Lambda = 0.25$，已验证至 $\tau = 0.515$ 仍稳定）。

### ADR-015: v0.2b 3D 有限展长机翼等面积参数化、三正交切片观测与 3D DLPack 双轨接口
- **决策：** 零改动 `src/core/` 与 `src/bindings/`，独立新建 `geometry_3d.py`、`render_3d.py`、`wing3d_env.py`；`Wing3DParams` 控制 4 维 `(m, alpha_deg, twist_deg, taper_ratio)`，采用等面积梢根比参数化（$c_{\text{root}} = \frac{2\bar{c}}{1+\lambda}, c_{\text{tip}} = \lambda c_{\text{root}}$）并返回离散投影面积 `planform_area` 归一化 `cd/cl/cs`；`Wing3DOptEnv` 的 Gym `observation_space` 采用全分辨率三正交切片 `Dict`（`xy_mid` / `xz_mid` / `yz_wake` / `params`，单步 ~221 KB），同时提供延迟导入 `torch` 的 `flow_gpu_tensor()` 经 3D DLPack 零拷贝直出完整 `(4, nz, ny, nx)` GPU Tensor。
- **原因：** 等面积梢根比使 $S_{\text{ref}} = b \cdot \bar{c}$ 与名义 $Re$ 恒定，彻底杜绝 RL 在 `drag` 模式下靠缩小机翼面积作弊，且位级 `z` 对称保证 $C_s \sim 10^{-7}$；三正交切片相比完整 3D 体（4.42 MB/步）缩减 20× 内存占用以适配标准 Gym/ReplayBuffer，同时完整保留展中剖面、俯视梯形平面与下游 YZ 翼尖涡对信息，GPU-native 3D CNN 则可通过 `flow_gpu_tensor()` 零 PCIe 往返直取完整体数据。
- **边界：** `render_3d.py` 严守零整场 3D 拷贝与函数内延迟导入 `matplotlib`，`flow_gpu_tensor()` 严守函数内延迟导入 `torch`（确保 `import aero_rl` 零绘图与深度学习库依赖），`Wing3DOptEnv` 全部物理参数更新在 `float64` 中裁剪并复用 `force_sample_stride` 降低 GPU 同步开销。

### ADR-016: v0.2.0 对称 `d2q9/` / `d3q19/` 核心目录结构与可选 `[viz3d]` PyVista 展示隔离
- **决策：** 将 `src/core/cpu/` 与 `src/core/cuda/` 下的 2D 实现迁入 `d2q9/` 子目录，与 `d3q19/` 平级并列，仅将维度无关的 `src/core/cuda/cuda_utils.hpp` 保留在顶层共享；3D 透视渲染工具 `pyvista>=0.44` 隔离在 `pyproject.toml` 独立可选组 `[project.optional-dependencies] viz3d`，仅在 `examples/render_wing3d_showcase.py` 内延迟导入。
- **原因：** 对称目录结构与 ADR-006（独立实现 2D/3D、拒绝维度模板黑魔法）在源码树上完全一致，新贡献者一眼看清 2D/3D 边界；将体积较大的 VTK/PyVista 栈隔离在 `[viz3d]` 避免污染核心、`dev` 与 `rl` 安装，同时提供 ParaView 级 3D 机翼与翼尖涡展示能力。
- **边界：** 目录整理不改变任何公开头文件与物理算法，`src/bindings/` 仍严格只 `#include "core/solver_interface.hpp"`；`render_wing3d_showcase.py` 使用与 `wing3d_mask()` 一致的解析 NACA 参数曲面叠加 LBM 三维流场，仅服务展示渲染，不影响仿真掩码与气动力计算。

### ADR-017: v0.3a 寄存器级 Smagorinsky LES、有理化 TRT 魔数更新与设备端 Welford 受力聚合
- **决策：** `SolverConfig` 末尾追加 `smagorinsky_cs = 0.0f`，在 2D/3D CPU 与 CUDA 后端以宿主侧分派独立 LES 碰撞核（零改动既有无 LES 核）；寄存器内由相反配对偶非平衡分量求 $\Pi_{\alpha\beta}^{\text{neq}}$（非对角项平方乘 2），以分子有理化 $\Delta\tau = \frac{18\sqrt{2}C_s^2 Q_{\text{neq}}/\rho}{2(\tau_0 + \sqrt{\tau_0^2 + \dots})}$ 计算局部 $\tau_{+,\text{eff}} = \tau_0 + \Delta\tau$ 与 TRT $\tau_{-,\text{eff}} = \frac{\Lambda}{3\nu + \Delta\tau} + 0.5$，3D CUDA 采用两遍扫描避免 `f_local[19]` 寄存器溢出；`ISolver` 新增 `step_and_sample_forces(total_steps, sample_window, sample_stride)` 与 `ForceStats`（均值 + 去均值脉动 RMS + `diverged`），CPU/CUDA 均使用零堆分配 `double` Welford 在线算法，CUDA 端以 1 线程累加核配合 40 B/56 B 固定缓冲消除逐样本主机同步。
- **原因：** 独立核函数保证 `smagorinsky_cs == 0` 路径 PTX/SASS、数值与 MLUPS 100% 零回退；有理化 $\Delta\tau$ 彻底消除低粘性下 `tau_eff - 0.5` 的 `float32` 有效位抵消且在 $Q_{\text{neq}} \to 0$ 时精确衔接层流 TRT；3D 两遍扫描实测仅占 `48` 寄存器与 `0` 字节 local spill（LES 仅增 4.1% 开销）；设备端 Welford 将 WSL2 下 240 样本窗口的主机同步由 480 次压降至 19 次，实现 `2.00×` 实测提速。
- **边界：** `f_0` 必须与 4/9 对非静止速度共用同一局部 $\omega_{+,\text{eff}}$ 以严格保持单格质量守恒；`ForceStats::f*_rms` 统一定义为去均值脉动 RMS $\sqrt{\frac{1}{N}\sum(f_k - \bar{f})^2}$ 并在发散时立即早退返回全零统计与 `diverged = true`；三大 Gymnasium 环境仅替换内部采样循环，不破坏既有构造签名。

### ADR-018: v0.3b 2D+3D 对称 Ladd 动壁面/射流、三路海绵出口与 VRAM D2D 单槽快照
- **决策：** `ISolver` 新增稀疏原子替换接口 `set_wall_velocity_cells` / `clear_wall_velocities` 与单槽不透明快照 `save_snapshot` / `restore_snapshot` / `has_snapshot`（不暴露 `std::vector`）；`SolverConfig` 追加 `sponge_width` / `sponge_strength`。Ladd 反弹与动量交换受力均使用固定 $\rho_0$ 的 $\pm 6w_i\rho_0(\mathbf{c}_i\cdot\mathbf{u}_w)$ 项；CPU/CUDA 在迁移与受力核中以 `template <bool kMovingWall>` 静态裁剪静止路径，在碰撞核中分派原有层流 / 单遍海绵 / LES+海绵三路；壁面速度与快照缓冲均严格懒分配（CUDA 端快照驻留 VRAM 通过 D2D `cudaMemcpyAsync` 恢复）；Python 端 `wall_velocity_bridge.hpp` 按 `ndim` 无歧义兼容 1D 扁平索引与 `(K, 2)/(K, 3)` 坐标数组。
- **原因：** 固定 $\rho_0$ 保证对称吹吸射流严格零净质量流（ZNMF）且动量交换自动包含射流反推力杜绝 RL 作弊；静态 `kMovingWall` 与三路碰撞分派保证未激活时寄存器数（36/30/54/56）与 MLUPS 零回退，且 3D 动壁面核仅占 60 寄存器、0 字节 spill；VRAM D2D 快照实现 `0.05–0.31 ms` 亚毫秒级热启且不含临时 `f_next` 节省近半显存。
- **边界：** `set_obstacle_mask()` 与 `reset()` 均清空活跃动壁面速度但保留快照槽；`save_snapshot()` 拒绝发散状态并连同稀疏活跃壁面速度一并备份，确保无射流预热快照恢复自动清零射流、含动壁面快照恢复后演化位级一致；CUDA 端维护 1 B/格 `h_mask_` 同步校验 `mask[idx] != 0` 与 CPU 行为完全对齐。

### ADR-019: v0.3c 无量纲零拷贝流场探针、镜像离散 ZNMF 合成射流与可复现快照热启
- **决策：** 零改动 `src/core/` 与 `src/bindings/`，新建独立 `probes.py`、`cylinder_afc_env.py` 与内部辅助 `_afc_utils.py`；`ProbeArray` 直接对只读 `(ny, nx)` 视图按 `(ys, xs)` 零整场拷贝索引，将压力脉动按动压 $c_p = \frac{(\rho-\rho_0)/3}{\frac{1}{2}\rho_0 u_{\text{inlet}}^2}$、速度按 $u_{\text{inlet}}$、局部 4 邻域涡量按 $L_{\text{ref}}/u_{\text{inlet}}$ 无量纲化至 $O(1)$；`CylinderAFCEnv` 将圆柱居中于 `cy = 0.5*(ny - 1)`，提取精确垂直镜像的 $\pm 90^\circ$ 表面射流格点对并令底弧速度严格满足 $\mathbf{u}_{\text{bot}} = (-u_{\text{top},x}, +u_{\text{top},y})$，步内经 `ramp_chunks` 线性斜坡平滑更新射流并通过并行方差公式精确合并各分块 `ForceStats`；首次 `reset()` 施加短暂非对称射流脉冲并推进至涡街饱和后缓存基线并 `save_snapshot()`，首轮冷启与后续快照恢复均在同一快照后执行一致的 `phase_steps` 推进。
- **原因：** 精确镜像圆柱 + $\mathbf{u}_{\text{bot}}=(-u_x,+u_y)$ 使每一对上下 Ladd 格链满足 $\mathbf{c}_i\cdot\mathbf{u}_{\text{top}} + \mathbf{c}_{i'}\cdot\mathbf{u}_{\text{bot}} \equiv 0$，保证离散零净质量流（ZNMF）无漂移；`cylinder_wake_probes` 的成对上下探针使零偏置奇对称闭环控制器可直接构造反对称尾迹特征，在零 PyTorch 下 51 s 内实现 `Cd -10.32%`、`Cl_rms -68.02%` 且跨 4 个脱落相位稳健泛化；首轮与后续 `reset()` 统一在快照之后执行 `phase_steps` 确保连续 `reset(seed=s)` 严格位级可复现（通过 Gymnasium `check_env`）。
- **边界：** 动壁面速度上限校验 `max_jet_speed_ratio * u_inlet < 0.45` 严格低于底层 Ladd 0.5 阈值；`obs_mode="full_field"` 与 `ProbeHistoryBuffer` 均返回独立拥有内存副本防底层视图覆写；`render_afc_frame()` 与 `flow_gpu_tensor(device_id=None)` 均严守函数内延迟导入 `matplotlib`/`torch`，保持 `import aero_rl` 零重依赖。

### ADR-020: v0.3d 多算法 AFC 公平评测协议、MLP 设备智能分派与高 $Re$ LES 联调
- **决策：** 在 `examples/` 中新增 `train_afc.py` 与 `benchmark_afc.py`（零改动 `src/` 与 `python/aero_rl/`），对 SB3 `PPO` / `SAC` / `TD3` 统一采用 `128×128` `MlpPolicy`、`history_len=2` 原始无量纲探针输入（不叠加 `VecNormalize`）、`randomize_phase=True` 覆盖完整脱落周期训练，并在独立快照评测环境上以对齐横轴步数记录确定性回调学习曲线、在 4 个等间隔脱落相位（$Re=100$ 取 `0/325/650/975`，$Re=800$ 取 `0/260/520/780`）上以 `deterministic=True` 统计跨种子 mean ± std；`--device auto` 对 PPO 分派 CPU MLP、对 SAC/TD3 分派 CUDA MLP（LBM 求解统一走 CUDA）；TD3 显式配置 `NormalActionNoise(sigma=0.20)`；高雷诺数湍流主动流控选定 `Re=800, smagorinsky_cs=0.14, sponge=(32, 0.5)`（无 LES 在第 1,160 步发散）。
- **原因：** `ProbeArray` 输出天然为 $O(1)$ 无量纲量，省去 `VecNormalize` 运行时统计漂移，确保训练与多相位确定性评测严格一致；实测 397 维小 MLP 下 PPO 在 CPU 上较 GPU 提速 `1.44×` 且消除 SB3 GPU 告警，而每步梯度更新的 SAC/TD3 在 CUDA 上分别提速 `1.53×`/`1.49×`；SB3 TD3 默认无探索噪声易陷入局部静态，显式高斯动作噪声使其 3 种子稳定达到 `-58.0%` 升力抑制；`Re=800, Cs=0.14` 清晰验证了 LES 稳定化与深 RL 主动减阻（`-25.03%`）的端到端协同价值。
- **边界：** 全部 `[rl]` 依赖（`torch`、`stable_baselines3`）仅在 `examples/` 中导入并附带清晰安装提示，核心包 `import aero_rl` 零重依赖；`test_examples.py` 中对应冒烟测试使用 `pytest.importorskip("stable_baselines3")` 并在极小网格 CPU 上验证，确保无 `[rl]` 环境与默认 CI 均顺利通过。

### ADR-021: v0.3.1 3D 四重镜像探针、四嘴离散 3D ZNMF 球冠射流与旋转等变 3D 控涡
- **决策：** 零改动 `src/core/` 与 `src/bindings/`，独立新建 `probes_3d.py`、`_afc_utils_3d.py` 与 `sphere3d_afc_env.py`（版本号同步 `0.3.1`）；`sphere_wake_probes` 以原子四元组 `[(+z,+y,x), (+z,-y,x), (-z,+y,x), (-z,-y,x)]` 输出严格 `y/z` 双向镜像流体探针；`build_znmf_sphere_jets` 仅按 D3Q19 18 邻域提取圆球表面格点，在赤道面 `±y/±z` 四方向取半锥角 `18°` 的互不重叠球冠并构造 $\mathbf{u}_{-y}=(-u_x,+u_y,-u_z)$、$\mathbf{u}_{-z}=(-u_x,-u_y,+u_z)$ 实现精确离散 3D ZNMF；`Sphere3DAFCEnv` 默认 `144×64×64, D=16, Re=500, smagorinsky_cs=0.18, sponge=(24, 0.5)`，采用 `probes`/`slices` 双轨观测、3D DLPack `flow_gpu_tensor()`、先静置 300 步再施三维非对称脉冲的预热流程与 11 位小数气动系数舍入（消除 OpenMP 归约 `~1e-15` 抖动）；`demo_sphere3d_afc.py` 利用四重镜像探针让正交 `y/z` 轴共享 11 维零偏置权重，并以独立 `_sphere3d_viz.py` 实现固定 45° 等轴测 PyVista Q-criterion 3D 对比渲染与 `render_3d` 优雅降级。
- **原因：** 在 3D 偶数网格 `cy=0.5*(ny-1), cz=0.5*(nz-1)` 上，四元组探针同时保持精确 `y` 与 `z` 镜像对称，直接支撑 90° 旋转等变共享权重策略将双轴搜索空间减半并在 3 个相位实现 `|C_perp| -41%–-51%`、`C_perp_rms -49%–-63%` 抑制；D3Q19 仅连 18 邻域（不含 8 顶角），精确 18 邻域表面提取与镜像速度抵消保证同时施加非零 `(a_y, a_z)` 时 3D 周期盒相对质量误差 `< 1e-5`；实测 3D `Re=500` 在 `cs=0/0.14/0.16` 均发散而 `cs=0.18` 稳定在 ~905 MLUPS，且 300 步静置先消散 `t=0` 声波冲击避免初瞬态触发发散。
- **边界：** 球冠半角校验 `<= 44°` 且显式断言四嘴零重叠；峰值射流速度校验 `< 0.45` 严守底层 Ladd 阈值；PyVista 仅在 `examples/_sphere3d_viz.py` 内按需延迟导入，无 PyVista 时自动切换 `render_3d_comparison_frame` 三视图对比动图，核心包 `import aero_rl` 严守零 `matplotlib`/`PIL`/`torch`/`pyvista` 依赖。

### ADR-022: v0.4a 2D/3D 单 Pass 核融合、内联通道边界、Post-Collision 受力采样与持久 OpenMP 阈值策略
- **决策：** 保持 `solver_interface.hpp`、`src/bindings/`、`python/aero_rl/` 及对外 pre-collision `f_curr` + 同步宏观场契约 100% 不变，在 2D/3D CUDA 与 CPU 后端对称实施 **Prologue（碰撞）→ 单 Pass 融合 `Pull-BC-Macro-Collide`（中间步不写回全局 `rho/u`）→ Epilogue（恢复 pre-collision 与全局宏观场）**，并统一处理 `n_steps == 1` 与 `n_steps >= 2`；将 Zou-He (2D) / Hecht-Harting (3D) 内联至 pull 阶段寄存器内（彻底移除每步独立 `channel_inlet_outlet` 核）；CUDA 端在独立 `fused_step.cu` 中以 `<CollisionMode, BoundaryCondition, kMovingWall>` 静态特化，3D 采用显式标量 `f0..f18` + 编译期方向特化 + 32 位坐标（含全融合 3D LES）实现全部核 `0` 字节 local spill；动量交换受力新增 `kFromPostCollision` 模板直接由 $f_i^*(t-1)$ 采样（$\Delta\mathbf{p}=\mathbf{c}_i(2f_i^*-6w_i\rho_0\mathbf{c}_i\cdot\mathbf{u}_w)$），使 `step_and_sample_forces` 在 `stride=1` 下也全程不断开融合；CPU 端使用外层单 `#pragma omp parallel` + 奇偶缓冲（每步 1 次 `omp barrier`）+ 基于 `row_near_solid` 的无分支纯流体 SIMD 内部行，并通过 `choose_omp_threads()` 按 `num_cells/cells_per_thread`、`num_rows/4` 与高核 SMT `2/3` 逻辑核上限自适应控线程（严格服从 `OMP_NUM_THREADS`）；四后端参数与动壁面校验抽离至内部 `src/core/validation.hpp`。
- **原因：** 融合将单步访存压低至 72 B/格 (2D) 与 152 B/格 (3D)（较旧方案降 55%–65%），使中大网格进入 RTX 4070 Ti SUPER 48 MB L2 高速窗口（2D 飙至 **13,843 MLUPS** / 4.1×，3D 飙至 **5,810 MLUPS** / 4.2×，全融合 3D LES 实测 78 寄存器、0 spill 且达 **2,226 MLUPS** / 2.44×）；Prologue 与融合核共用同一内联碰撞/分组求和函数确保 `step(1)×N` 与 `step(N)` 精确等价；CPU 持久 1-barrier 线程组 + SIMD 纯流体行 + SMT 余量上限彻底消除中小网格 28 线程负加速与 OS 抢占卡顿（2D OpenMP 飙至 **523 MLUPS** / 19.9×，3D 达 **163 MLUPS** / 11.2×）。
- **边界：** `src/core/validation.hpp` 严格属于内部核心头、不暴露给 `src/bindings/` 且不被 `.cu` 引入；继续遵循 ADR-006 独立维护 `d2q9/` 与 `d3q19/`；发散早退发生于融合热循环中途时立即置位 `diverged_ = true` 与 `host_fields_dirty_ = true` 退出，后续任何观测/恢复均严格遵循既定发散契约。

### ADR-023: v0.4b 2D 批量并行引擎、共享物理内核、L2 感知批分块与批量 4D DLPack
- **决策：** 新增纯 C++23 NVCC 兼容接口 `src/core/batched_solver_interface.hpp`（`BatchedFieldView` 预留 `nz=1`、`IBatchedSolver`、`create_batched_solver`，对 `nz>1` 明确抛 `std::invalid_argument` 拒绝半成品），并在 `src/bindings/batched_bridge.hpp` 绑定导出、`src/bindings/dlpack_bridge.hpp` 扩至 4 维统一承载 `(ny, nx)` / `(nz, ny, nx)` / `(B, ny, nx)` / `(B, nz, ny, nx)`；物理核心采取双端零分叉共享——CUDA 端将 `pull_dir_2d` / `pull_and_bc_2d` / `apply_*_2d` / `cell_obstacle_force` 提升至 `src/core/cuda/d2q9/device_ops.cuh` 供单实例与 `[B][Q][N]` 批量核直接复用，CPU 端在 `grid.hpp` 抽象非拥有 `CpuGridSlice` 让 `BatchedCpuSolver` 的连续 `[B][N]` 宏观场与每槽独立 `PopArrays2D` 直接复用 `step_fused.cpp` / `forces.cpp`（外层按槽 OpenMP、零步间屏障，单活动槽回退行级 OpenMP）。CUDA 批量推进按 `cudaDevAttrL2CacheSize` 的 `75%` 预算对多步循环（`n_steps >= 4`）自动做平衡批分块（L2-aware batch chunking）；`step_masked` 在奇数步由 Epilogue 顺手拷贝非活动健康槽保护最终缓冲交换；`save_snapshot_from_env` 仅懒分配 `1×` 单槽显存/内存，由单次 Launch `batched_restore_snapshot_masked_kernel` 并行恢复所有掩码槽（含动壁面与清发散标志）。
- **原因：** 单实例与批量共享完全一致的 `__device__` / CPU 内联物理原语彻底消除公式分叉并保证零跨 TU 调用与全部 48 个 CUDA 核 `0` 字节 local spill；L2 感知批分块让 `320×128` 在 `B=32/64`（超 48 MB L2）下仍全程驻留 L2 执行多步融合，将吞吐从 DRAM 瓶颈 `4,053–4,133 MLUPS` 提升至 **`10,251–10,576 MLUPS`**（+148%–161%），同时 `160×64` 在 `B=32` 达 **`17,292 MLUPS`**（`1.69M env steps/s`）；`1×` 共享快照在 `B=64` 仅占单环境显存且 `restore_snapshot_masked(10%)` 仅 `0.177 ms`，配合批量 DLPack `0.370 ms`（`22.5×` 加速）为 `v0.4c` 全显存向量化 RL 扫清所有瓶颈。
- **边界：** `src/bindings/` 严守仅包含 `solver_interface.hpp` 与 `batched_solver_interface.hpp`（零后端与 CUDA 头文件）；`BatchedCudaSolver` 维护宿主 `[B][N]` 掩码镜像以同步零 GPU 同步校验稀疏动壁面，并仅在连续调用索引集合一致时跳过清零直写；单槽发散仅标记 `d_diverged[b] = 1` 并跳过该槽，严禁干扰其余健康槽的演化与受力采样。

### ADR-024: v0.4c (`v0.4.0`) GPU-Native 向量化 AFC、排序差分错峰相位与无偏截断全显存 Batched PPO
- **决策：** 零改动 `src/core/` 与 `src/bindings/` 源码（版本号同步 `0.4.0`），新增 `VectorizedCylinderAFCEnv`（继承 `gymnasium.vector.VectorEnv`，`SAME_STEP` 自动重置）与抽离至 `_afc_utils.py` 的 `BatchedProbeObserver`；冷启预热仅通过 `step_masked([1, 0, ...])` 推进 0 号槽位并在基线窗内按 `stride` 读取 `compute_forces()[0]` 做单遍 Welford 统计后 `save_snapshot_from_env(0)`；随机相位采用排序差分 `step_masked(active, p_k - p_{k-1})` 错峰展开（并在 `randomize_phase=True` 的自动重置时仅对 `done` 子集错峰，防多回合后全槽退化为同步 `phase=0`）；GPU 路径（`probe_obs_gpu`/`reset_gpu`/`step_gpu`）延迟导入 `torch`、直接对 `torch.from_dlpack(density_device() / velocity_*_device())` 做 `(B, M)` 稀疏探针索引（连 30 MB 临时堆叠都不分配）并维护常驻显存 `_hist_gpu`；在 `SAME_STEP` 自动重置前将重置前末帧写入 `info["final_obs"]` / `info["final_obs_gpu"]`；新增纯 PyTorch 零 SB3 依赖的 CleanRL 风格 `examples/train_afc_batched.py`（默认 `B=16, T=40`, `128×128` Tanh MLP，GAE 对 `truncated & ~terminated` 严格使用 `V(final_obs_gpu)` 引导，训练计时剔除周期评测）及多算法对比脚本 `examples/benchmark_afc_batched.py`。
- **原因：** 1× 0 号槽冷启在保持与 `CylinderAFCEnv` 逐项一致的同时省去 $(B-1)\times$ 冷启算力；排序差分错峰在 $\le \text{max\_phase\_steps}$ 总步数内即可覆盖完整涡街周期；直接稀疏索引批量 DLPack 消除整场 PCIe 往返与临时大张量分配，使 `B=16` 端到端 RL 训练在 RTX 4070 Ti SUPER 上达到 **1,100 env steps/s**（$Re=100$，**7.1×** vs `v0.3d` SB3 PPO / **4.85×** vs `v0.4` 单环境 SB3 PPO，3 种子 `23.3 s` 即取得 `+10.58` 回报与 `-10.19%` 减阻）与 **1,184 env steps/s**（$Re=800$ LES，`27.0 s` 较 `v0.3d` SAC `197.3 s` 墙壁时间提速 **7.3×**，4 相位减阻 `-26.26%`、抑升 `-24.05%`）；`final_obs_gpu` 彻底消除 `SAME_STEP` 自动重置带来的价值引导偏差。
- **边界：** 核心包 `import aero_rl` 继续严守零 `torch` / `stable_baselines3` / `matplotlib` / `PIL` / `pyvista` 强依赖；`train_afc_batched.py` 仅依赖 `torch`（零 SB3），而 `benchmark_afc_batched.py` 中单环境对照分支仅按需延迟导入 `stable_baselines3`；`VectorizedCylinderAFCEnv` 与 `CylinderAFCEnv` 共享 `_validate_afc_args`、`build_znmf_cylinder_jets` 与 `merge_force_stats`，杜绝双份物理与奖励公式分叉。

### ADR-025: v0.5a 6-DoF 半步力臂与多部件 `uint8` 掩码、`ChannelMovingGround` 及局域 3 阶 `RR` 碰撞核
- **决策：** 保持既有 `ForceResult`、`ForceStats`、`compute_forces()` 与 `step_and_sample_forces()` 100% 不变，推进四项核心扩展：① 全后端（2D/3D CPU & CUDA 单实例 + 2D 批量）`set_obstacle_mask` / `apply_mask_kernel` / `h_mask_` 原样保留 `uint8_t` 标签（`0` = 流体，`1..255` = 固体部件 ID），流固判断保持 `mask[idx] != 0` 且仅在流固相变或新固体格时重置平衡态，并在掩码更新与 `restore_snapshot()` 时同步维护 `present_body_ids_`；`ISolver` 新增 `WrenchResult`、`BodyWrenchResult`、`compute_wrench(ref_x, ref_y, ref_z=0.0)` 与 `compute_body_wrenches(...)`（仅按非零 ID 升序返回活跃部件），以半步壁面中点 $\mathbf{x}_w = \mathbf{x}_f + 0.5\mathbf{c}_i$、右手定则 $\Delta\mathbf{M} = (\mathbf{x}_w - \mathbf{x}_{\text{ref}}) \times \Delta\mathbf{F}$ 全程 `double` 归约（含 Ladd 动壁面项），CUDA 端懒分配 48 B / 12 KB 设备与宿主缓冲，并在分体受力核中采用线程主 ID 聚合并发 + `__ballot_sync` 跳过非表面 Warp + `__all_sync`/`__shfl_down_sync` 同部件 32× Warp 规约后 `atomicAdd` 写入 L2 常驻表。② `BoundaryCondition` 末尾追加 `ChannelMovingGround`：西 Zou-He/Hecht-Harting 速度入口 `(u_inlet, 0[, 0])`、东恒压出口 `rho = rho0`、顶面及 3D 侧面半步自由滑移、底面 `y = 0`（`sy < 0`）执行以 `u_ground = (u_inlet, 0[, 0])` 运动的 Ladd 动壁面反弹（3D 底棱角 `sy < 0 && (sz < 0 || sz >= nz)` 因 D3Q19 对应方向 $c_{ix} \equiv 0$ 自动兼顾侧面滑移与底面反弹，零额外分支），编译期特化接入 2D/3D 单实例与 2D 批量 `pull_dir`。③ `CollisionModel` 末尾追加局域 3 阶递归正则化核 `RR`（`CollisionMode::RR`，在 Prologue 与单 Pass 融合热核间共享内联标量函数），复用对称配对求 $\Pi_{\alpha\beta}^{\text{neq}}$ 并自然叠加 Smagorinsky LES 有理化 $\Delta\tau_{\text{les}}$ 与东海绵层 $\Delta\tau_{\text{sponge}}$；2D 采用正交 3 阶 Hermite $(xxy, xyy)$，3D D3Q19 采用 Coreixas et al. (2017) 2×2 Gram 矩阵求逆正交化对偶基底（轴面 $\mp\frac{1}{2}(b_{\alpha\beta\beta}+b_{\alpha\gamma\gamma})$，棱边 $\pm\frac{1}{4}(b_{\alpha\beta\beta}\pm b_{\alpha\alpha\beta})$），逐对直接重构写回 `f_dst` 保持单 Pass 融合与 0 字节 local spill。④ 在 `README.md` 明确记录“2D 批量、3D 单实例”的单卡 SM/带宽权衡。
- **原因：** 半步壁面中点 $\mathbf{x}_w = \mathbf{x}_f + 0.5\mathbf{c}_i$ 是半步反弹几何界面的精确作用点，确保居中对称圆柱/圆球力矩 `< 1e-6`、参考点平移恒等式 `< 1e-10` 且在旋转圆柱下严格满足离散角冲量-动量定理（6 位有效数字吻合）；3D D3Q19 缺少体对角速度导致原始 $\mathcal{H}_{xxy}^{(3)}$ 与 $\mathcal{H}_{yzz}^{(3)}$ 非正交（内积 $-\frac{1}{27}$），正交化对偶基底在保持 3 阶矩精确恢复与平面流严格退化至 D2Q9 的同时将棱边算术减半，使全部 193 个 CUDA 核维持 **0 字节 local spill** 且 3D `RR` 仅占 `56–64` 寄存器（低于 3D `LES` 的 `70–78` 寄存器），在 RTX 4070 Ti SUPER 3D `128×64×64` 实测 `RR + MovingGround + LES` 达 **`2,071.2 MLUPS`**（与 `TRT` `2,025.4 MLUPS` 齐平），并成功稳定 3D `Re=500, Cs=0.08` 圆球（`BGK`/`TRT` 均发散）。
- **边界：** `ChannelMovingGround` 不改变其他 4 种边界的编译期实例，已有 TRT/BGK 核与吞吐零回退；`compute_body_wrenches` 在 `step_count == 0` 或无障碍物掩码时按约定返回活跃 ID 全零力矩或空列表，并在发散时遵循既有全零早退契约；3D `IBatchedSolver` 继续保留 `nz` 字段与 4D DLPack 扩展位但不做无效单卡 3D 批量实现。

### ADR-026: v0.5b 零依赖 STL 扫描线体素化、标准 VTK `.vti`/`.vtp` 导出与开放地面表压/双步力矩修正
- **决策：** 零改动 `src/core/` 与 `src/bindings/`、零新增核心依赖（仅 Python 标准库 + NumPy），在 `python/aero_rl/` 新增 `_mesh_core.py` + `mesh_3d.py`（STL 读写、`TriangleMesh`、`TunnelPlacement`、向量化体素化与表面 $C_p$ 采样）和 `io_vtk.py`（Base64 Little-Endian `UInt32` VTK XML `.vti`/`.vtp` 与 `export_solver_vti`）。STL 解析严格优先以 `len(data) >= 84 && 84 + 50 * n_tris == len(data)` 判别 Binary STL（绝不依赖 `startswith(b"solid")`）；`projected_area(axis)` 采用零循环 2D 扫描线区间并集光栅化；`voxelize_mesh` / `voxelize_assembly` 采用 $O(n_z)$ `z`-切片扫描线 `+x` 射线奇偶求交，施加 `+eps_y` 与绕 `cz = 0.5*(nz - 1)` 镜像对称的 `±eps_z` 亚格微扰，以画家顺序合成多部件 `uint8` 掩码并按 `allow_ground_touch` 校验 5 面/6 面边距；`sample_surface_cp` 沿外法向偏置并仅在流体格（`mask == 0`）上做三线性加权插值（必要时沿法向外推防零权 `NaN`）。在 `examples/demo_ahmed_body.py`（配合 `_ahmed_mesh.py` 与 `_ahmed_viz.py`）中，对接触移动地面 `y = 0` 的开放几何通过 1 步静流（`u_inlet = 0`）精确扣除环境静压偏置 $-\frac{1}{3}\rho_0 N_{\text{contact}}\hat{\mathbf{y}}$（及其力矩），并以 Ladd (1994) 奇偶双步配对采样 $\frac{1}{2}(\mathbf{W}(t)+\mathbf{W}(t+1))$ 在 2 个完整纵波声学周期上平均。
- **原因：** 按字节长度判别 Binary STL 彻底兼容含 `"solid "` 头字符的第三方 CAD 导出文件；2D 扫描线区间并集避免了非凸多部件（如 Ahmed Body 前后支腿沿 `+x` 互相遮挡）的面积重复计数；镜像对称 `z`-切片扫描线在 `256×88×104` 上仅需 ~20 ms 且保证对称 CAD 掩码位级 `z` 镜像对称；开放底面接触 `y = 0` 缺失环境大气静压反力会使表压升力产生 $O(1/Ma^2)$ 偏移，而低粘半步反弹存在 `(-1)^t` 奇偶振荡，引入静流基线扣除与 Ladd 双步配对采样后获得稳定准确的 6-DoF 表压系数与 `Body 91.7% / Stilts 8.3%` 分体拆解；`io_vtk.py` 直接对接 ParaView 与 `pyvista.read()`（误差 `< 1e-6`）且保持 `import aero_rl` 零重依赖。
- **边界：** `pyvista`、`matplotlib`、`PIL` 均严格隔离在 `examples/` 与测试按需延迟导入；`outputs/` 临时生成的 STL/VTK 文件仅用于运行与校验，不提交入库；所有新增核心模块（`_mesh_core.py` 295 行、`mesh_3d.py` 339 行、`io_vtk.py` 316 行）与示例辅助模块（`_ahmed_mesh.py`、`_ahmed_viz.py`）均保持清晰模块化与 ≤ 400 行软上限。
