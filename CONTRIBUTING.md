# Contributing to aero-rl

Thank you for your interest in contributing to **aero-rl**! This guide summarizes the development setup, architectural boundaries, and verification checklist used across the repository.

## Development Setup

### Default Pure-CPU Editable Install

Default builds require **no CUDA Toolkit or NVIDIA GPU**:

```bash
conda create -y -n aero-rl python=3.12 pip
conda activate aero-rl
pip install -e ".[dev]"
```

Optional extras for deep RL training (`[rl]`) and 3D PyVista rendering (`[viz3d]`):

```bash
pip install -e ".[rl]"
pip install -e ".[viz3d]"
```

### Optional CUDA Build

```bash
rm -rf _skbuild
pip install --no-build-isolation -e ".[dev]" \
  -Ccmake.define.ENABLE_CUDA=ON \
  -Ccmake.define.CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```

See [`docs/USAGE.md`](docs/USAGE.md) for standalone CMake options and CLI examples.

## Architecture Boundaries

Please keep the strict layer separation intact:

1. **`src/core/` (Pure C++23 Core):**
   - Zero Python or external third-party library dependencies (OpenMP and optional CUDA behind `ENABLE_CUDA` are allowed).
   - Keep `solver_interface.hpp` and `batched_solver_interface.hpp` minimal, backend-agnostic, and NVCC-compatible.
   - No heap allocation inside `step()`, no global mutable state, and release-safe numerical checks (`is_diverged()`).
2. **`src/bindings/` (Thin pybind11 Glue):**
   - Depend **only** on public core headers (`solver_interface.hpp`, `batched_solver_interface.hpp`); never include backend-specific CPU/CUDA headers directly.
   - Keep physics logic out of bindings.
3. **`python/aero_rl/` (Gymnasium Environments, Geometry & Rendering):**
   - Preserve strict lazy imports: `import aero_rl` must only import `numpy` and `gymnasium` (never `torch`, `matplotlib`, `PIL`, `pyvista`, or `stable_baselines3`).
   - All Gymnasium environments must accept `backend: str = "cpu"`, use `self.np_random` (seeded via `super().reset(seed=seed)`), return owned observation arrays, and pass `gymnasium.utils.env_checker.check_env`.
   - Use C-contiguous row-major layouts matching C++: `(ny, nx)` in 2D and `(nz, ny, nx)` in 3D.

## Code Style & Readability

- **Python:** Python 3.11+ type hints (`float | None`, `NDArray[np.float32]`), line length `<= 100`, compliant with `ruff` rules in `pyproject.toml`.
- **C++ / CUDA:** Compile cleanly with `-Wall -Wextra -Wpedantic` (or `/W4` on MSVC). Keep default `ENABLE_CUDA=OFF` and `ENABLE_OPENMP=OFF` builds warning-free.
- **Clarity First:** Favor straightforward, readable implementations and brief comments explaining non-obvious LBM formulas, boundary conditions, or memory-lifetime interop.

## Self-Verification Before Opening a PR

Run the applicable checks locally before submitting:

```bash
# 1. Pure C++23 CPU build & CTest suite
cmake -B build -DENABLE_CUDA=OFF
cmake --build build && ctest --test-dir build --output-on-failure

# 2. Optional CUDA build & parity tests (if touching src/core/cuda/ or solver interfaces)
cmake -B build-cuda -DENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-cuda && ctest --test-dir build-cuda --output-on-failure

# 3. Python lint & test suite
ruff check python/ tests/ examples/
pytest tests/python/
```

## Commit Messages & Pull Requests

- Use clear, scoped Conventional Commits where practical (e.g., `feat(core): ...`, `fix(env): ...`, `perf(cuda): ...`, `docs: ...`).
- Keep PRs focused on a single feature, bug fix, or documentation update, and fill out the pull request checklist.
- For major architectural or algorithmic trade-offs, consider adding a concise entry to [`docs/DECISIONS.md`](docs/DECISIONS.md).
