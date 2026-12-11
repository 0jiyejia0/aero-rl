# Project: aero-rl (Lightweight C++23 / Python CFD-RL Environment)

## Architecture Boundaries (STRICT)
1. `src/core/` MUST be pure C++23 with zero Python or external third-party library dependencies (compiler-builtin OpenMP and optional CUDA behind CMake flags are allowed).
   - `src/core/solver_interface.hpp`: Abstract `ISolver` interface, `FieldView` struct, and `create_solver(backend, config)` declaration (keep header NVCC-compatible).
   - `src/core/factory.cpp`: `create_solver(backend, config)` implementation dispatching to compiled backends.
   - `src/core/cpu/`: Default pure C++23 CPU backend implementation.
2. `src/bindings/` MUST ONLY depend on `solver_interface.hpp`. NEVER directly include headers from `src/core/cpu/` or future backend subdirectories. No physics logic here.
3. `python/aero_rl/` handles Gymnasium API, reward shaping, geometry-to-mask conversion, and rendering.

## Backend & Anti-Overengineering Policy
- Default build MUST compile with `ENABLE_CUDA=OFF` and require zero CUDA Toolkit / GPU drivers.
- During the CPU MVP phase, DO NOT create empty `.cu` stubs, custom GPU allocators, or premature CUDA abstractions. Keep `ISolver` minimal.

## Code Quality, Readability & Size Limits
- **Pragmatic Size Guidelines (Soft Limits):** Aim for ≤ 400 lines per file and ≤ 60 lines per function for general code; split cleanly by responsibility when a module or function grows unwieldy. Straightforward, linear physics/math expansions and fused CUDA kernels (e.g., D3Q19/D3Q27, Zou-He/Hecht-Harting, MRT, fused GPU kernels) may extend up to ~500 lines per file and ~80–100 lines per function when splitting would hurt clarity or performance.
- **Never Sacrifice Clarity or Kernel Fusion for Line Counts:** Do NOT cram multiple statements/arguments onto one line, remove helpful blank lines or comments, split a fused `__global__` GPU kernel into extra launches, or split hot `__device__` helpers across `.cu` translation units merely to stay under a line limit.
- **Report Size-Rule Friction:** Whenever a size limit causes cramped formatting or awkward/unnecessary splitting during implementation, explicitly report the specific file/function and trade-off to the user in the final summary so the user can decide whether to adjust the rule.
- **Readability First (No Unexplained Magic):** Prefer standard, straightforward idioms that are easy for humans to read and review. Avoid unnecessary "black magic" (obscure template metaprogramming, cryptic bit hacks, dense nested one-liners, hidden side effects). Whenever a non-obvious optimization, low-level interop trick (e.g., pybind11 buffer lifetime / `py::capsule`), or physical/math formula is required, add a concise inline comment explaining *why* it is needed and *how* it works.
- No global mutable state. All solver state lives inside explicit instances (must be safe for parallel vectorized environments).
- Never silently swallow errors or NaNs. `ISolver` must expose `bool is_diverged() const`.

## Self-Verification (Run before finishing ANY task)
- C++ build & test: `cmake --build build && ctest --test-dir build --output-on-failure`
- Python lint & test: `ruff check python/ tests/ && pytest tests/python/`
