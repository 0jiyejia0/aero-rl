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
- Max 300 lines per file; max 50 lines per function. Split by responsibility if exceeded.
- **Readability First (No Unexplained Magic):** Prefer standard, straightforward idioms that are easy for humans to read and review. Avoid unnecessary "black magic" (obscure template metaprogramming, cryptic bit hacks, dense nested one-liners, hidden side effects). Whenever a non-obvious optimization, low-level interop trick (e.g., pybind11 buffer lifetime / `py::capsule`), or physical/math formula is required, add a concise inline comment explaining *why* it is needed and *how* it works.
- No global mutable state. All solver state lives inside explicit instances (must be safe for parallel vectorized environments).
- Never silently swallow errors or NaNs. `ISolver` must expose `bool is_diverged() const`.

## Self-Verification (Run before finishing ANY task)
- C++ build & test: `cmake --build build && ctest --test-dir build --output-on-failure`
- Python lint & test: `ruff check python/ tests/ && pytest tests/python/`
