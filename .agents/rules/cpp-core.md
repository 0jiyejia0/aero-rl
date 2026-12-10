---
trigger: glob
globs: "src/core/**, tests/cpp/**"
---

# C++23 LBM Core Guidelines

- **Backend-Agnostic Interface:** `ISolver` must NOT expose `std::vector` or host-only containers in its public methods. Expose minimal macroscopic fields (`density()`, `velocity_x()`, `velocity_y()`) via a lightweight `FieldView` struct (`const Scalar* data`, `nx`, `ny`, `nz = 1`, `DeviceType device`) so CPU NumPy views, future 3D grids, and future GPU DLPack exports share the same contract. Accept obstacle masks as flat read-only byte buffers (`uint8_t`). Leave derived diagnostics like vorticity to Python unless profiling proves otherwise.
- **Coordinate & Memory Layout:** Use C-contiguous row-major indexing (`y * nx + x` in 2D; `(z * ny + y) * nx + x` in 3D) to match NumPy `(ny, nx)` / `(nz, ny, nx)`. Use Structure of Arrays (SoA) for D2Q9 populations (`f[9][nx * ny]`) to maximize CPU SIMD auto-vectorization and future GPU coalesced memory access.
- **Unified Scalar Precision:** Define `using Scalar = float;` in `src/core/solver_interface.hpp` and use `Scalar` consistently for field storage and hot-loop physics math (no hardcoded `double` mixed into hot loops). `double` is allowed for global scalar reductions (e.g., total mass, momentum-exchange force sums, `Cd`/`Cl`) to avoid summation drift.
- **Zero Allocation in Hot Loop:** `step()` MUST NOT allocate heap memory. Pre-allocate double buffers (`f_curr`, `f_next`) during initialization or `reset()`.
- **Numerical Safety (Release-Safe):** Guard against division by zero and validate `std::isfinite` (and `rho > 0`) on macroscopic fields/forces in Release builds as well, updating `diverged_` inside `step()` / force computation (never rely solely on debug `assert`).
- **Clean, Readable C++23:** Keep public interfaces minimal in `.hpp` and move heavy loops into `.cpp`. Do NOT merge 2D and future 3D solvers into complex `template<int Dim, int Q>` metaprogramming — prefer explicit, easy-to-read implementations. Briefly comment non-obvious LBM formulas (equilibrium, BGK/TRT relaxation, Zou-He BCs, momentum exchange) and any low-level optimizations.
