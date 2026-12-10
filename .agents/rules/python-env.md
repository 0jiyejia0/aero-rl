---
trigger: glob
globs: "python/**, tests/python/**"
---

# Python & Gymnasium Guidelines

- **Backend Parameter:** Environment constructors must accept `backend: str = "cpu"` and forward it to the C++ solver factory, raising a clear `ValueError` for unavailable backends.
- **Standard Compliance & Reproducibility:** All environments must pass `gymnasium.utils.env_checker.check_env`. Always use `self.np_random` (seeded via `super().reset(seed=seed)`) — NEVER rely on global `np.random` state.
- **Coordinate Convention & Decoupling:** Use shape `(ny, nx)` (axis 0 = `y`, axis 1 = `x`, matching C++ row-major layout; future 3D: `(nz, ny, nx)`). Keep `geometry.py` (RL action -> `uint8` obstacle mask) decoupled from `env.py` (solver stepping, reward, observation).
- **Zero-Copy Views vs. Owned Observations:** Read C++ macroscopic fields (`density`, `velocity_x`, `velocity_y`) through read-only zero-copy NumPy views and avoid unnecessary `.copy()` in intermediate calculations (reward, rendering, derived fields). However, any `observation` array returned by `reset()` / `step()` to external RL callers MUST own its memory so subsequent `solver.step()` calls never overwrite stored observations in-place.
- **Derived Diagnostics:** Compute derived 2D fields such as vorticity (`du_y/dx - du_x/dy`) in Python using clean vectorized NumPy on top of the zero-copy velocity views.
- **Typing, Style & Readability:** Use Python 3.11+ type hints (`float | None`, `NDArray[np.float32]`) and keep formatting compliant with `ruff`. Write clear, standard vectorized NumPy; avoid cryptic one-liners or dynamic metaprogramming, and briefly comment non-obvious geometry or reward-shaping formulas.
