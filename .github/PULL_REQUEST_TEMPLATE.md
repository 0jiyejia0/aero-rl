## Summary

Briefly describe what this PR changes and why.

## Type of Change

- [ ] Bug fix
- [ ] New feature (C++ core / CUDA / Python env / example)
- [ ] Performance improvement
- [ ] Documentation / packaging / CI

## Verification

Check all that were run locally (note N/A if untouched):

- [ ] `cmake -B build -DENABLE_CUDA=OFF && cmake --build build && ctest --test-dir build --output-on-failure`
- [ ] `ruff check python/ tests/ examples/`
- [ ] `pytest tests/python/`
- [ ] CUDA build & CPU/CUDA parity tests (`-DENABLE_CUDA=ON`)
- [ ] Verified `import aero_rl` introduces no heavy dependencies (`torch`, `matplotlib`, `pyvista`, etc.)

## Notes for Reviewers

Include any benchmark deltas, trade-offs, or follow-up items.
