# Interactive Tutorials (`aero-rl`)

Hands-on Jupyter notebooks walking through **aero-rl**'s C++23 / optional CUDA Lattice Boltzmann engine and Gymnasium RL environments.

## Prerequisites

Install the editable pure-CPU package (zero CUDA or PyTorch required) plus Jupyter:

```bash
pip install -e ".[dev]" jupyter
```

If you built `aero-rl` with CUDA (`ENABLE_CUDA=ON`), notebooks automatically select `"cuda"` when available and fall back cleanly to `"cpu"` on laptops.

## Notebooks

| Notebook | Topics Covered | Runtime (CPU / CUDA) |
|---|---|---|
| [`01_quickstart_cfd_rl.ipynb`](01_quickstart_cfd_rl.ipynb) | Raw 2D `ISolver` (Bouzidi + `NSCBC` + VTK export), 2D CST airfoil shape optimization (`AirfoilOptEnv`), and wall-pressure POMDP active flow control (`CylinderAFCEnv`) | ~30–60 s / <5 s |

## Launching Jupyter

```bash
jupyter lab notebooks/
```

For full CLI training scripts, 3D STL wind tunnel demos, and multi-seed benchmarks, see [`../docs/USAGE.md`](../docs/USAGE.md) and [`../docs/SHOWCASE.md`](../docs/SHOWCASE.md).
