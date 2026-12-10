"""aero-rl: Lightweight C++23 / Python 2D LBM CFD environment for Reinforcement Learning."""

from aero_rl._core import (
    BoundaryCondition,
    CollisionModel,
    DeviceFieldView,
    DeviceType,
    ForceResult,
    ISolver,
    SolverConfig,
    available_backends,
    create_solver,
)
from aero_rl.env import AirfoilOptEnv
from aero_rl.geometry import (
    AirfoilParams,
    SplitterParams,
    cylinder_mask,
    cylinder_splitter_mask,
    naca4_mask,
)
from aero_rl.render import compute_vorticity, render_flow_frame, save_gif
from aero_rl.wake_env import WakeControlEnv

__version__ = "0.1.0"

__all__ = [
    "AirfoilOptEnv",
    "AirfoilParams",
    "BoundaryCondition",
    "CollisionModel",
    "DeviceFieldView",
    "DeviceType",
    "ForceResult",
    "ISolver",
    "SolverConfig",
    "SplitterParams",
    "WakeControlEnv",
    "__version__",
    "available_backends",
    "compute_vorticity",
    "create_solver",
    "cylinder_mask",
    "cylinder_splitter_mask",
    "naca4_mask",
    "render_flow_frame",
    "save_gif",
]
