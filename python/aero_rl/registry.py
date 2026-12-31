"""Gymnasium environment registration for aero-rl (`gym.make("AeroRL/...")`).

Registered automatically on ``import aero_rl`` and via the ``gymnasium.envs`` package entry point
so users can instantiate environments directly with ``gymnasium.make("AeroRL/AirfoilOpt-v0")`` or
``gymnasium.make_vec("AeroRL/CylinderAFC-v0", vectorization_mode="vector_entry_point")``
without importing any heavy optional dependencies.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from aero_rl._core import OutletModel

# Ordered specification table for all registered AeroRL environment IDs.
# `max_episode_steps` is intentionally left as None because every aero-rl environment
# manages its own configurable `max_steps` horizon internally (avoiding TimeLimit conflicts).
_ENV_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "AeroRL/AirfoilOpt-v0",
        "entry_point": "aero_rl.env:AirfoilOptEnv",
    },
    {
        "id": "AeroRL/AirfoilOptCST-v0",
        "entry_point": "aero_rl.env:AirfoilOptEnv",
        "kwargs": {
            "param_mode": "cst",
            "use_curved_boundary": True,
            "outlet": OutletModel.NSCBC,
        },
    },
    {
        "id": "AeroRL/WakeControl-v0",
        "entry_point": "aero_rl.wake_env:WakeControlEnv",
    },
    {
        "id": "AeroRL/CylinderAFC-v0",
        "entry_point": "aero_rl.cylinder_afc_env:CylinderAFCEnv",
        "vector_entry_point": "aero_rl.vec_cylinder_afc_env:VectorizedCylinderAFCEnv",
    },
    {
        "id": "AeroRL/CylinderAFCSurface-v0",
        "entry_point": "aero_rl.cylinder_afc_env:CylinderAFCEnv",
        "vector_entry_point": "aero_rl.vec_cylinder_afc_env:VectorizedCylinderAFCEnv",
        "kwargs": {
            "probe_layout": "surface",
            "history_len": 1,
        },
    },
    {
        "id": "AeroRL/AirfoilStallAFC-v0",
        "entry_point": "aero_rl.airfoil_stall_afc_env:AirfoilStallAFCEnv",
        "vector_entry_point": "aero_rl.vec_airfoil_stall_afc_env:VectorizedAirfoilStallAFCEnv",
    },
    {
        "id": "AeroRL/AirfoilStallAFCSurface-v0",
        "entry_point": "aero_rl.airfoil_stall_afc_env:AirfoilStallAFCEnv",
        "vector_entry_point": "aero_rl.vec_airfoil_stall_afc_env:VectorizedAirfoilStallAFCEnv",
        "kwargs": {
            "probe_layout": "surface",
            "history_len": 1,
        },
    },
    {
        "id": "AeroRL/Wing3DOpt-v0",
        "entry_point": "aero_rl.wing3d_env:Wing3DOptEnv",
    },
    {
        "id": "AeroRL/Sphere3DAFC-v0",
        "entry_point": "aero_rl.sphere3d_afc_env:Sphere3DAFCEnv",
    },
    {
        "id": "AeroRL/STLShapeOpt-v0",
        "entry_point": "aero_rl.stl_opt_env:STLShapeOptEnv",
    },
)

REGISTERED_ENV_IDS: tuple[str, ...] = tuple(spec["id"] for spec in _ENV_SPECS)


def register_envs() -> tuple[str, ...]:
    """Idempotently register all aero-rl environments with Gymnasium."""
    for spec in _ENV_SPECS:
        env_id = spec["id"]
        if env_id in gym.registry:
            continue
        reg_kwargs: dict[str, Any] = {
            "id": env_id,
            "entry_point": spec["entry_point"],
        }
        if "vector_entry_point" in spec:
            reg_kwargs["vector_entry_point"] = spec["vector_entry_point"]
        if "kwargs" in spec:
            reg_kwargs["kwargs"] = dict(spec["kwargs"])
        gym.register(**reg_kwargs)
    return REGISTERED_ENV_IDS


def list_registered_envs() -> tuple[str, ...]:
    """Ensure registration has run and return all AeroRL Gymnasium environment IDs."""
    register_envs()
    return REGISTERED_ENV_IDS


__all__ = [
    "REGISTERED_ENV_IDS",
    "list_registered_envs",
    "register_envs",
]
