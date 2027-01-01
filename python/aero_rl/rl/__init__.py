"""GPU-Native RL (lazy PyTorch, zero SB3) & pure-NumPy ERA/OKID-LQG control subpackage.

Pure-NumPy linear system identification and LQG control (``ERALQGController``,
``solve_dare_numpy``, ``fit_okid_era``, etc.) import with zero PyTorch or SciPy dependencies.
PyTorch GPU-Native RL components are imported lazily on first attribute access and raise an
actionable ``ImportError`` with installation instructions if PyTorch is not installed.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from aero_rl.rl.era_lqg import (
    ERALQGController,
    ERAModel,
    build_lqg_from_model,
    collect_sysid_trajectory,
    dare_residual,
    fit_okid_era,
    generate_prbs_excitation,
    identify_and_tune_era_lqg,
    solve_dare_numpy,
)

if TYPE_CHECKING:
    from aero_rl.rl.distributions import (
        ReflectionOp,
        RunningReturnNormalizer,
        ScaledBeta,
        TanhNormal,
        build_cylinder_reflection_op,
        build_sphere3d_y_reflection_op,
    )
    from aero_rl.rl.models import AsymmetricActorCriticGRU, AsymmetricActorCriticMLP
    from aero_rl.rl.ppo_v2 import PPOv2Config, train_ppo_v2
    from aero_rl.rl.replay_buffer import VRAMReplayBuffer, resolve_real_next
    from aero_rl.rl.sac_batched import (
        BatchedSACAgent,
        SACConfig,
        SquashedGaussianActor,
        TwinQCritic,
        train_sac_batched,
    )

_TORCH_EXPORTS: dict[str, tuple[str, str]] = {
    "AsymmetricActorCriticGRU": ("models", "AsymmetricActorCriticGRU"),
    "AsymmetricActorCriticMLP": ("models", "AsymmetricActorCriticMLP"),
    "BatchedSACAgent": ("sac_batched", "BatchedSACAgent"),
    "PPOv2Config": ("ppo_v2", "PPOv2Config"),
    "ReflectionOp": ("distributions", "ReflectionOp"),
    "RunningReturnNormalizer": ("distributions", "RunningReturnNormalizer"),
    "SACConfig": ("sac_batched", "SACConfig"),
    "ScaledBeta": ("distributions", "ScaledBeta"),
    "SquashedGaussianActor": ("sac_batched", "SquashedGaussianActor"),
    "TanhNormal": ("distributions", "TanhNormal"),
    "TwinQCritic": ("sac_batched", "TwinQCritic"),
    "VRAMReplayBuffer": ("replay_buffer", "VRAMReplayBuffer"),
    "build_cylinder_reflection_op": ("distributions", "build_cylinder_reflection_op"),
    "build_sphere3d_y_reflection_op": ("distributions", "build_sphere3d_y_reflection_op"),
    "resolve_real_next": ("replay_buffer", "resolve_real_next"),
    "train_ppo_v2": ("ppo_v2", "train_ppo_v2"),
    "train_sac_batched": ("sac_batched", "train_sac_batched"),
}

__all__ = [
    "AsymmetricActorCriticGRU",
    "AsymmetricActorCriticMLP",
    "BatchedSACAgent",
    "ERALQGController",
    "ERAModel",
    "PPOv2Config",
    "ReflectionOp",
    "RunningReturnNormalizer",
    "SACConfig",
    "ScaledBeta",
    "SquashedGaussianActor",
    "TanhNormal",
    "TwinQCritic",
    "VRAMReplayBuffer",
    "build_cylinder_reflection_op",
    "build_lqg_from_model",
    "build_sphere3d_y_reflection_op",
    "collect_sysid_trajectory",
    "dare_residual",
    "fit_okid_era",
    "generate_prbs_excitation",
    "identify_and_tune_era_lqg",
    "resolve_real_next",
    "solve_dare_numpy",
    "train_ppo_v2",
    "train_sac_batched",
]


def __getattr__(name: str) -> Any:
    spec = _TORCH_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    try:
        mod = importlib.import_module(f"aero_rl.rl.{mod_name}")
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing == "torch" or missing.startswith("torch."):
            raise ImportError(
                f"aero_rl.rl.{name} requires PyTorch, which is not installed. "
                'Install optional RL dependencies with: pip install "aero-rl[rl]"'
            ) from exc
        raise
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
