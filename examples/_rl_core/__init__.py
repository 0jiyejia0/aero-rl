"""Modular GPU-Native RL core (pure PyTorch, zero SB3) & pure-NumPy ERA/OKID-LQG baseline.

Submodules are imported lazily by callers so pure-NumPy environments can import
``_rl_core.era_lqg`` without requiring PyTorch or SciPy.
"""

__all__ = [
    "distributions",
    "era_lqg",
    "models",
    "ppo_v2",
    "sac_batched",
]
