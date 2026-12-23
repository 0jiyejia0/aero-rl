"""Pure-NumPy black-box shape optimization core (zero scipy/torch/cma/botorch dependencies)."""

from _opt_core.bo_surrogate import GPBayesianOptimizer, erf_approx, normal_cdf
from _opt_core.cem import DiagonalCEM
from _opt_core.cma_es import CMAES

__all__ = [
    "CMAES",
    "DiagonalCEM",
    "GPBayesianOptimizer",
    "erf_approx",
    "normal_cdf",
]
