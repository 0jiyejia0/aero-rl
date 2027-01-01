"""Pure-NumPy black-box shape optimization subpackage (zero scipy/torch/cma/botorch deps)."""

from aero_rl.opt.bo_surrogate import GPBayesianOptimizer, erf_approx, normal_cdf
from aero_rl.opt.cem import DiagonalCEM
from aero_rl.opt.cma_es import CMAES

__all__ = [
    "CMAES",
    "DiagonalCEM",
    "GPBayesianOptimizer",
    "erf_approx",
    "normal_cdf",
]
