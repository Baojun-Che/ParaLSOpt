"""Dense, unconstrained secant Gauss–Newton least squares."""

from ._solver import least_squares
from ._types import Iteration, Result, TrustRegionOptions

__all__ = ["least_squares", "Iteration", "Result", "TrustRegionOptions"]
