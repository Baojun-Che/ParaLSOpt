"""Dense secant Gauss–Newton least squares with optional box constraints."""

from ._solver import least_squares
from ._types import Iteration, Result, ReuseDecision, TrustRegionOptions

__all__ = ["least_squares", "Iteration", "Result", "ReuseDecision", "TrustRegionOptions"]
