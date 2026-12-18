"""Public configuration and immutable iteration records."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import NDArray


def finite(value, name, *, positive=False):
    if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class TrustRegionOptions:
    """Radii in z = x / x_scale. None selects a problem-dependent radius.

    If max_radius is omitted, max_radius_factor multiplies the initial radius.
    Explicitly supplying both radii overrides the automatic choices.
    """

    initial_radius: float | None = None
    max_radius: float | None = None
    min_radius: float = 1e-10
    accept: float = 0.1
    shrink_at: float = 0.25
    expand_at: float = 0.7
    boundary: float = 0.8
    shrink: float = 0.5
    expand: float = 2.0
    max_radius_factor: float = 10.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if name in ("initial_radius", "max_radius") and value is None:
                continue
            finite(value, name)
        if self.max_radius_factor < 1:
            raise ValueError("max_radius_factor must be at least 1")
        start = self.min_radius if self.initial_radius is None else self.initial_radius
        if not 0 < self.min_radius <= start or (self.max_radius is not None and start > self.max_radius):
            raise ValueError("require 0 < min_radius <= initial_radius <= max_radius")
        if not 0 <= self.accept <= self.shrink_at < self.expand_at <= 1:
            raise ValueError("require 0 <= accept <= shrink_at < expand_at <= 1")
        if not 0 < self.boundary <= 1 or not 0 < self.shrink < 1 < self.expand:
            raise ValueError("require 0 < boundary <= 1 and 0 < shrink < 1 < expand")


@dataclass(frozen=True)
class Iteration:
    """One evaluated trial. rss is the accepted center's RSS after the decision."""

    nfev: int
    model_id: int
    model_use: int
    rank: int
    gradient_norm: float
    multiplier: float
    step_norm: float
    radius: float
    next_radius: float
    predicted: float
    actual: float
    ratio: float
    accepted: bool
    rss: float
    best_rss: float


@dataclass(frozen=True)
class ReuseDecision:
    """Check made before spending a residual call on the next candidate.

    model_use counts completed trials since this model was built. The
    directional score measures sensitivity to the last correction. The
    optional tangent score measures drift since the last complete build.
    Either score above one (including infinity) requests a rebuild.
    """

    nfev: int
    model_id: int
    model_use: int
    directional: float
    tangent: float | None = None

    @property
    def score(self) -> float:
        return self.directional if self.tangent is None else max(self.directional, self.tangent)

    @property
    def extended(self) -> bool:
        return self.score <= 1.0


@dataclass(frozen=True)
class Result:
    """Best evaluated point, last accepted center, accounting and exit reason."""

    x: NDArray[np.float64]
    fun: NDArray[np.float64]
    rss: float
    center: NDArray[np.float64]
    center_fun: NDArray[np.float64]
    center_rss: float
    nfev: int
    njev: int
    nit: int
    success: bool
    status: str
    message: str
    history: tuple[Iteration, ...]
    reuse_decisions: tuple[ReuseDecision, ...] = ()
