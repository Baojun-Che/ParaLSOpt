"""Order-preserving parallel evaluations with one owner of all counters."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def vector(value, name, *, scalar=False):
    a = np.asarray(value)
    if np.iscomplexobj(a):
        raise ValueError(f"{name} must be real")
    if scalar and a.ndim == 0:
        a = a.reshape(1)
    if a.ndim != 1 or not a.size:
        raise ValueError(f"{name} must be a nonempty one-dimensional array")
    a = a.astype(float, copy=True)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


class Evaluator:
    """Only probes run in workers. Trials and best-point tracking stay serial."""

    def __init__(self, fun, workers, budget):
        self.fun = fun
        self.limit = budget
        self.nfev = 0
        self.best_rss = np.inf
        self.size = None
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)

    @property
    def remaining(self):
        return self.limit - self.nfev

    def _evaluate(self, x):
        r = vector(self.fun(x.copy()), "residual", scalar=True)
        if self.size is not None and r.size != self.size:
            raise ValueError("residual length changed during the solve")
        return r

    def _record(self, x, r):
        rss = float(r @ r)
        if not np.isfinite(rss):
            raise ValueError("sum of squared residuals overflowed")
        self.nfev += 1
        if rss < self.best_rss:
            self.best_x, self.best_fun, self.best_rss = x.copy(), r.copy(), rss
        return rss

    def single(self, x):
        r = self._evaluate(x)
        self.size = r.size
        return r, self._record(x, r)

    def probes(self, points):
        points = points[:self.remaining]
        evaluate = self.pool.map if self.pool else map
        values = list(evaluate(self._evaluate, points))
        for x, r in zip(points, values):
            self._record(x, r)
        return np.asarray(values)
