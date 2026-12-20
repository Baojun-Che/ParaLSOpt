"""Trust-region secant Gauss-Newton solver for dense residual maps."""

from collections.abc import Callable
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._bounds import (feasible_probes, feasible_trial, free_coordinates,
                      prepare_bounds, resolve_radii)
from ._evaluate import Evaluator, vector
from ._jacobian import fit, offsets
from ._trust_region import broyden_update, reuse_score, solve_step, tangent_score
from ._types import Iteration, Result, ReuseDecision, TrustRegionOptions, finite

_REUSE_CHECK_INTERVAL = 6

_MESSAGES = {
    "target": "An evaluated point reached the requested sum of squares.",
    "max_nfev": "Residual evaluation budget exhausted.",
    "gtol": "Fresh model meets the scaled gradient tolerance.",
    "xtol": "Fresh model meets the scaled step tolerance.",
    "callback": "Stopped at the callback's request.",
    "min_radius": "A rejected step reached the minimum trust radius.",
    "numerical": "No usable Jacobian or representable descent step. Check scaling.",
}


def _check_sampling(n, jac, scheme, diff_step, samples):
    methods = ("fd", "rotated", "simplex", "isotropic", "uki1", "uki2")
    if jac not in methods:
        raise ValueError(f"jac must be one of {methods}")
    if scheme not in ("forward", "central"):
        raise ValueError("scheme must be 'forward' or 'central'")
    if scheme == "central" and jac not in ("fd", "rotated"):
        raise ValueError("central scheme requires fd or rotated")
    if samples is not None:
        _check_int(samples, "samples")
        if jac == "simplex":
            if samples % (n + 1):
                raise ValueError("simplex samples must be a multiple of n + 1")
        elif jac == "isotropic":
            if samples < n:
                raise ValueError("isotropic samples must be at least n")
        else:
            raise ValueError("samples applies only to simplex and isotropic")
    if diff_step is not None:
        finite(diff_step, "diff_step", positive=True)


def _check_int(value, name):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _next_radius(tr, radius, norm, ratio, accepted):
    if not accepted or ratio < tr.shrink_at:
        return max(tr.min_radius, tr.shrink * radius)
    if ratio > tr.expand_at and norm >= tr.boundary * radius:
        return min(tr.max_radius, tr.expand * radius)
    return radius


def least_squares(
    fun: Callable[[np.ndarray], ArrayLike],
    x0: ArrayLike,
    *,
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    jac: str = "fd",
    scheme: str = "forward",
    diff_step: float | None = None,
    samples: int | None = None,
    trust_region: TrustRegionOptions | None = None,
    max_model_uses: int | Literal["adaptive", "guarded"] = "guarded",
    max_rejections: int = 2,
    workers: int = 1,
    seed: int | None = 0,
    max_nfev: int = 5000,
    target: float | None = 1e-12,
    gtol: float | None = 1e-8,
    xtol: float | None = 1e-12,
    x_scale: ArrayLike = 1.0,
    callback: Callable[[Iteration], bool | None] | None = None,
) -> Result:
    """Minimize sum(fun(x)**2), optionally subject to box constraints.

    fun must return a finite real scalar or a fixed-length residual vector.
    bounds=(lower, upper) accepts scalars or vectors, with +/-inf for absent
    sides. Require lower < upper and a feasible x0. Out-of-bounds points
    are reflected. A feasible Cauchy step can replace a reflected trial.
    The automatic initial radius is 0.1*max(1, ||x0/x_scale||_inf), capped
    by half the narrowest scaled interval. The default maximum is 10x this.
    jac selects fd, rotated, simplex, isotropic, uki1 or uki2. The first two
    support scheme='central'. diff_step is relative to max(1, abs(z_i)) for
    fd or max(1, norm(z, inf)) for all other methods, with z=x/x_scale.
    samples overrides the number of simplex or isotropic probes. The two UKI
    rules use fixed isotropic point sets, without a Kalman update.

    An integer max_model_uses limits trials per model (including its first).
    With 'adaptive', every six trials the predicted reduction of the next
    candidate is tested for sensitivity to the latest secant correction.
    The default 'guarded' also checks transverse drift since the last full build.
    See Result.reuse_decisions for the checks. In all modes,
    max_rejections consecutive failures trigger rebuilding. Only probe
    batches use workers threads. seed controls the random sampling methods.
    At an unchanged center, fd, uki1 and uki2 reuse the last probe residuals.
    max_nfev counts actual residual evaluations, including partial batches.

    target is a sum of squares, gtol tests the projected gradient, and xtol tests
    step size relative to 1 + norm(z). None disables an individual test.
    callback receives a record after every trial and may return True to stop.
    Result.x is the best point seen, including probes. Result.center records
    the last accepted iterate. Check status to distinguish termination reasons.
    """
    if not callable(fun) or (callback is not None and not callable(callback)):
        raise TypeError("fun and any supplied callback must be callable")
    x = vector(x0, "x0")
    box = prepare_bounds(bounds, x)
    scale = vector(x_scale, "x_scale", scalar=True)
    if scale.size not in (1, x.size) or np.any(scale <= 0):
        raise ValueError("x_scale must be positive and scalar or match x0")
    adaptive = isinstance(max_model_uses, str)
    if adaptive and max_model_uses not in ("adaptive", "guarded"):
        raise ValueError("max_model_uses must be a positive integer, 'adaptive' or 'guarded'")
    if not adaptive:
        _check_int(max_model_uses, "max_model_uses")
    guarded = max_model_uses == "guarded"
    _check_int(max_rejections, "max_rejections")
    _check_int(workers, "workers")
    _check_int(max_nfev, "max_nfev")
    for name, value in (("gtol", gtol), ("xtol", xtol), ("target", target)):
        if value is not None:
            finite(value, name)
            if value < 0:
                raise ValueError(f"{name} must be nonnegative or None")
    tr = TrustRegionOptions() if trust_region is None else trust_region
    if not isinstance(tr, TrustRegionOptions):
        raise TypeError("trust_region must be a TrustRegionOptions instance")
    tr = resolve_radii(tr, x, scale, box)
    _check_sampling(x.size, jac, scheme, diff_step, samples)
    rng = np.random.default_rng(seed)
    radius = tr.initial_radius
    history = []
    decisions = []
    pending = None
    anchor = None
    values = None
    njev = uses = rejections = 0
    ev = Evaluator(fun, workers, max_nfev)

    def finish(status):
        return Result(
            x=ev.best_x, fun=ev.best_fun, rss=ev.best_rss,
            center=x.copy(), center_fun=r.copy(), center_rss=rss,
            nfev=ev.nfev, njev=njev, nit=len(history),
            success=status in ("target", "gtol", "xtol"),
            status=status, message=_MESSAGES[status], history=tuple(history),
            reuse_decisions=tuple(decisions),
        )

    def hit():
        return target is not None and ev.best_rss <= target

    try:
        r, rss = ev.single(x)
        if hit():
            return finish("target")
        while ev.remaining:
            z = x / scale
            if not np.all(np.isfinite(z)):
                return finish("numerical")
            if uses == 0:
                pending = None
                rejections = 0
                try:
                    design = offsets(
                        z, rng, jac, scheme=scheme, diff_step=diff_step, samples=samples,
                    )
                except np.linalg.LinAlgError:
                    return finish("numerical")
                points = x + design * scale
                if not np.isfinite(points).all():
                    return finish("numerical")
                if box is not None:
                    try:
                        points = feasible_probes(x, points, box, jac, scale)
                    except np.linalg.LinAlgError:
                        return finish("numerical")
                    if not np.isfinite(points).all():
                        return finish("numerical")
                # Fixed probes depend on the center, not the trust radius.
                if values is None or jac not in ("fd", "uki1", "uki2"):
                    values = ev.probes(points)
                if hit():
                    return finish("target")
                if len(values) < len(points):
                    return finish("max_nfev")
                # Use the displacements actually seen by fun after rounding.
                displacements = (points - x) / scale
                changes = values - r
                try:
                    B = fit(displacements, changes, jac)
                except np.linalg.LinAlgError:
                    return finish("numerical")
                njev += 1
                if guarded:
                    # broyden_update returns a new array and never mutates B.
                    anchor = B

            gradient = B.T @ r
            free = None
            if box is not None:
                free = free_coordinates(x, gradient, box)
                gradient[~free] = 0.
            grad = float(np.linalg.norm(gradient, ord=np.inf))
            if gtol is not None and grad <= gtol:
                if uses:
                    uses = 0
                    continue
                return finish("gtol")
            if not ev.remaining:
                return finish("max_nfev")
            try:
                if free is None or free.all():
                    step, multiplier, rank = solve_step(B, r, radius)
                else:
                    step = np.zeros_like(x)
                    multiplier, rank = 0., 0
                    if free.any():
                        step[free], multiplier, rank = solve_step(B[:, free], r, radius)
            except np.linalg.LinAlgError:
                if uses:
                    uses = 0
                    continue
                return finish("numerical")
            trial = x + scale * step
            if box is not None and np.isfinite(trial).all():
                trial = feasible_trial(x, trial, box, scale, B, r, gradient, radius)
            displacement = (trial - x) / scale
            norm = float(np.linalg.norm(step if box is None else displacement))
            change = B @ displacement
            # Subtract linear-model costs analytically, avoiding cancellation.
            pred = float(-change @ (2 * r + change))
            small = xtol is not None and norm <= xtol * (1 + np.linalg.norm(z))
            if small or not np.isfinite(pred) or pred <= 0 or not np.isfinite(trial).all():
                if uses:
                    uses = 0
                    continue
                return finish("xtol" if small else "numerical")

            if pending is not None:
                # The current intercept r and the candidate stay fixed. A
                # failed check discards the candidate without evaluating it.
                prediction = r + change
                score = reuse_score(*pending, displacement, prediction, pred, tr.accept)
                tangent = (tangent_score(B, anchor, displacement, prediction, pred, tr.accept)
                           if guarded else None)
                pending = None
                decision = ReuseDecision(ev.nfev, njev, uses, score, tangent)
                decisions.append(decision)
                if not decision.extended:
                    uses = 0
                    continue

            trial_r, trial_rss = ev.single(trial)
            actual = float((r - trial_r) @ (r + trial_r))
            ratio = actual / pred
            accepted = bool(actual > 0 and np.isfinite(ratio) and ratio >= tr.accept)
            old_radius = radius
            radius = _next_radius(tr, radius, norm, ratio, accepted)
            uses += 1
            delta_r = trial_r - r
            if accepted:
                x, r, rss = trial, trial_r, trial_rss
                values = None
                rejections = 0
            else:
                rejections += 1

            row = Iteration(
                nfev=ev.nfev, model_id=njev, model_use=uses, rank=rank,
                gradient_norm=grad, multiplier=multiplier, step_norm=norm,
                radius=old_radius, next_radius=radius, predicted=pred,
                actual=actual, ratio=ratio, accepted=accepted, rss=rss,
                best_rss=ev.best_rss,
            )
            history.append(row)
            stop = callback is not None and callback(row)
            if hit():
                return finish("target")
            if stop:
                return finish("callback")
            if not accepted and radius <= tr.min_radius:
                return finish("min_radius")
            if not ev.remaining:
                break
            if rejections >= max_rejections or (not adaptive and uses >= max_model_uses):
                uses = 0
            else:
                # Even a rejected trial gives a measured directional change.
                try:
                    B = broyden_update(B, displacement, delta_r)
                    if adaptive and uses % _REUSE_CHECK_INTERVAL == 0:
                        pending = displacement, delta_r - change
                except np.linalg.LinAlgError:
                    uses = 0
        return finish("max_nfev")
    finally:
        ev.close()
