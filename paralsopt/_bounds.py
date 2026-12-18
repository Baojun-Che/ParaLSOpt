"""Feasible probes and reflected trials in the original parameter units."""

from dataclasses import replace
import math

import numpy as np


def prepare_bounds(bounds, x):
    if bounds is None:
        return None
    try:
        lower, upper = bounds
    except (ValueError, TypeError) as exc:
        raise ValueError("bounds must be a (lower, upper) pair") from exc

    def side(value):
        a = np.asarray(value)
        if a.shape not in ((), x.shape) or np.iscomplexobj(a):
            raise ValueError("each bound must be real and scalar or match x0")
        return np.broadcast_to(a, x.shape).astype(float, copy=True)

    lo, hi = side(lower), side(upper)
    if not np.all(lo < hi):
        raise ValueError("bounds require lower < upper in every coordinate")
    if np.any((x < lo) | (x > hi)):
        raise ValueError("x0 is outside bounds")
    if not np.any(np.isfinite(lo) | np.isfinite(hi)):
        return None
    return lo, hi


def resolve_radii(tr, x, scale, box):
    """Resolve a fresh options object without mutating user-supplied settings."""
    start = tr.initial_radius
    if start is None:
        with np.errstate(over="ignore"):
            start = max(tr.min_radius, 0.1 * max(1., float(np.max(np.abs(x / scale)))))
            if box is not None:
                lo, hi = box
                half_width = (0.5 * hi - 0.5 * lo) / scale
                start = min(start, float(half_width.min()))
        if tr.max_radius is not None:
            start = min(start, tr.max_radius)
    if start <= 0:
        raise ValueError("bounds are too narrow for the chosen x_scale")
    maximum = tr.max_radius
    if maximum is None:
        maximum = min(float(start) * float(tr.max_radius_factor), np.finfo(float).max)
    # A narrow box can force the automatic radius below the usual floor.
    return replace(tr, initial_radius=start, max_radius=maximum,
                   min_radius=min(start, tr.min_radius))


def reflect(points, lo, hi):
    """Fold finite rows back into the box, leaving feasible entries untouched."""
    out = points.copy()
    mask = (points < lo) | (points > hi)
    cols = np.nonzero(mask)[-1]
    lower, upper = lo[cols], hi[cols]
    values = points[mask]
    below = values < lower
    wall = np.where(below, lower, upper)
    # Distance past the first wall handles one-sided bounds directly.
    distance = np.abs(values - wall)
    with np.errstate(over="ignore"):
        width = upper - lower
        multi = distance > width
        period = 2.0 * width[multi]
        phase = distance[multi] % period
        distance[multi] = np.minimum(phase, period - phase)
    out[mask] = np.clip(wall + np.where(below, distance, -distance), lower, upper)
    return out


def feasible_probes(x, points, box, jac, scale):
    """Repair a degenerate reflected design before paying for any calls."""
    lo, hi = box
    if np.all((points >= lo) & (points <= hi)):
        return points
    folded = reflect(points, lo, hi)
    n = len(x)
    if jac in ("fd", "uki2"):
        # At a face, +h and -h can fold onto the same point. Use a
        # one-sided pair there; retain the center for a second-order fit.
        i = np.arange(n)
        plus = folded[i, i]
        bad = plus == x
        paired = len(points) == 2*n
        if paired:
            minus = folded[n+i, i]
            bad |= (minus == x) | (plus == minus)
        if not bad.any():
            return folded
        step = np.abs(points[i, i] - x)
    else:
        if np.linalg.matrix_rank((folded - x) / scale) == n:
            return folded
        # E.g. a reflected simplex can lose a direction at a corner.
        # Replace the first n rows by independent feasible axial probes.
        bad = np.ones(n, dtype=bool)
        step = np.max(np.abs(points - x), axis=0)
        folded[:n] = x
        paired = False
    idx = np.flatnonzero(bad)
    wall = np.where(hi - x >= x - lo, hi, lo)
    far = x + np.copysign(np.minimum(step, np.abs(wall - x)), wall - x)
    far = np.where(far == x, np.nextafter(x, wall), far)
    folded[idx, idx] = np.clip(far, lo, hi)[idx]
    if paired:
        folded[n+idx, idx] = x[idx] + (folded[idx, idx] - x[idx]) / 2
    return folded


def free_coordinates(x, gradient, box):
    """At a face, suppress the outward part of the negative gradient."""
    lo, hi = box
    return ~(((x == lo) & (gradient > 0)) | ((x == hi) & (gradient < 0)))


def feasible_trial(x, trial, box, scale, B, r, gradient, radius):
    """Compare reflection with a feasible Cauchy step, using no residual calls."""
    lo, hi = box
    if np.all((trial >= lo) & (trial <= hi)):
        return trial
    folded = reflect(trial, lo, hi)
    length = math.hypot(*gradient)
    if not 0 < length < math.inf:
        return folded
    direction = -gradient / length
    slope = B @ direction
    curvature = float(slope @ slope)
    distance = min(radius, length / curvature) if curvature else radius
    motion = direction * scale
    moving = motion != 0
    wall = np.where(motion > 0, hi, lo)
    with np.errstate(over="ignore"):
        to_wall = (wall[moving] - x[moving]) / motion[moving]
    limit = to_wall.min(initial=np.inf)
    cauchy = x + min(limit, distance) * motion
    if limit <= distance:
        hit = np.flatnonzero(moving)[to_wall == limit]
        cauchy[hit] = wall[hit]
    cauchy = np.clip(cauchy, lo, hi)

    def prediction(point):
        change = B @ ((point - x) / scale)
        return -change @ (2*r + change)

    return folded if prediction(folded) >= prediction(cauchy) else cauchy
