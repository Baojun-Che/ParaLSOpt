"""Dense least-squares trust-region steps and a rank-one secant update."""

import math

import numpy as np

_EPS = np.finfo(float).eps


def _product_ratio(a, b, c, factor=1.0):
    """Evaluate factor * a * b / c without overflowing intermediate products."""
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    mc, ec = math.frexp(c)
    try:
        return math.ldexp(factor * ma * mb / mc, ea + eb - ec)
    except OverflowError as exc:
        raise np.linalg.LinAlgError("Trust-region scaling overflowed") from exc


def _boundary(sigma, projected, radius):
    # Solve in unit-ball coordinates. The original multiplier is
    # t * sigma_max * max(abs(projected)) / radius.
    scale = float(np.max(np.abs(projected)))
    relative = sigma / sigma[0]
    g = relative * (projected / scale)
    d = relative**2 * _product_ratio(sigma[0], radius, scale)

    # ||g / (d+t)|| decreases with t. A feasible solution must satisfy
    # |g_i| <= d_i+t for every i. At t=||g|| feasibility is guaranteed.
    lo = max(0.0, float(np.max(np.abs(g) - d)))
    hi = math.hypot(*g)
    t = lo
    for i in range(256):
        denom = d + t
        q = g / denom
        norm = math.hypot(*q)
        if abs(norm - 1) <= 8 * _EPS:
            break
        if norm > 1:
            lo = t
        else:
            hi = t
        if hi - lo <= 8 * _EPS * hi:
            t = hi
            q = g / (d + t)
            break
        if i < 12:
            # Newton for 1/||q|| - 1, safeguarded by the current bracket.
            slope = float((q * q) @ (1 / denom))
            trial = t + (norm - 1) * norm**2 / slope
            if lo < trial < hi:
                t = trial
                continue
        t = lo + 0.5 * (hi - lo)
    else:
        raise np.linalg.LinAlgError("Trust-region multiplier did not converge")
    multiplier = _product_ratio(sigma[0], scale, radius, t)
    return radius * q, multiplier


def solve_step(B, r, radius) -> tuple[np.ndarray, float, int]:
    """Minimize ||r + B s|| over ||s|| <= radius, breaking ties by ||s||.

    Return s, the multiplier in (B.T B + lambda I) s = -B.T r, and
    numerical rank. Singular values below the least-squares cutoff are ignored.
    """
    B = np.asarray(B, dtype=float)
    r = np.asarray(r, dtype=float)
    radius = float(radius)
    if B.ndim != 2 or not B.size or r.shape != (B.shape[0],):
        raise ValueError("Expected a nonempty matrix and matching residual vector")
    if radius <= 0 or not math.isfinite(radius):
        raise ValueError("radius must be positive and finite")
    if not np.isfinite(B).all() or not np.isfinite(r).all():
        raise np.linalg.LinAlgError("Nonfinite model or residual")

    if r.size == 1:
        # A single residual has just one possible descent direction.
        sigma = math.hypot(*B[0])
        if not math.isfinite(sigma):
            raise np.linalg.LinAlgError("Jacobian norm overflowed")
        if sigma == 0:
            return np.zeros(B.shape[1]), 0.0, 0
        magnitude = abs(float(r[0]))
        length = magnitude / sigma
        multiplier = 0.0
        if length > radius:
            multiplier = _product_ratio(sigma, magnitude, radius, 1 - radius / length)
            length = radius
        step = -math.copysign(length, r[0]) * (B[0] / sigma)
        rank = 1
    else:
        left, sigma, right = np.linalg.svd(B, full_matrices=False)
        if not np.isfinite(sigma).all():
            raise np.linalg.LinAlgError("Nonfinite singular values")
        cutoff = _EPS * max(B.shape) * sigma[0]
        rank = int(np.count_nonzero(sigma > cutoff))
        if rank == 0:
            return np.zeros(B.shape[1]), 0.0, 0
        sigma = sigma[:rank]
        with np.errstate(over="ignore"):
            projected = -(left[:, :rank].T @ r)
            coordinates = projected / sigma
        multiplier = 0.0
        if math.hypot(*coordinates) > radius:
            if not np.isfinite(projected).all():
                raise np.linalg.LinAlgError("Residual projection overflowed")
            coordinates, multiplier = _boundary(sigma, projected, radius)
        step = right[:rank].T @ coordinates

    norm = math.hypot(*step)
    if not math.isfinite(norm) or not math.isfinite(multiplier):
        raise np.linalg.LinAlgError("Nonfinite trust-region solution")
    if norm > radius:
        step *= radius / norm
    return step, multiplier, rank


def broyden_update(B, step, change) -> np.ndarray:
    """Return the least Frobenius-norm change to B enforcing B_new step = change."""
    B = np.asarray(B, dtype=float)
    step = np.asarray(step, dtype=float)
    change = np.asarray(change, dtype=float)
    if B.ndim != 2 or step.shape != (B.shape[1],) or change.shape != (B.shape[0],):
        raise ValueError("Incompatible secant dimensions")
    length = math.hypot(*step)
    if length == 0 or not math.isfinite(length):
        raise np.linalg.LinAlgError("Secant requires a nonzero finite displacement")
    # Normalize separately so a tiny but valid displacement is never squared.
    with np.errstate(over="ignore", invalid="ignore"):
        updated = B + np.outer((change - B @ step) / length, step / length)
    if not np.isfinite(updated).all():
        raise np.linalg.LinAlgError("Nonfinite secant update")
    return updated


def reuse_score(step, defect, candidate, prediction, reduction, accept) -> float:
    """Worst predicted RSS increase over the latest rank-one perturbation.

    At the current center and fixed candidate, perturb the corrected matrix
    by theta times the last correction, |theta| <= 1. The residual changes by
    theta*w. Its squared norm is convex in theta, hence an endpoint attains
    the maximum. Divide the increase by the available acceptance margin.
    This measures sensitivity of the model, not the true nonlinear error.
    """
    length = math.hypot(*step)
    margin = (1.0 - accept) * reduction
    if not (0.0 < length < math.inf and 0.0 < margin < math.inf):
        return math.inf
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        w = (defect / length) * ((step / length) @ candidate)
        score = (2.0 * abs(prediction @ w) + w @ w) / margin
    return float(score) if math.isfinite(score) else math.inf


def tangent_score(B, anchor, candidate, prediction, reduction, accept) -> float:
    """Largest change of the RSS first variation transverse to the candidate.

    At a common predicted residual q, compare v -> 2*q.T @ B @ v for
    B and the last full build. Maximize the absolute difference over
    v perpendicular to the candidate and no longer than the candidate.
    This is a local sensitivity, not a finite-step improvement estimate.
    """
    length = math.hypot(*candidate)
    margin = (1.0 - accept) * reduction
    if not (0.0 < length < math.inf and 0.0 < margin < math.inf):
        return math.inf
    if candidate.size == 1:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        direction = candidate / length
        # Two matrix-vector products avoid materializing a third m-by-n array.
        drift = B.T @ prediction - anchor.T @ prediction
        orthogonal = drift - (drift @ direction) * direction
        value = math.hypot(*orthogonal)
    if not math.isfinite(value):
        return math.inf
    try:
        return _product_ratio(length, value, margin, factor=2.0)
    except np.linalg.LinAlgError:
        return math.inf
