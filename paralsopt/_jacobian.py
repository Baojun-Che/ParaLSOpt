"""Jacobian probe geometries and regression in the solver's scaled coordinates."""

import numpy as np


def _rotation(n, rng):
    """Return orthonormal rows with the QR sign ambiguity randomized uniformly."""
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    q *= np.where(np.diag(r) < 0, -1.0, 1.0)
    return q.T


def _simplex(n):
    """Centered (n+1)-by-n Helmert matrix with orthonormal columns."""
    vertices = np.zeros((n + 1, n))
    vertices[:2, 0] = (-1 / np.sqrt(2), 1 / np.sqrt(2))
    for j in range(2, n + 1):
        scale = 1 / np.sqrt(j * (j + 1))
        vertices[:j, j - 1] = scale
        vertices[j, j - 1] = -j * scale
    return vertices


def offsets(x, rng, jac, *, scheme, diff_step, samples):
    """Generate one desired offset per row, excluding the cached center.

    The two UKI labels refer only to fixed probe geometries. For symmetric
    differences, all positive directions precede their negatives.
    """
    n = x.size
    central = jac == "uki2" or (jac in ("fd", "rotated") and scheme == "central")
    rel = diff_step
    if rel is None:
        rel = np.finfo(float).eps ** (1 / 3 if central else 1 / 2)
    if jac == "fd":
        steps = rel * np.maximum(1.0, np.abs(x))
        if not central:
            steps *= np.where(x < 0, -1.0, 1.0)
        axes = np.diag(steps)
        return np.vstack((axes, -axes)) if central else axes

    h = rel * max(1.0, np.max(np.abs(x)))
    if jac == "rotated":
        axes = h * _rotation(n, rng)
        return np.vstack((axes, -axes)) if central else axes
    if jac == "uki2":
        axes = h * np.eye(n)
        return np.vstack((axes, -axes))
    if jac in ("simplex", "uki1"):
        vertices = (h * np.sqrt((n + 1) / n)) * _simplex(n)
        if jac == "uki1":
            return vertices
        blocks = 1 if samples is None else samples // (n + 1)
        return np.vstack([vertices @ _rotation(n, rng) for _ in range(blocks)])
    if jac == "isotropic":
        count = 2 * n + 1 if samples is None else samples
        directions = rng.standard_normal((count, n))
        return h * directions / np.linalg.norm(directions, axis=1, keepdims=True)
    raise ValueError(f"Unknown Jacobian rule {jac!r}")


def fit(offsets, changes, jac):
    """Fit changes = offsets @ B.T using the actual floating-point displacements.

    A rank-deficient Jacobian is valid. A rank-deficient probe matrix cannot
    determine the model and signals that a different probe scale is needed.
    """
    n = offsets.shape[1]
    if jac in ("fd", "uki2"):
        widths = np.diag(offsets[:n])
        if len(offsets) == 2 * n:
            other = np.diag(offsets[n:])
            # When a reflected central pair is on the same side, differentiate
            # its quadratic interpolant through the center. A coincident
            # center (one ULP of room) leaves a one-sided first difference.
            paired = ((np.signbit(widths) == np.signbit(other)) & (widths != 0)
                      & (other != 0) & (widths != other))
            delta = changes[:n] - changes[n:]
            if paired.any():
                a, b = widths[paired, None], other[paired, None]
                delta[paired] = (a / b) * changes[n:][paired] - (b / a) * changes[:n][paired]
            widths = widths - other
            changes = delta
        if np.any(widths == 0):
            raise np.linalg.LinAlgError("A finite difference rounded to zero")
        return changes.T / widths

    coefficients, _, rank, _ = np.linalg.lstsq(offsets, changes, rcond=None)
    if rank < n:
        raise np.linalg.LinAlgError("Rank-deficient Jacobian probe matrix")
    return coefficients.T
