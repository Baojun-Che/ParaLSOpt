"""Probe geometry and Jacobian recovery tests."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from paralsopt._jacobian import fit, offsets


def probes(x, jac, *, scheme="forward", step=None, samples=None, seed=23):
    return offsets(
        x, np.random.default_rng(seed), jac, scheme=scheme, diff_step=step,
        samples=samples,
    )


@pytest.mark.parametrize("n", [1, 4])
@pytest.mark.parametrize("jac", ["fd", "rotated", "simplex", "isotropic", "uki1", "uki2"])
def test_identifies_rank_one_linear_model(n, jac):
    x = np.arange(n, dtype=float)
    matrix = np.arange(1, n + 1, dtype=float)[None, :]
    desired = probes(x, jac)
    actual = (x + desired) - x
    assert_allclose(fit(actual, actual @ matrix.T, jac), matrix, atol=1e-12)


def test_fd_relative_sign_and_rounded_intervals():
    x = np.array([-8.0, 0.0, 0.5])
    expected = np.diag([-8.0, 1.0, 1.0]) * np.sqrt(np.finfo(float).eps)
    assert_allclose(probes(x, "fd"), expected)
    # At a power of two the representable intervals need not be symmetric.
    x = np.array([1.0])
    desired = probes(x, "fd", scheme="central", step=1.6e-16)
    actual = x + desired - x
    assert actual[0, 0] != -actual[1, 0]
    assert_allclose(fit(actual, 3 * actual, "fd"), [[3.0]])


@pytest.mark.parametrize("jac", ["fd", "rotated", "uki2"])
def test_central_quadratic(jac):
    x = np.array([-2.0, 0.0, 3.0])
    d = probes(x, jac) if jac == "uki2" else probes(x, jac, scheme="central")
    h = np.finfo(float).eps ** (1 / 3)
    scales = [2, 1, 3] if jac == "fd" else [3, 3, 3]
    assert_allclose(d[:3] @ d[:3].T / h**2, np.diag(np.square(scales)), atol=1e-13)
    assert_allclose(d[:3], -d[3:])
    assert_allclose(fit((x + d) - x, (x + d)**2 - x**2, jac), np.diag(2 * x), atol=1e-9)


def test_random_designs_have_fixed_radius_and_independent_simplex_blocks():
    x = np.array([0.0, 3.0, -1.0])
    assert probes(x, "simplex").shape == (4, 3)
    assert probes(x, "isotropic").shape == (7, 3)
    d = probes(x, "isotropic", samples=13, step=0.05)
    assert d.shape == (13, 3)
    assert_allclose(np.linalg.norm(d, axis=1), 0.15)
    a, b = np.split(probes(x, "simplex", samples=8, step=0.05), 2)
    assert not np.allclose(a, b)
    for block in (a, b):
        assert_allclose(block.sum(axis=0), 0, atol=1e-14)
        assert_allclose(block @ block.T, 0.15**2 * (4 * np.eye(4) - 1) / 3)


@pytest.mark.parametrize("jac", ["fd", "isotropic"])
def test_rank_deficient_probe_matrix(jac):
    with pytest.raises(np.linalg.LinAlgError):
        fit(np.diag([1.0, 0.0]), np.ones((2, 3)), jac)


@pytest.mark.parametrize("jac", ["uki1", "uki2"])
@pytest.mark.parametrize("n", [1, 3, 6])
def test_fixed_directions_and_second_moments(jac, n):
    x = np.full(n, -5.0)
    d = probes(x, jac, step=0.02)
    np.testing.assert_array_equal(d, probes(x, jac, step=0.02, seed=42))
    assert d.shape == (n + 1 if jac == "uki1" else 2 * n, n)
    assert_allclose(d.sum(axis=0), 0, atol=1e-14)
    assert_allclose(np.linalg.norm(d, axis=1), 0.1)
    assert_allclose(d.T @ d / len(d), 0.1**2 * np.eye(n) / n, atol=1e-14)
    if jac == "uki2":
        assert_allclose(d[:n], 0.1 * np.eye(n))
        assert_allclose(d[:n], -d[n:])


def test_fixed_simplex_orientation_and_default_step():
    h = np.sqrt(np.finfo(float).eps)
    d = probes(np.zeros(2), "uki1")
    expected = [[-np.sqrt(3) / 2, 0.5], [np.sqrt(3) / 2, 0.5], [0, -1]]
    assert_allclose(d / h, expected)


def test_uki2_uses_actual_paired_widths():
    # Rounding can cause the two sides to have different magnitudes.
    d = np.array([[2e-16], [-1e-16]])
    changes = np.array([[6e-16], [-6e-16]])
    assert_allclose(fit(d, changes, "uki2"), [[4.0]])
