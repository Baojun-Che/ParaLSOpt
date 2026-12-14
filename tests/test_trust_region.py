"""Optimality and scaling checks for the dense trust-region subproblem."""

import numpy as np
import pytest

from paralsopt._trust_region import broyden_update, solve_step


@pytest.mark.parametrize("shape", [(7, 3), (3, 7), (1, 6), (5, 1)])
@pytest.mark.parametrize("radius", [0.04, 20.0])
def test_step_satisfies_kkt_and_prediction(shape, radius):
    rng = np.random.default_rng(17)
    B = rng.normal(size=shape)
    r = rng.normal(size=shape[0])
    s, lam, rank = solve_step(B, r, radius)
    assert rank == min(shape)
    assert lam >= 0
    assert np.linalg.norm(s) <= radius * (1 + 1e-14)
    if lam > 0:
        assert np.linalg.norm(s) == pytest.approx(radius, rel=1e-13)
    else:
        np.testing.assert_allclose(s, np.linalg.lstsq(B, -r, rcond=None)[0], atol=1e-13)
    residual = r + B @ s
    np.testing.assert_allclose(B.T @ residual, -lam * s, atol=1e-13)
    predicted = (B @ s) @ (B @ s) + 2 * lam * (s @ s)
    assert predicted == pytest.approx(r @ r - residual @ residual, abs=1e-13)


def test_rank_truncation_and_zero_rank():
    s, lam, rank = solve_step(np.diag([2.0, 1e-17]), [1, 1], 1)
    assert (lam, rank) == (0, 1)
    np.testing.assert_allclose(s, [-0.5, 0])
    for m in (1, 3):
        s, lam, rank = solve_step(np.zeros((m, 2)), np.ones(m), 1)
        assert (lam, rank) == (0, 0)
        np.testing.assert_array_equal(s, [0, 0])


def test_small_multiplier_at_high_condition_number():
    # The second coordinate must reach 0.8 despite the much larger first mode.
    B = np.diag([1, 1e-14])
    s, lam, rank = solve_step(B, [-0.6, -1.6e-14], 1)
    assert rank == 2
    np.testing.assert_allclose(s, [0.6, 0.8], rtol=1e-13)
    assert lam == pytest.approx(1e-28, rel=1e-12, abs=0)


@pytest.mark.parametrize("scale", [1e-125, 1e125])
def test_rescaling_preserves_boundary_step(scale):
    s, lam, _ = solve_step(np.eye(2) * scale, np.array([3, 4]) * scale, 1)
    np.testing.assert_allclose(s, [-0.6, -0.8], rtol=1e-13)
    assert lam == pytest.approx(4 * scale**2, rel=1e-13, abs=0)


def test_scalar_does_not_require_representable_unconstrained_step():
    s, lam, rank = solve_step([[1e-300]], [1e300], 1e-20)
    np.testing.assert_allclose(s, [-1e-20], rtol=1e-13, atol=0)
    assert lam == pytest.approx(1e20)
    assert rank == 1


def test_unusable_models_raise_numerical_errors():
    with pytest.raises(np.linalg.LinAlgError):
        solve_step([[1.5e308, 1.5e308]], [1], 1)
    with pytest.raises(np.linalg.LinAlgError):
        broyden_update([[1]], [0], [1])


@pytest.mark.parametrize("scale", [1.0, 1e-200])
def test_broyden_enforces_secant_and_preserves_orthogonal_action(scale):
    B = np.array([[1.0, 2.0], [3.0, 0.0]])
    initial = B.copy()
    step = np.array([3.0, 4.0]) * scale
    change = np.array([-1.0, 5.0]) * scale
    updated = broyden_update(B, step, change)
    np.testing.assert_array_equal(B, initial)
    np.testing.assert_allclose(updated @ step, change, rtol=1e-13, atol=0)
    np.testing.assert_allclose(updated @ [-4, 3], B @ [-4, 3])
