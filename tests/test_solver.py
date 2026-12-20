"""Integration tests using only the public ParaLSOpt API."""

import numpy as np
import pytest

from paralsopt import TrustRegionOptions, least_squares

# These trajectory fixtures intentionally use the half-unit trust region.
HALF_UNIT = TrustRegionOptions(initial_radius=0.5, max_radius=0.5)


@pytest.mark.parametrize(
    "jac, options, probes",
    [
        ("fd", {}, 2),
        ("rotated", {}, 2),
        ("simplex", {}, 3),
        ("isotropic", {}, 5),
        ("uki1", {}, 3),
        ("uki2", {"diff_step": 0.05}, 4),
        ("fd", {"scheme": "central"}, 4),
        ("rotated", {"scheme": "central"}, 4),
        ("simplex", {"samples": 6}, 6),
        ("isotropic", {"samples": 7}, 7),
    ],
)
def test_one_model_solves_affine_problem(jac, options, probes):
    solution = np.array([0.13, -0.19])
    matrix = np.array([[2.0, 1.0], [-1.0, 0.5], [0.2, 1.0]])

    def residual(x):
        return matrix @ (x - solution)

    result = least_squares(residual, [0, 0], jac=jac, x_scale=[2, 0.5],
                           trust_region=HALF_UNIT, **options)
    assert result.success and result.status == "target"
    assert result.nit == result.njev == 1
    assert result.nfev == 1 + probes + 1
    assert result.history[0].accepted
    np.testing.assert_allclose(result.x, solution, atol=1e-7)
    np.testing.assert_allclose(result.fun, residual(result.x), atol=1e-15)
    assert result.rss == pytest.approx(result.fun @ result.fun, abs=1e-20)


def rosenbrock(x):
    return [10 * (x[1] - x[0] ** 2), 1 - x[0]]


def test_parallel_rebuilds_preserve_seeded_trajectory():
    def run(workers):
        return least_squares(
            rosenbrock, [0, 0], jac="rotated", seed=31, workers=workers,
            max_model_uses=2, max_nfev=300, target=1e-10,
        )

    serial, parallel = run(1), run(3)
    assert serial.rss <= 1e-10 and serial.njev > 1
    assert serial.nfev == parallel.nfev
    np.testing.assert_allclose(serial.x, parallel.x)
    np.testing.assert_allclose(
        [row.best_rss for row in serial.history],
        [row.best_rss for row in parallel.history],
    )


def test_partial_parallel_batch_returns_best_probe_without_moving_center():
    calls = []

    def residual(x):
        calls.append(x.copy())
        return x - [1, 2, 3]

    result = least_squares(residual, np.zeros(3), workers=2, max_nfev=3)
    assert result.status == "max_nfev" and not result.success
    assert result.nfev == len(calls) == 3
    assert result.nit == 0
    np.testing.assert_array_equal(result.center, np.zeros(3))
    best = min(calls, key=lambda x: np.sum((x - [1, 2, 3]) ** 2))
    np.testing.assert_array_equal(result.x, best)
    assert result.rss < result.center_rss


def test_scalar_residual_and_immediate_stop():
    result = least_squares(lambda x: x[0] - 0.125, [0])
    assert result.success and result.rss <= 1e-12
    assert result.fun.shape == (1,)
    initial = least_squares(lambda x: x[0], [0], max_nfev=1)
    assert initial.status == "target" and initial.nfev == 1
    assert initial.nit == initial.njev == 0


def test_probe_hits_target_before_first_trial():
    result = least_squares(lambda x: x - [0.125, 0], [0, 0], diff_step=0.125)
    assert result.status == "target" and result.rss == 0
    assert result.nfev == 3 and result.nit == 0
    np.testing.assert_array_equal(result.center, [0, 0])


def test_second_step_uses_secant_slope_on_a_quadratic():
    result = least_squares(
        lambda x: x[0] ** 2 - 2, [1], diff_step=0.25,
        trust_region=HALF_UNIT,
        callback=lambda row: row.model_use == 2,
    )
    first = 1 + 1 / 2.25
    # For f(x) = x^2 - 2 the slope between 1 and first is 1 + first.
    second = first - (first**2 - 2) / (1 + first)
    assert result.njev == 1 and result.nfev == 4
    assert result.center[0] == pytest.approx(second)


def test_callback_sees_reused_model_and_radius_expansion():
    seen = []

    def stop(row):
        seen.append(row)
        return len(seen) == 2

    result = least_squares(
        lambda x: x - [2, 0], [0, 0], callback=stop,
        trust_region=TrustRegionOptions(initial_radius=0.125),
    )
    assert result.status == "callback" and tuple(seen) == result.history
    assert result.njev == 1 and result.nfev == 5
    assert [row.model_use for row in seen] == [1, 2]
    assert [row.radius for row in seen] == [0.125, 0.25]
    assert all(row.accepted for row in seen)


def test_rejection_shrinks_radius_and_preserves_center():
    result = least_squares(rosenbrock, [0, 0], callback=lambda row: True,
                           trust_region=HALF_UNIT)
    (row,) = result.history
    assert not row.accepted and row.next_radius < row.radius
    np.testing.assert_array_equal(result.center, [0, 0])
    assert row.rss == result.center_rss == 1


@pytest.mark.parametrize("options", [
    {"jac": "unknown"}, {"jac": "simplex", "samples": 4},
    {"jac": "isotropic", "samples": 1}, {"x_scale": [1, 0]},
    {"workers": 0}, {"max_nfev": 0}, {"max_model_uses": 0},
])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        least_squares(rosenbrock, [0, 0], **options)


def test_invalid_residual_and_worker_exception():
    with pytest.raises(ValueError):
        least_squares(lambda x: [np.nan], [0])

    def fails_on_probe(x):
        if np.any(x):
            raise RuntimeError("simulation failed")
        return [1]

    with pytest.raises(RuntimeError, match="simulation failed"):
        least_squares(fails_on_probe, [0, 0], workers=2)


def test_rejected_trial_changes_the_next_direction():
    # Without a secant correction the second trial would still follow the x-axis.
    result = least_squares(rosenbrock, [0, 0], max_nfev=5, trust_region=HALF_UNIT)
    first, second = result.history
    assert not first.accepted and second.accepted
    assert first.model_id == second.model_id == 1
    assert second.ratio == pytest.approx(0.133006, abs=1e-5)
    assert result.center[1] > 0.05
    assert second.next_radius == 0.125


def test_flat_rejected_secant_is_rebuilt_before_stationarity():
    # r(0) = r(0.5) but the fresh derivative at zero is nonzero.
    result = least_squares(lambda x: 1 - 2*x + 4*x**2, [0], diff_step=0.25,
                           max_nfev=4, trust_region=HALF_UNIT)
    assert result.nfev == 4 and result.njev == 2 and result.nit == 2
    assert result.history[-1].accepted
    assert result.center_rss == pytest.approx(0.75**2)


@pytest.mark.parametrize("jac, probes", [("fd", 2), ("uki1", 3), ("uki2", 4), ("rotated", 6)])
def test_rejected_steps_only_resample_random_probes(jac, probes):
    calls = []

    def residual(x):
        calls.append(x)
        return 1 + x + 100*x**2

    tr = TrustRegionOptions(initial_radius=0.5, min_radius=0.1)
    result = least_squares(residual, [0, 0], jac=jac, diff_step=0.001,
                           max_rejections=1, workers=2, trust_region=tr)
    assert result.status == "min_radius" and result.nit == result.njev == 3
    assert result.nfev == len(calls) == 1 + probes + result.nit


def test_stationary_nonzero_residual_does_not_claim_target():
    result = least_squares(lambda x: [x[0], 1], [0])
    assert result.status == "gtol" and result.njev == 1
    assert result.success and result.rss == 1


def test_rejection_at_floor_and_small_fresh_step():
    tr = TrustRegionOptions(min_radius=0.25, initial_radius=0.5, max_radius=0.5)
    result = least_squares(rosenbrock, [0, 0], trust_region=tr)
    assert result.status == "min_radius" and not result.success
    result = least_squares(lambda x: x + 1e-7, [0], target=None, xtol=1e-6)
    assert result.status == "xtol" and result.nit == 0


def test_probe_can_hit_target_and_full_batch_is_charged():
    result = least_squares(lambda x: x - [1, 0], [0, 0], diff_step=1, workers=2)
    assert result.status == "target" and result.nfev == 3
    assert result.nit == result.njev == 0
    assert result.rss == 0 and result.center_rss == 1


@pytest.mark.parametrize("jac", ["uki1", "uki2"])
def test_uki_uses_the_same_radius_after_a_move(jac):
    calls = []

    def residual(x):
        calls.append(x.copy())
        return x - 5

    result = least_squares(residual, [0], jac=jac, diff_step=0.2,
                           max_model_uses=2, max_nfev=7, trust_region=HALF_UNIT)
    assert result.nit == 2 and result.center[0] == pytest.approx(1)
    for first in (1, 5):
        assert abs(calls[first + 1][0] - calls[first][0]) == pytest.approx(0.4)


@pytest.mark.parametrize("kwargs", [
    {"jac": "rotated", "samples": 6},
    {"jac": "uki1", "samples": 10},
    {"jac": "simplex", "scheme": "central"},
])
def test_incompatible_sampling_options(kwargs):
    with pytest.raises(ValueError):
        least_squares(rosenbrock, [0, 0], **kwargs)
