# ParaLSOpt

[简体中文](README.zh-CN.md)

ParaLSOpt solves dense nonlinear least-squares problems with optional box constraints. Supply a function `fun(x)` that returns the residuals. The solver minimizes their sum of squares, `RSS = sum(fun(x)**2)`.

ParaLSOpt can evaluate a batch of probe points in parallel to build a Jacobian approximation. It then uses the residual from each trial step to update that approximation with a rank-one Broyden correction. Even a rejected step can improve the model without another call to `fun`.

By default, the solver uses forward differences along the coordinate axes, a Gauss–Newton step inside a spherical trust region, and the `"guarded"` policy for deciding when to rebuild the Jacobian. All six sampling methods share the same step selection rule.

## Quick start

ParaLSOpt requires Python 3.10 or later and NumPy 1.23 or later.

This example solves the 10-dimensional Rosenbrock problem from the origin.

```python
import numpy as np
from paralsopt import least_squares

def residual(x):
    return np.concatenate((10 * (x[1:] - x[:-1]**2), 1 - x[:-1]))

x0 = np.zeros(10)
res = least_squares(  # res holds the solution and iteration history.
    residual,                # Minimize the residual sum of squares (RSS).
    x0,                      # Starting point
    target=1e-6,             # Stop when the best RSS is at or below this value.
    max_nfev=5000,           # Call budget including the start, probes, and trials
    bounds=(-10.0, np.inf),  # Each parameter has a lower bound of -10 and no upper bound.
    workers=4,               # Use up to 4 threads for probes during each Jacobian build.
)

print(res.status)  # Reason for stopping, e.g. "target" means the RSS target was met.
print(res.x)       # Parameter vector with the lowest RSS among all evaluated points
print(
    res.rss,   # Residual sum of squares at res.x
    res.nfev,  # Total number of residual evaluations
    res.njev,  # Completed Jacobian builds, including the first
    res.nit,   # Evaluated trial steps, including rejected steps
)
```

Pass a nonempty one-dimensional array as `x0`. The solver passes `fun` a copy of the parameters in their original units. Return a finite real scalar or a one-dimensional vector of finite real residuals with a fixed length. Invalid shapes, nonfinite residuals, and exceptions from `fun` interrupt the solve.

**If you only have a scalar objective**, returning `Phi` directly makes the solver minimize `Phi**2`. For a nonnegative objective, you can return `sqrt(2 * Phi)` to obtain `RSS = 2 * Phi`. A single residual limits the Jacobian rank to one.

## Box constraints and trust-region radii

The examples below reuse the `residual` function from the quick start.

```python
from paralsopt import TrustRegionOptions

out = least_squares(
    residual, np.zeros(10), bounds=(0.0, 2.0), workers=4,
    trust_region=TrustRegionOptions(max_radius_factor=10),
)
```

Specify `bounds=(lb, ub)` in the original parameter units. Each side can be a scalar or a one-dimensional array matching `x0`. Use `-np.inf` or `np.inf` for an unbounded side. Each coordinate must satisfy `lb < ub`, and `x0` must lie inside the box or on its boundary. Omit `bounds` for an unconstrained problem.

ParaLSOpt reflects out-of-bounds coordinates back into the box, repeating the reflection as needed. If reflected probes coincide, the solver can switch to feasible one-sided differences. At a boundary, it holds a coordinate fixed when the negative gradient points outward and excludes that component from the gradient test.

When a trial step crosses a bound, the solver compares the reflected point with a point along the feasible negative gradient. It evaluates `fun` only at the point with the larger predicted reduction. The model fit, predicted reduction, secant update, and step length all use the actual feasible displacement.

### Choosing a radius

The solver measures distances in scaled coordinates, `z = x / x_scale`. The automatic initial radius starts at `0.1 * max(1, max(abs(z0)))`, where `z0 = x0 / x_scale`. For coordinates with two finite bounds, the solver caps this radius at half the narrowest scaled interval.

The automatic maximum radius is the initial radius multiplied by `max_radius_factor`.

| `max_radius_factor` | When to use it |
|---:|---|
| 1 | Let the radius shrink and recover to its initial value. Useful for measuring the effect of expansion. |
| 10 (default) | Allow the search to expand after successful steps near the trust-region boundary. |
| 100 | Try this when the starting point is far from the solution and the model remains accurate over large distances. Monitor rejected steps. |

Both `initial_radius` and `max_radius` default to `None`. An explicit initial radius replaces the automatic formula. An explicit maximum takes precedence over the multiplier and caps the automatic initial radius.

To reproduce the earlier examples in the report, pass `TrustRegionOptions(initial_radius=0.5, max_radius=0.5)` or add `--initial-radius 0.5 --max-radius 0.5` to the example command.

## Jacobian sampling methods

For a problem with `n` parameters, the table counts new residual evaluations per full rebuild. The solver reuses the residual at the current center. Each trial costs one additional evaluation, including rejected trials.

| `jac` | Probe geometry | Evaluations per rebuild | Options |
|---|---|---:|---|
| `"fd"` (default) | Coordinate axes with a separate step size per coordinate | n or 2n | `scheme`, `diff_step` |
| `"rotated"` | A new randomly rotated orthonormal basis at each rebuild | n or 2n | `scheme`, `diff_step`, `seed` |
| `"simplex"` | One or more independently rotated regular simplices | n+1 by default | `samples` must be a positive multiple of n+1 |
| `"isotropic"` | Independent directions sampled uniformly on the unit sphere | 2n+1 by default | `samples >= n` |
| `"uki1"` | A regular simplex with fixed orientation | n+1 | `diff_step` |
| `"uki2"` | Paired positive and negative coordinate directions | 2n | `diff_step` |

The default is `scheme="forward"`. Only `"fd"` and `"rotated"` support `scheme="central"`. The `"uki2"` geometry already includes opposite directions. Both UKI options use only the sampling geometry. The solver computes no Kalman gain or posterior covariance.

The default `seed=0` makes the three randomized methods reproducible. Use `seed=None` to vary the directions between runs.

```python
from paralsopt import TrustRegionOptions

tr = TrustRegionOptions(initial_radius=0.25, max_radius=1.0)
res = least_squares(
    residual, np.zeros(10), jac="simplex", samples=22, seed=7,
    trust_region=tr, max_model_uses=4, max_rejections=2, workers=8,
)
for row in res.history[:3]:
    print(row.model_id, row.model_use, row.ratio, row.accepted, row.next_radius)

# Compare the two UKI point sets at the same probe radius.
for method in ("uki1", "uki2"):
    out = least_squares(residual, np.zeros(10), jac=method, diff_step=1e-4)
    print(method, out.status, out.rss, out.nfev)
```

## When to rebuild the Jacobian

With the default `max_model_uses="guarded"`, the solver checks the model after every six trials. If both checks pass, the solver continues using the model. Set `max_model_uses=6` to enforce a hard limit of six trials per build. The count includes the first trial and all rejected trials.

```python
for mode in (6, "adaptive", "guarded"):
    out = least_squares(residual, np.zeros(10), max_model_uses=mode, target=1e-6)
    print(mode, out.status, out.nfev, out.njev, out.nit)
    for d in out.reuse_decisions:
        print(d.nfev, d.model_id, d.model_use, d.directional, d.tangent, d.extended)
```

The last column shows the counts for the 10-dimensional example above.

| `max_model_uses` | Rebuild rule | Evaluations / builds / trials |
|---|---|---:|
| Positive integer, here `6` | Rebuild after the specified number of trials. Use `1` to rebuild at every step. | 129 / 8 / 48 |
| `"adaptive"` | Every six trials, check how much the latest secant correction affects the predicted reduction for the next step. | 84 / 1 / 73 |
| `"guarded"` (default) | Also check how much the slopes perpendicular to the proposed step have changed since the last full build. | 84 / 1 / 73 |

In this example, each adaptive policy saves seven builds at ten evaluations each and takes 25 extra trials, saving **45 residual evaluations** overall.

Both policies check the proposed step before calling `fun`. Each score measures the effect of a model change relative to the acceptance margin, `predicted_reduction * (1 - trust_region.accept)`. If any score exceeds one, the solver discards the proposed step and rebuilds. The checks require no residual evaluations, though the solver has already solved the subproblem for the discarded step. The guarded policy also stores the Jacobian from the last full build. See [page 7 of the algorithm report](Report/ParaLSOpt.pdf#page=7) for the formulas and a worked example.

`out.reuse_decisions` records each check. The `model_use` count continues to increase after an extension. The `score` field is the maximum of the active scores, and `extended` indicates whether reuse continued. With `"adaptive"`, `tangent` is `None`. Consecutive rejections and checks for stationarity can trigger an earlier rebuild.

## Solver options

- **Scaling.** Set `x_scale` to a positive scalar or a vector of typical parameter magnitudes. The default is `1.0`. The solver fits the model and limits step lengths in scaled coordinates.
- **Probe spacing.** A positive `diff_step` sets the relative spacing. For `"fd"`, the step magnitude is `diff_step * max(1, abs(z[i]))`. The other methods use a common radius of `diff_step * max(1, max(abs(z)))`. With `diff_step=None`, paired differences use the cube root of double-precision machine epsilon and other methods use its square root. A larger spacing can help with noisy residuals.
- **Rejections.** With `max_rejections=2`, two consecutive rejected trials on the same model trigger a rebuild. A rejected trial leaves the center unchanged and can still supply a secant correction.
- **Trust region.** The solver accepts a step when the actual reduction is positive and the ratio of actual to predicted reduction is finite and at least 0.1. A rejection or a ratio below 0.25 halves the radius. If the ratio exceeds 0.7 and the step spans at least 80% of the radius, the solver doubles the radius up to its maximum. The minimum radius defaults to `1e-10`. If a narrow box forces a smaller automatic initial radius, that value becomes the minimum.
- **Parallelism.** The default `workers=1` runs serially. Higher values use a thread pool for probes within a single rebuild. Your residual function must be thread-safe. For inexpensive residuals, serial evaluation can be faster. When benchmarking, start with one BLAS thread to avoid competition for CPU cores.
- **Evaluation budget.** The hard limit `max_nfev=5000` includes the initial point. If the remaining budget cannot cover a full batch, the solver evaluates only the first points that fit. All submitted evaluations count, and the solver checks the target after the batch finishes.
- **Stopping criteria.** The default RSS target is `target=1e-12`. The solver checks the scaled gradient against `gtol=1e-8` and the relative step length against `xtol=1e-12`. If a reused model meets either tolerance, the solver rebuilds to confirm it. Set any of these three options to `None` to disable that criterion.
- **Callback.** Supply `callback(row)` to inspect each evaluated trial. Return `True` to stop early. The default is `None`.

## Reading the result

| Field | Meaning |
|---|---|
| `res.x`, `res.fun`, `res.rss` | Best point, residual vector, and RSS across all evaluations, including probes and rejected trials |
| `res.center`, `res.center_fun`, `res.center_rss` | Final accepted center, its residual vector, and its RSS |
| `res.nfev`, `res.njev`, `res.nit` | Residual evaluations, completed Jacobian builds, and evaluated trials |
| `res.history` | One `Iteration` per evaluated trial, with model ID, use count, radius, rank, step length, reduction ratio, acceptance decision, center RSS, and best RSS |
| `res.status`, `res.message` | Termination reason and explanation |

If the solve ends during probing, the solver adds no trial record for that batch.

**To check whether the requested accuracy was reached, use `res.rss <= target`.** The solver sets `res.success=True` for `target`, `gtol`, and `xtol`. Other termination states are `max_nfev`, `callback`, `min_radius`, and `numerical`.

## Reproducing the examples

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m examples.rosenbrock --uses 1
python -m examples.rosenbrock --uses 6
python -m examples.rosenbrock --uses guarded
```

The example defaults to ten dimensions, a zero starting point, and an RSS target of `1e-6`. Use `--uses 1` as a baseline with no model reuse.

The [algorithm report](Report/ParaLSOpt.pdf) and its [LaTeX source](Report/ParaLSOpt.tex) cover the algorithm, pseudocode, parameter choices, and experiments in Chinese. To rebuild the PDF, run `xelatex -halt-on-error ParaLSOpt.tex` twice from the `Report` directory with a TeX distribution that includes ctex and the Fandol fonts. See [AGENTS.md](AGENTS.md) for maintenance and tuning guidance in Chinese.
