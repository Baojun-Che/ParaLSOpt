"""Run from the project root with python -m examples.rosenbrock."""

import argparse

import numpy as np

from paralsopt import TrustRegionOptions, least_squares


def rosenbrock(x):
    """2(n-1) residuals. Their sum of squares vanishes at x = ones(n)."""
    return np.concatenate((10 * (x[1:] - x[:-1] ** 2), 1 - x[:-1]))


def parse_uses(value):
    return value if value in ("adaptive", "guarded") else int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--uses", type=parse_uses, default="guarded",
                        help="positive integer, adaptive or guarded (default: guarded)")
    parser.add_argument("--target", type=float, default=1e-6)
    parser.add_argument("--initial-radius", type=float)
    parser.add_argument("--max-radius", type=float)
    parser.add_argument("--max-radius-factor", type=float, default=10.0)
    parser.add_argument("--budget", type=int, default=5000)
    args = parser.parse_args()
    if args.dim < 2:
        parser.error("--dim must be at least two")
    tr = TrustRegionOptions(initial_radius=args.initial_radius, max_radius=args.max_radius,
                            max_radius_factor=args.max_radius_factor)
    print(f"{'method':<10} {'status':<12} {'nfev':>6} {'njev':>5} {'trials':>6}"
          f" {'reject':>6} {'best RSS':>12} {'||x-1||':>11}")
    for jac in ("fd", "rotated", "simplex", "isotropic", "uki1", "uki2"):
        result = least_squares(
            rosenbrock, np.zeros(args.dim), jac=jac, seed=args.seed,
            max_model_uses=args.uses, workers=args.workers,
            trust_region=tr,
            target=args.target, max_nfev=args.budget,
        )
        rejected = sum(not row.accepted for row in result.history)
        print(f"{jac:<10} {result.status:<12} {result.nfev:6} {result.njev:5}"
              f" {result.nit:6} {rejected:6} {result.rss:12.4e}"
              f" {np.linalg.norm(result.x - 1):11.3e}")


if __name__ == "__main__":
    main()
