"""Repeated-seed rates of check_order_mc on geometric Brownian motion, with shared and independent paths (issue #120).

dX = mu X dt + sigma X dW, X(0) = 1, mu = 0.5, sigma = 0.8, T = 1; exact X(T) = exp((mu - sigma^2/2) T + sigma W(T)).
Strong error E|X_N - X(T)| at N = 8, 16, ..., 256 steps, 4000 paths per step size, the exact solution from the same
Brownian path as the scheme.

  shared       one set of fine paths, coarsened for every N (the errors at different N are correlated)
  independent  new paths for every N (what check_order_mc assumes)

The "true" slope is the least-squares slope of log E|X_N - X(T)| against log h with 2 000 000 independent paths per
step size; coverage counts the runs whose 99% interval contains it. Run: python scripts/order_mc_rates.py [runs]
(about 4 minutes for 1000 runs). The counts quoted in the docstring of check_order_mc come from this script.
"""

from __future__ import annotations

import sys

import numpy as np

from physverify.order import check_order_mc

MU, SIGMA, T_END = 0.5, 0.8, 1.0
NS = (8, 16, 32, 64, 128, 256)


def euler_maruyama(x, h, dw):
    return x + MU * x * h + SIGMA * x * dw


def milstein(x, h, dw):
    return euler_maruyama(x, h, dw) + 0.5 * SIGMA**2 * x * (dw**2 - h)


def path_errors(step, n, dw):
    """|X_N - X(T)| per path, for increments dw of shape (paths, n)."""
    h = T_END / n
    x = np.ones(dw.shape[0])
    for k in range(n):
        x = step(x, h, dw[:, k])
    exact = np.exp((MU - 0.5 * SIGMA**2) * T_END + SIGMA * dw.sum(axis=1))
    return np.abs(x - exact)


def errors(step, rng, paths=4000, shared=False):
    hs, es, ss = [], [], []
    fine = rng.standard_normal((paths, max(NS))) * np.sqrt(T_END / max(NS)) if shared else None
    for n in NS:
        if shared:
            dw = fine.reshape(paths, n, max(NS) // n).sum(axis=2)
        else:
            dw = rng.standard_normal((paths, n)) * np.sqrt(T_END / n)
        d = path_errors(step, n, dw)
        hs.append(T_END / n)
        es.append(d.mean())
        ss.append(d.std(ddof=1) / np.sqrt(paths))
    return np.array(hs), np.array(es), np.array(ss)


def true_slope(step, paths=2_000_000, chunk=200_000, seed=12345):
    rng = np.random.default_rng(seed)
    means = []
    for n in NS:
        total = 0.0
        for _ in range(paths // chunk):
            total += path_errors(step, n, rng.standard_normal((chunk, n)) * np.sqrt(T_END / n)).sum()
        means.append(total / paths)
    h = T_END / np.array(NS)
    return float(np.polyfit(np.log(h), np.log(means), 1)[0])


def rates(step, claim, slope, runs, shared, seed):
    rng = np.random.default_rng(seed)
    out = {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0, "covered": 0}
    for _ in range(runs):
        hs, es, ss = errors(step, rng, shared=shared)
        r = check_order_mc(hs, es, ss, claim)
        out[r.status] += 1
        lo, hi = (float(v) for v in r.message.split("interval [")[1].split("]")[0].split(", "))
        out["covered"] += lo <= slope <= hi
    return out


def main(runs: int = 1000) -> None:
    for name, step, claim in (("Euler-Maruyama", euler_maruyama, 0.5), ("Milstein", milstein, 1.0)):
        slope = true_slope(step)
        print(f"{name}: claim {claim}, true slope on this grid {slope:.4f}")
        for shared in (False, True):
            r = rates(step, claim, slope, runs, shared, seed=1 if shared else 2)
            design = "shared paths" if shared else "independent paths"
            print(f"  {design:18s} {runs} runs: PASS {r['PASS']}, FAIL {r['FAIL']}, INCONCLUSIVE {r['INCONCLUSIVE']};"
                  f" 99% interval missed the true slope in {runs - r['covered']}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
