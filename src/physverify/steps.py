"""Does a result respond to the numerical controls the way it should?

- `check_step_independence`: a physical quantity at a fixed physical time must settle as the time step shrinks.
  A missing factor of dt shows as a value that grows without limit, and the check reports the power of dt.
- `check_tolerance_response`: the error of an adaptive solver must fall as its tolerance is tightened. An error the
  embedded estimate cannot see (a boundary value frozen during the Runge-Kutta stages) stalls instead.

Both came from the corpus session of 2026-11-06: an active-particle model with x += p instead of x += p dt (mean
squared displacement 118, 435, 2739 at dt = 0.1, 0.05, 0.02 against an exact 1.011), and an RKF solver whose error on
u = x sin t moved only from 5.4e-4 to 5.2e-5 while the tolerance went from 1e-6 to 1e-11.
"""

from __future__ import annotations

import numpy as np

from .checks import FAIL, INCONCLUSIVE, PASS, Result


def _power(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def _fit_power(hs, vs):
    """(L, k) with v = L + C dt^k through three points, or None when no single power of dt fits.

    Aitken's formula assumes the same refinement ratio between the steps; with dt = 1, 0.5, 0.4 it put the limit of
    v = dt at 0.375. Here k is solved from (v2 - v1) / (v3 - v2) = (h2^k - h1^k) / (h3^k - h2^k) by bisection, which
    is Aitken's result when the ratios are equal (Richardson extrapolation with an unknown order). The steps are
    divided by the largest first, so the result does not depend on the time unit (dt = 1e-8 divided by zero and
    dt = 1e8 overflowed). k < 0 means the value grows without limit as dt shrinks (1/dt with dt = 1, 0.5, 0.49)."""
    h1, h2, h3 = (h / hs[0] for h in hs)
    v1, v2, v3 = vs
    if v3 == v2 or v2 == v1:
        return None
    want = (v2 - v1) / (v3 - v2)
    if want <= 0:  # not monotone: no single power law
        return None

    def g(k):
        with np.errstate(all="ignore"):
            return float((h2**k - h1**k) / (h3**k - h2**k) - want)

    for lo, hi in ((1e-6, 20.0), (-20.0, -1e-6)):
        glo, ghi = g(lo), g(hi)
        if not (np.isfinite(glo) and np.isfinite(ghi)) or glo * ghi > 0:
            continue
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if glo * g(mid) <= 0:
                hi = mid
            else:
                lo, glo = mid, g(mid)
        k = 0.5 * (lo + hi)
        c = (v3 - v2) / (h3**k - h2**k)
        return v3 - c * h3**k, k
    return None


def check_step_independence(run, dts, *, rtol: float = 0.05, z: float = 4.0) -> Result:
    """`run(dt)` returns a scalar at a fixed physical time, or (value, standard_error) for a Monte Carlo estimate.

    Give at least three steps. PASS if every value is within `rtol` of the finest one (plus `z` standard errors), or
    if the changes between neighbouring steps shrink. FAIL if they do not shrink, and report value ~ dt^k.
    Choose steps small enough that a correct code is already converging; a value at dt = 1 may be far from it.
    """
    dts = sorted((float(d) for d in dts), reverse=True)
    if len(dts) < 3:
        raise ValueError("check_step_independence needs at least three time steps")
    if not all(np.isfinite(d) and d > 0 for d in dts) or len(set(dts)) < len(dts):
        # [1, 1, 1] ran one step three times and passed as "does not depend on the time step" (Codex review)
        raise ValueError(f"the time steps must be different, positive and finite; got {dts}")
    vals, errs = [], []
    for dt in dts:
        out = run(dt)
        v, e = out if isinstance(out, (tuple, list)) else (out, 0.0)
        vals.append(float(v))
        errs.append(float(e))
    vals, errs = np.array(vals), np.array(errs)
    shown = ", ".join(f"{v:.4g} at dt={d:g}" for v, d in zip(vals, dts))
    if not np.all(np.isfinite(vals)):
        return Result(FAIL, f"the quantity is not finite for some time steps: {shown}")
    if not (np.all(np.isfinite(errs)) and np.all(errs >= 0)):
        # infinite error bars made every margin infinite, so values doubling at each step passed
        return Result(INCONCLUSIVE, f"the standard errors must be finite and not negative, got"
                                    f" {', '.join(f'{e:g}' for e in errs)}; nothing can be concluded: {shown}")
    margin = rtol * abs(vals[-1]) + z * np.hypot(errs, errs[-1])
    if np.all(np.abs(vals - vals[-1]) <= margin):
        return Result(PASS, f"the quantity does not depend on the time step within {rtol:g} relative: {shown}")
    changes = np.abs(np.diff(vals))
    noise = z * np.hypot(errs[:-1], errs[1:])
    if changes[-1] <= changes[0] + noise[0] + noise[-1] and changes[-1] < changes[0]:
        # settling towards zero is not settling: a value proportional to dt or sqrt(dt) (an extra factor of the
        # step) shrinks too. Fit v = L + C dt^k to the last three values and require k > 0 and L away from 0.
        fit = _fit_power(dts[-3:], vals[-3:])
        if fit is None:
            # the changes shrank, but no single power of dt fits: closer steps alone make smaller changes
            return Result(INCONCLUSIVE, f"the changes shrink ({changes[0]:.3g} -> {changes[-1]:.3g}) but the last three"
                                        f" values follow no single power of dt, so whether they settle cannot be told:"
                                        f" {shown}. Use steps that halve, or more of them")
        limit, power = fit
        if power < 0:
            return Result(FAIL, f"the quantity at a fixed physical time grows as dt shrinks (like dt^{power:.2f} over the"
                                f" last three steps; the changes looked smaller only because the steps are closer):"
                                f" {shown}. A rate or velocity used without its factor of dt gives a negative power")
        if abs(limit) < 0.05 * np.max(np.abs(vals)):
            if np.any(errs) and changes[0] <= noise[0]:
                return Result(INCONCLUSIVE, f"the extrapolated limit ({limit:.3g}) is near zero, but the changes"
                                            f" are within the statistical noise: {shown}. Use more samples or a"
                                            " wider range of steps")
            k = _power(dts, np.abs(vals)) if np.all(vals != 0) else float("nan")
            return Result(FAIL, f"the quantity goes to zero as dt shrinks (extrapolated limit {limit:.3g},"
                                f" behaves like dt^{k:.2f}): {shown}. A quantity at a fixed physical time should"
                                " settle at a nonzero value; an extra factor of dt gives this. If its true value"
                                " is zero, this check does not apply")
        return Result(PASS, f"the quantity settles as the time step shrinks (change {changes[0]:.3g} -> {changes[-1]:.3g},"
                            f" extrapolated limit {limit:.4g}): {shown}")
    if np.all(vals != 0):
        k = _power(dts, np.abs(vals))
        return Result(FAIL, f"the quantity at a fixed physical time does not settle as dt shrinks: {shown}; it behaves"
                            f" like dt^{k:.2f}. A rate or velocity used without its factor of dt gives a negative power")
    return Result(FAIL, f"the quantity at a fixed physical time does not settle as dt shrinks: {shown}")


def check_tolerance_response(run, tols, *, min_slope: float = 0.5, floor: float = 0.0) -> Result:
    """`run(tol)` returns the solver's error against an exact solution at that tolerance.

    Give tolerances spanning at least three decades. FAIL if error ~ tol^s with s below `min_slope` (a correct adaptive
    solver of order p has s near p/(p+1) or above). The error must come from time stepping only, so use a problem the
    spatial scheme solves exactly, such as u = x sin t with u_t = u_xx + x cos t, u(0,t) = 0, u(1,t) = sin t.
    Errors at or below `floor` (round-off, or a known spatial error) are left out of the fit.
    """
    tols = sorted(float(t) for t in tols)
    if len(tols) < 3 or tols[-1] / tols[0] < 1e3:
        raise ValueError("check_tolerance_response needs at least three tolerances spanning three decades")
    errs = np.array([abs(float(run(t))) for t in tols])
    shown = ", ".join(f"{e:.3g} at tol={t:g}" for e, t in zip(errs, tols))
    if not np.all(np.isfinite(errs)):
        return Result(FAIL, f"the error is not finite for some tolerances: {shown}")
    use = errs > floor
    if use.sum() < 3 or tols[np.nonzero(use)[0][-1]] / tols[np.nonzero(use)[0][0]] < 1e2:
        return Result(INCONCLUSIVE, f"too few errors above the floor {floor:g} to fit a slope: {shown}")
    s = _power(np.array(tols)[use], errs[use])
    if s < min_slope:
        return Result(FAIL, f"the error barely follows the tolerance: {shown}; error ~ tol^{s:.2f}, below {min_slope:g}."
                            " Something the error estimate cannot see limits the accuracy, for example a boundary"
                            " value not updated during the Runge-Kutta stages")
    return Result(PASS, f"the error follows the tolerance as tol^{s:.2f}: {shown}")
