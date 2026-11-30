"""Method of Manufactured Solutions for systems of ODEs.

You pick a smooth function u(t). Substituting it into an *independent*
reference operator f_ref leaves a residual s(t) = u'(t) - f_ref(t, u(t)).
The code under test is then run on  y' = f_test(t, y) + s(t).  If f_test
agrees with f_ref, u(t) is its exact solution and the error must shrink at the
scheme's design order. If f_test differs, the error stops shrinking.

Two points that are easy to get wrong:

* The reference operator must be written independently of the code under
  test. If s(t) is built from the code's own right-hand side, a wrong
  right-hand side passes.
* The error is measured at a fixed final time, so the code must be driven for
  an exact number of steps; see the `integrate` contract below.

The `integrate` contract used throughout:

    integrate(source, y0, t_end, n_steps) -> state at t_end

`source(t)` returns the additive forcing (a vector, or 0.0). The adapter for a
given code decides how to inject it.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np

from .checks import OrderResult, within_budget
from .order import check_order


def zero_source(t):
    return 0.0


def complex_step_derivative(u: Callable, t: float, h: float = 1e-30) -> np.ndarray:
    """du/dt to machine precision, for u written with NumPy functions of t.

    u must accept a complex t and avoid abs(), max() and similar non-analytic
    operations.
    """
    cs = np.imag(np.asarray(u(t + 1j * h), dtype=complex)) / h
    # u that drops the imaginary part (abs(), a float array, max()) silently gives 0; compare with a central difference
    d = 1e-6 * max(1.0, abs(t))
    fd = (np.asarray(u(t + d), dtype=float) - np.asarray(u(t - d), dtype=float)) / (2 * d)
    if not np.allclose(cs, fd, rtol=1e-4, atol=1e-6 * max(1.0, float(np.max(np.abs(fd), initial=0.0)))):
        raise ValueError("the complex-step derivative of the manufactured solution disagrees with a finite difference"
                         f" at t={t:g}: u probably uses abs(), max() or a float array, which drop the complex part."
                         " Rewrite u with NumPy functions of t, or pass du explicitly")
    return cs


class ManufacturedODE:
    def __init__(self, u: Callable, rhs_ref: Callable, du: Callable | None = None):
        self._u = u
        self.rhs_ref = rhs_ref
        self._du = du

    def value(self, t: float) -> np.ndarray:
        return np.asarray(self._u(t), dtype=float)

    def derivative(self, t: float) -> np.ndarray:
        if self._du is not None:
            return np.asarray(self._du(t), dtype=float)
        return complex_step_derivative(self._u, t)

    def forcing(self, t: float) -> np.ndarray:
        return self.derivative(t) - np.asarray(self.rhs_ref(t, self.value(t)), dtype=float)


def max_abs_error(a, b) -> float:
    with np.errstate(all="ignore"):
        a, b = np.asarray(a), np.asarray(b)
        if np.iscomplexobj(a) or np.iscomplexobj(b):  # the size of a complex difference, not of its real part
            return float(np.max(np.abs(a.astype(complex) - b.astype(complex))))
        return float(np.max(np.abs(a.astype(float) - b.astype(float))))


def _same_state_shape(got: tuple, want: tuple) -> bool:
    """Equal shapes, or the same values with length-1 axes dropped (a scalar state returned as [x])."""
    if got == want:
        return True
    return int(np.prod(got)) == int(np.prod(want)) and tuple(d for d in got if d != 1) == tuple(d for d in want if d != 1)


def call_solver(integrate: Callable, source, y0, t_end, n, like=None) -> np.ndarray:
    """Run `integrate(source, y0, t_end, n)` on a fresh copy of `y0` and check what came back.

    The copy means a solver that updates its state in place (`y += h * f(t, y); return y`) cannot change the
    caller's `y0` or the start of the next resolution (issue #117). The returned state must have the shape of
    `like` (by default `y0`): a solver that returns 1 component of a 2-equation system was compared by
    broadcasting and reported EXACT. Raises ValueError naming both shapes; the check then reports ERROR.
    """
    out = np.asarray(integrate(source, copy.deepcopy(y0), t_end, n))
    want = np.shape(y0 if like is None else like)
    if not _same_state_shape(out.shape, want):
        raise ValueError(f"the solver returned a state of shape {out.shape} for {n} steps; expected {want}, "
                         "the shape of the reference state")
    return out.reshape(want)  # [x] for x: compared value by value, never broadcast against each other


def mms_order_study(
    integrate: Callable,
    mms: ManufacturedODE,
    t_end: float,
    ns,
    expected_order: float,
    **order_kwargs,
) -> OrderResult:
    """Run `integrate` with the manufactured forcing at several step counts."""
    y0 = mms.value(0.0)
    y_exact = mms.value(t_end)
    order_kwargs.setdefault("scale", float(np.max(np.abs(y_exact))))
    hs, errs = [], []
    for n in within_budget(ns):
        y_end = call_solver(integrate, mms.forcing, y0, t_end, n, like=y_exact)
        hs.append(t_end / n)
        errs.append(max_abs_error(y_end, y_exact))
    return check_order(hs, errs, expected_order, **order_kwargs)


def mms_trajectory_study(
    integrate_trajectory: Callable,
    mms: ManufacturedODE,
    t_end: float,
    ns,
    expected_order: float,
    **order_kwargs,
) -> OrderResult:
    """Like `mms_order_study`, but the error is the largest one over the whole run.

    `integrate_trajectory(source, y0, t_end, n_steps)` returns the n_steps + 1
    states at t_k = k * t_end / n_steps, starting with y0. A code whose error
    happens to cancel at the final time, or which goes wrong part way through
    and recovers, is caught here and not by the final-state check.
    """
    y0 = mms.value(0.0)
    hs, errs, scale = [], [], 0.0
    for n in within_budget(ns):
        times = np.linspace(0.0, t_end, n + 1)
        exact = np.array([mms.value(t) for t in times])
        states = np.asarray(integrate_trajectory(mms.forcing, copy.deepcopy(y0), t_end, n))
        states = states.astype(complex if np.iscomplexobj(states) else float)  # float() dropped an imaginary part
        if states.ndim == 0 or states.shape[0] != n + 1:
            got = states.shape[0] if states.ndim else 0
            raise ValueError(f"integrate_trajectory returned {got} states for {n} steps; expected {n + 1}")
        if not _same_state_shape(states.shape, exact.shape):
            raise ValueError(f"integrate_trajectory returned shape {states.shape} for {n} steps; expected {exact.shape}")
        states = states.reshape(exact.shape)  # (n+1, 1) against (n+1,) would broadcast to compare different times
        scale = max(scale, float(np.max(np.abs(exact))))
        hs.append(t_end / n)
        errs.append(max_abs_error(states, exact))
    order_kwargs.setdefault("scale", scale)
    return check_order(hs, errs, expected_order, **order_kwargs)
