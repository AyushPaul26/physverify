"""check_order_mc: synthetic noise with a known order, and geometric Brownian motion with an exact solution."""

import numpy as np
import pytest

from physverify.order import check_order_mc


@pytest.mark.parametrize("level", [0.5, 1.0, 0.0, 1.5, float("nan")])
def test_level_outside_the_open_interval_is_refused(level):
    with pytest.raises(ValueError, match="level"):
        check_order_mc([0.1, 0.05, 0.025], [1, 0.5, 0.25], [0.01, 0.01, 0.01], 1, level=level)


def test_interval_width_follows_the_level():
    """z = 2.576 at 99% and 1.960 at 95% (the normal quantile of 0.995 and 0.975)."""
    hs, e = [0.1, 0.05, 0.025, 0.0125], [1.0, 0.52, 0.24, 0.13]
    s = [0.2 * x for x in e]  # wide intervals, so the 3 digits in the message are enough
    widths = {}
    for level in (0.95, 0.99):
        msg = check_order_mc(hs, e, s, 1, level=level).message
        lo, hi = (float(v) for v in msg.split("interval [")[1].split("]")[0].split(", "))
        widths[level] = hi - lo
    assert abs(widths[0.99] / widths[0.95] - 2.5758 / 1.9600) < 0.01


def _rates(true, claim, noise, n_h, runs, seed):
    rng = np.random.default_rng(seed)
    hs = 0.1 / 2.0 ** np.arange(n_h)
    out = {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0}
    for _ in range(runs):
        e = np.abs(hs**true * (1 + noise * rng.standard_normal(n_h)))
        out[check_order_mc(hs, e, noise * hs**true, claim).status] += 1
    return out


def test_false_alarms_and_power_on_synthetic_noise():
    assert _rates(1.0, 1.0, 0.1, 4, 2000, 1)["FAIL"] == 0
    edge = _rates(0.7, 1.0, 0.1, 4, 2000, 2)  # the true order on the edge of the band
    assert edge["FAIL"] <= 20  # 1%; the 99% interval allows 0.5%
    low = _rates(0.5, 1.0, 0.1, 6, 2000, 3)
    assert low["PASS"] == 0 and low["FAIL"] >= 1900


def _gbm_errors(scheme, ns, paths=4000, seed=0, mu=0.5, sigma=0.8, t_end=1.0, x0=1.0):
    """Strong error E|X_N - X(T)| for geometric Brownian motion, exact X(T) = x0 exp((mu - sigma^2/2) T + sigma W(T)).

    New Brownian paths for every step size, as check_order_mc assumes; within one path the scheme and the exact
    solution share the increments (issue #120)."""
    rng = np.random.default_rng(seed)
    hs, errs, ses = [], [], []
    for n in ns:
        h = t_end / n
        dw = rng.standard_normal((paths, n)) * np.sqrt(h)
        exact = x0 * np.exp((mu - 0.5 * sigma**2) * t_end + sigma * dw.sum(axis=1))
        x = np.full(paths, x0)
        for k in range(n):
            step = mu * x * h + sigma * x * dw[:, k]
            if scheme in ("milstein", "milstein_bug"):
                factor = 0.5 if scheme == "milstein" else 0.25  # bug: half the correction
                step += factor * sigma**2 * x * (dw[:, k] ** 2 - h)
            x = x + step
        d = np.abs(x - exact)
        hs.append(h)
        errs.append(d.mean())
        ses.append(d.std(ddof=1) / np.sqrt(paths))
    return hs, errs, ses


@pytest.mark.parametrize("scheme,order", [("euler", 0.5), ("milstein", 1.0)])
def test_gbm_strong_order(scheme, order):
    hs, e, s = _gbm_errors(scheme, (8, 16, 32, 64, 128, 256))
    r = check_order_mc(hs, e, s, order, tol=0.2)
    assert r.status == "PASS", r.message


def test_gbm_milstein_with_half_the_correction_fails():
    hs, e, s = _gbm_errors("milstein_bug", (8, 16, 32, 64, 128, 256))
    r = check_order_mc(hs, e, s, 1.0, tol=0.2)
    assert r.status == "FAIL", r.message


def test_unusable_input():
    assert check_order_mc([0.1, 0.05], [1, 0.5], [0.1, 0.1], 1).status == "INCONCLUSIVE"
    assert check_order_mc([0.1, 0.05, 0.025], [1, 0.5, 0.0], [0.1, 0.1, 0.1], 1).status == "INCONCLUSIVE"
    assert check_order_mc([0.1, 0.05, 0.025], [1, 0.5, np.nan], [0.1, 0.1, 0.1], 1).status == "FAIL"
    assert check_order_mc([0.1, 0.05, 0.025], [1, 0.5], [0.1, 0.1, 0.1], 1).status == "INCONCLUSIVE"
