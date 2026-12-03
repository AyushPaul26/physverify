"""check_order_mc: synthetic noise with a known order and checks for unusable inputs."""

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


def test_unusable_input():
    assert check_order_mc([0.1, 0.05], [1, 0.5], [0.1, 0.1], 1).status == "INCONCLUSIVE"
    assert check_order_mc([0.1, 0.05, 0.025], [1, 0.5, 0.0], [0.1, 0.1, 0.1], 1).status == "INCONCLUSIVE"
    assert check_order_mc([0.1, 0.05, 0.025], [1, 0.5, np.nan], [0.1, 0.1, 0.1], 1).status == "FAIL"
    assert check_order_mc([0.1, 0.05, 0.025], [1, 0.5], [0.1, 0.1, 0.1], 1).status == "INCONCLUSIVE"
