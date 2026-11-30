"""Energy drift over the whole run, check_order input checks and low orders, Heisenberg limits (issue #119)."""

import math

import numpy as np
import pytest

from physverify.checks import FAIL, PASS
from physverify.heat import check_laplacian
from physverify.longtime import check_energy_drift
from physverify.order import check_order
from physverify.references import heisenberg_open_chain

T = np.linspace(0.0, 1000.0, 4097)


@pytest.mark.parametrize("where", [1, 2, 100, 4000])  # before, at the start of, inside and after the first window
def test_an_energy_spike_anywhere_in_the_run_fails(where):
    q = np.ones_like(T)
    q[where] = 10.0
    r = check_energy_drift(T, q)
    assert r.status == FAIL, r.message


def test_energy_conserved_to_round_off_still_passes():
    q = 1.0 + 1e-16 * np.sin(T)
    r = check_energy_drift(T, q)
    assert r.status == PASS and "round-off" in r.message, r.message


def test_leapfrog_pendulum_is_bounded_and_explicit_euler_drifts():
    """Pendulum theta'' = -sin theta, energy 1/2 w^2 - cos theta: leapfrog's error stays bounded, explicit Euler's grows."""
    def run(leapfrog, h=0.1, n=20000):
        th, w, out = 1.0, 0.0, []
        for _ in range(n):
            if leapfrog:
                w -= 0.5 * h * math.sin(th)
                th += h * w
                w -= 0.5 * h * math.sin(th)
            else:
                th, w = th + h * w, w - h * math.sin(th)
            out.append(0.5 * w * w - math.cos(th))
        return h * np.arange(1, n + 1), np.array(out)

    assert check_energy_drift(*run(True)).status == PASS
    assert check_energy_drift(*run(False)).status == FAIL


@pytest.mark.parametrize("t", [np.r_[T[:10], np.nan, T[11:]], T[::-1], np.r_[0.0, T[:-1]]])
def test_a_time_axis_with_nan_or_not_increasing_is_refused(t):
    with pytest.raises(ValueError, match="finite and increasing"):
        check_energy_drift(t, np.ones_like(t))


H = 2.0 ** -np.arange(1, 7)


@pytest.mark.parametrize("kw", [dict(floor=np.nan), dict(floor=-1.0), dict(expected=np.nan), dict(expected=0.0),
                                dict(expected=-1.0), dict(expected=np.inf)])
def test_check_order_refuses_nan_or_meaningless_settings(kw):
    args = dict(expected=1.0) | kw
    with pytest.raises(ValueError):
        check_order(H, H, **args)


@pytest.mark.parametrize("p", [0.25, 0.5, 1.0, 2.0, 4.0])
def test_exact_power_law_errors_pass_at_their_order(p):
    r = check_order(H, 0.1 * H**p, p, tol=0.01)
    assert r.status == PASS and abs(r.fitted - p) < 1e-9, r.message


def test_a_real_plateau_still_fails_for_a_low_claimed_order():
    r = check_order(H, np.r_[0.1 * H[:3] ** 0.25, np.full(3, 0.1 * H[2] ** 0.25)], 0.25)
    assert r.status == FAIL and "does not decrease" in r.message, r.message
    assert check_order(H, np.full(6, 0.3), 1.0).status == FAIL  # control, unchanged


def test_heisenberg_chain_limits():
    for N in (2, 4, 64):
        r = heisenberg_open_chain(N, 0.0, 1.0)  # no coupling: no energy, no specific heat
        assert r == {"e": 0.0, "c": 0.0}
        cold = heisenberg_open_chain(N, 1.0, 1e-3)  # each bond aligned: e -> -J (N-1)/N, c -> (N-1)/N (equipartition)
        assert math.isclose(cold["c"], (N - 1) / N, rel_tol=1e-12)
        assert math.isclose(cold["e"], -(N - 1) / N * (1 - 1e-3), rel_tol=1e-9)
    hot = heisenberg_open_chain(4, 1e-5, 1.0)  # high T: c ~ (N-1)/N b^2 / 3
    assert math.isclose(hot["c"], 0.75 * 1e-10 / 3, rel_tol=1e-6)
    b = 1.7  # unchanged away from the limits: 1 - b^2 / sinh^2 b
    assert math.isclose(heisenberg_open_chain(5, b, 1.0)["c"], 0.8 * (1 - b * b / math.sinh(b) ** 2), rel_tol=1e-14)
    assert heisenberg_open_chain(4, -1.0, 1e-3)["c"] == heisenberg_open_chain(4, 1.0, 1e-3)["c"]  # antiferromagnet
    with pytest.raises(ValueError):
        heisenberg_open_chain(4, 1.0, 0.0)


def laplacian_neumann_2d(u, h):
    p = np.pad(u, 1, mode="reflect")
    return (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4 * u) / h**2


def moving_bug(u, h):
    """Largest error at the centre on coarse grids (100) and at a corner on fine ones (0.05 / h^2 > 100 once n > 44)."""
    out = laplacian_neumann_2d(u, h)
    out[u.shape[0] // 2, u.shape[1] // 2] += 100.0
    out[0, 0] += 0.05 / h**2
    return out


def test_heat_diagnostics_name_the_finest_grid_whatever_the_order_of_ns():
    for ns in ((8, 16, 64), (64, 16, 8)):
        r = check_laplacian(moving_bug, 2, "neumann", ns=ns)
        assert "corner node (0, 0)" in r.message, r.message
