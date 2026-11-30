"""A PASS needs evidence: at least one compared value, and every value finite (issue #118).

Each group has the outside review's case next to a valid control that must still pass.
"""

import numpy as np
import pytest

from physverify.butcher import check_dense_output, check_rosenbrock, dense_order
from physverify.checks import FAIL, INCONCLUSIVE, PASS, as_numbers, no_evidence
from physverify.identities import check_identity, check_unitary
from physverify.operators import check_force_gradient, check_nullspace, check_path
from physverify.quantities import compare_quantities
from physverify.stochastic.ito import check_ito_integrals
from physverify.studies import time_grid_check


def second_difference(u):
    out = np.zeros_like(u)
    out[1:-1] = u[:-2] - 2 * u[1:-1] + u[2:]
    return out


def test_shared_helper():
    assert no_evidence("x", [1.0, 2.0]) is None
    assert no_evidence("x", []).status == INCONCLUSIVE
    assert no_evidence("x", [1.0], [np.nan]).status == FAIL
    assert as_numbers(np.array([0], np.uint8)).dtype == float
    assert as_numbers([1 + 2j]).dtype == complex


def test_nullspace():
    assert check_nullspace(second_difference, (9,)).status == PASS  # control
    assert check_nullspace(lambda u: np.full_like(u, np.nan), (5, 5)).status == FAIL


def test_force_gradient():
    lj_u = lambda r: 4 * (r**-12 - r**-6)  # noqa: E731  Lennard-Jones, epsilon = sigma = 1
    lj_f = lambda r: 4 * (12 * r**-13 - 6 * r**-7)  # noqa: E731  F = -dU/dr
    assert check_force_gradient(lj_u, lj_f, [1.0, 1.5, 2.0]).status == PASS  # control
    assert check_force_gradient(lambda r: r * r, lambda r: np.nan, [1, 2]).status == FAIL


def test_path():
    square = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
    assert check_path(square, closed=True, segment_lengths=1).status == PASS  # control
    assert check_path([[0, 0], [np.nan, 0]], closed=True, segment_lengths=1).status == FAIL


def test_identity():
    assert check_identity([("sum", np.array([1, 2]), np.array([1, 2]))]).status == PASS  # control
    assert check_identity([("empty", np.array([]), 7.0)]).status == INCONCLUSIVE
    r = check_identity([("counts", np.array([0], np.uint8), np.array([255], np.uint8))], atol=1)
    assert r.status == FAIL and "255" in r.message  # the difference wrapped to 1 before
    assert check_identity([("counts", np.array([3], np.uint8), np.array([3], np.uint8))]).status == PASS
    assert check_identity([("phase", np.array([1 + 1e-3j]), np.array([1 + 0j]))]).status == FAIL


def test_unitary():
    rot = np.array([[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]])
    assert check_unitary(rot).status == PASS  # control
    assert check_unitary(np.stack([rot, rot.T])).status == PASS  # a stack of matrices
    r = check_unitary([[1], [0]])
    assert r.status == FAIL and "not square" in r.message


def test_time_grid():
    assert time_grid_check(lambda n: np.linspace(0, 1, n + 1), 0, 1, [2, 4, 10]).status == PASS  # control
    assert time_grid_check(lambda n: np.linspace(1, 0, n + 1), 1, 0, [2, 4]).status == PASS  # backwards
    assert time_grid_check(lambda n: [1.0] * (n + 1), 0, 1, [2, 4]).status == FAIL  # clock that never moves
    stuck = lambda n: np.r_[0.0, np.zeros(n - 1), 1.0]  # noqa: E731  right start, end and count, no steps between
    assert time_grid_check(stuck, 0, 1, [4]).status == FAIL
    assert time_grid_check(lambda n: [], 0, 1, []).status == INCONCLUSIVE


def test_ito():
    rng = np.random.default_rng(1)
    w = rng.standard_normal((20000, 1))
    i2 = ((w**2 - 1) / 2)[:, :, None]
    assert check_ito_integrals(lambda p: (w, i2, None)).status == PASS  # control (exact for one noise term)
    assert check_ito_integrals(lambda p: (np.zeros((0, 1)), np.zeros((0, 1, 1)), None)).status == INCONCLUSIVE
    assert check_ito_integrals(lambda p: (np.zeros((20, 1)), None, None)).status == INCONCLUSIVE


def test_dense_order():
    assert dense_order([[0]], lambda th: [th]) == 1  # control: forward Euler, linear interpolation
    assert dense_order([[0]], lambda th: [np.nan]) == 0
    with pytest.raises(ValueError, match="thetas is empty"):
        check_dense_output([[0]], lambda th: [th], claimed=1, thetas=[])


def test_rosenbrock_dense():
    r = check_rosenbrock([[0]], [[1]], [1], claimed=1, dense=lambda th: [th], claimed_dense=1)
    assert r.status == PASS, r.message  # control: linearly implicit Euler, linear interpolation
    with pytest.raises(ValueError, match="thetas is empty"):
        check_rosenbrock([[0]], [[1]], [1], claimed=1, dense=lambda th: [999], claimed_dense=3, thetas=[])


def test_compare_quantities():
    assert compare_quantities(np.array([1.0, 2.0]), np.array([1.0, 2.0])).status == PASS  # control
    assert compare_quantities(np.array([1 + 2j]), np.array([1 + 2j])).status == PASS  # complex control
    assert compare_quantities([], 2.0).status == INCONCLUSIVE
    assert compare_quantities(np.array([]), np.array([])).status == INCONCLUSIVE
    r = compare_quantities(np.array([1 + 100j]), np.array([1 + 0j]))
    assert r.status == FAIL and "100" in r.message
