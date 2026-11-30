"""Regression tests for the false results found in the second outside review (2026-11-30).

Each reference is from the mathematics, not the code: [[127]] is not unitary (127^2 != 1); 2**53 and
2**53 + 1 are different integers; a NaN moment or segment length is no reference at all; three runs at one
step size say nothing about how the result depends on the step.
"""

from math import nan

import numpy as np
import pytest

from physverify.identities import check_unitary
from physverify.operators import check_path
from physverify.quantities import compare_quantities
from physverify.stencils import check_quadrature
from physverify.steps import check_step_independence


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.uint8, np.int64])
def test_integer_matrix_is_not_unitary_by_overflow(dtype):
    assert check_unitary(np.array([[127]], dtype=dtype)).status == "FAIL"
    assert check_unitary(np.array([[0, 1], [1, 0]], dtype=dtype)).status == "PASS"  # a permutation is unitary


def test_exact_comparison_of_integers():
    assert compare_quantities(2**53, 2**53 + 1, rtol=0, atol=0).status == "FAIL"
    assert compare_quantities(2**70, 2**70 + 1, rtol=0, atol=0).status == "FAIL"
    assert compare_quantities(np.array([3, 4]), [3, 4], rtol=0, atol=0).status == "PASS"
    assert compare_quantities(2**53, 2**53, rtol=0, atol=0).status == "PASS"


def test_quadrature_with_nan_moments_fails():
    # midpoint rule on [-1, 1]: one node at 0 with weight 2, exact to degree 1
    assert check_quadrature([0.0], [2.0], claimed=1).status == "PASS"
    assert check_quadrature([0.0], [2.0], claimed=4, moments=lambda k: nan).status == "FAIL"
    assert check_quadrature([0.0], [2.0], claimed=1, moments=lambda k: nan if k == 2 else (2.0 if k == 0 else 0.0)
                            ).status == "FAIL"


def test_path_with_nan_or_negative_lengths_fails():
    square = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
    assert check_path(square, segment_lengths=1.0, closed=True).status == "PASS"
    assert check_path(square, segment_lengths=nan, closed=True).status == "FAIL"
    assert check_path(square, segment_lengths=[1, 1, nan, 1], closed=True).status == "FAIL"
    assert check_path(square, segment_lengths=-1.0, closed=True).status == "FAIL"


@pytest.mark.parametrize("dts", [[1, 1, 1], [0.1, 0.05, 0.05], [0.1, 0.05, 0.0], [0.1, 0.05, -0.02], [0.1, 0.05, nan]])
def test_step_independence_needs_distinct_positive_steps(dts):
    with pytest.raises(ValueError, match="different, positive and finite"):
        check_step_independence(lambda dt: 1.0, dts)
