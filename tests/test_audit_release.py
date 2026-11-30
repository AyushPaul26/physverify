"""Regression tests for the false verdicts found in the 0.10.0 pre-release audit (each reproduced before the fix)."""

import json
import subprocess
import sys

import numpy as np
import pytest


def test_json_stdout_survives_native_writes(tmp_path):
    """Code that writes to file descriptor 1 directly (a C library, a child process) must not break --json -."""
    (tmp_path / "verify_s.py").write_text(
        "import os\nos.write(1, b'native output\\n')\n"
        "from physverify import Check, Result\n"
        "def checks():\n    return [Check('limit', 'one', lambda: Result('PASS', 'ok'))]\n")
    out = subprocess.run([sys.executable, "-m", "physverify", "run", "verify_s.py", "--json", "-"],
                         cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0
    assert json.loads(out.stdout)["checks"][0]["status"] == "PASS"
    assert "native output" in out.stderr


def test_nan_at_one_theta_is_not_hidden_by_later_points():
    from physverify.butcher import check_dense_output, dense_order

    w = lambda t: [np.nan if t == 0.5 else t]  # noqa: E731
    assert not check_dense_output([[0]], w, claimed=1).ok
    assert dense_order([[0]], w) == 0


def test_a_stage_feeding_another_is_not_dropped_as_fsal():
    from physverify.butcher import compare_tableau

    assert not compare_tableau([[0.5, 1], [1, 0]], [1, 0], "implicit_midpoint").ok
    assert compare_tableau([[0.5]], [1], "implicit_midpoint").ok
    dp = [[0] * 7, [1 / 5] + [0] * 6, [3 / 40, 9 / 40] + [0] * 5, [44 / 45, -56 / 15, 32 / 9] + [0] * 4,
          [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0, 0, 0],
          [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0, 0]]
    b = [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]
    assert compare_tableau(dp + [b + [0]], b + [0], "dormand_prince_5_4").ok  # FSAL stored: still matches
    assert compare_tableau([row[:6] for row in dp[:6]], b, "dormand_prince_5_4").ok  # FSAL left out


def test_time_grid_at_a_large_origin():
    from physverify.studies import time_grid_check

    assert time_grid_check(lambda n: [1e9] * (n + 1), 1e9, 1e9 + 0.5, [4]).status == "FAIL"
    assert time_grid_check(lambda n: 1e9 + np.arange(n + 1) * (0.5 / n), 1e9, 1e9 + 0.5, [4]).ok
    assert time_grid_check(lambda n: np.linspace(1e9, 1e9 + 1e-6, n + 1), 1e9, 1e9 + 1e-6, [4]).status == "INCONCLUSIVE"


def test_backward_study_checks_shape_and_copies_the_start():
    from physverify.mms import ManufacturedODE
    from physverify.studies import backward_mms_study

    m2 = ManufacturedODE(lambda t: np.array([t * t, 1 + t * t]), lambda t, y: 2 * t, du=lambda t: np.array([2 * t] * 2))
    with pytest.raises(ValueError, match="shape"):
        backward_mms_study(lambda *a: np.array([[0, 1], [0, 1]]), m2, 1, [4, 8, 16], 2)
    m1 = ManufacturedODE(lambda t: np.array([t * t]), lambda t, y: 2 * t, du=lambda t: np.array([2 * t]))
    r = backward_mms_study(lambda s, y, T, n: np.subtract(y, T * T, out=y), m1, 1, [4, 8, 16], 2)
    assert r.status == "EXACT"


def test_trajectory_column_of_scalar_states_is_not_broadcast():
    from physverify.mms import ManufacturedODE, mms_trajectory_study

    m = ManufacturedODE(lambda t: t * t, lambda t, y: 2 * t, du=lambda t: 2 * t)
    r = mms_trajectory_study(lambda s, y, T, n: (np.linspace(0, T, n + 1) ** 2)[:, None], m, 1, [4, 8, 16], 2)
    assert r.status == "EXACT"


def test_complex_errors_keep_their_size():
    from physverify import check_order
    from physverify.order import check_exact

    e = np.array([1j, 2j])
    assert check_exact([1, 0.5], e).status == "FAIL"
    assert check_order([1, 0.5], e, 2).status == "FAIL"


def test_complex_heat_output_is_rejected():
    from physverify.heat import check_source_balance

    assert check_source_balance(lambda p, n: np.full_like(p.u0, 0.1 + 1j, dtype=complex), 2).status == "FAIL"


def test_dirichlet_laplacian_may_leave_boundary_undefined():
    from physverify.heat import check_laplacian

    def lap(u, h):
        v = np.full_like(u, np.nan)
        v[1:-1, 1:-1] = (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4 * u[1:-1, 1:-1]) / h**2
        return v

    assert check_laplacian(lap, 2, "dirichlet").ok
    assert not check_laplacian(lap, 2, "neumann").ok  # there the boundary is compared


def test_nullspace_with_nan_scale_estimate():
    from physverify.operators import check_nullspace

    with np.errstate(invalid="ignore"):
        assert not check_nullspace(lambda u: np.sqrt(u), 5).ok


def test_in_place_functions_do_not_change_the_reference():
    from physverify.identities import check_agree, check_roundtrip

    a = lambda x: np.add(x, 1, out=x)  # noqa: E731
    b = lambda x: x  # noqa: E731
    assert not check_roundtrip(a, b, [np.array([0.0])]).ok
    assert not check_agree(a, b, [np.array([0.0])]).ok


def test_large_integers_are_subtracted_exactly():
    from physverify.identities import check_identity
    from physverify.longtime import check_energy_drift
    from physverify.quantities import compare_quantities

    assert not compare_quantities(2**53, 2**53 + 1, rtol=0, atol=0.25).ok
    assert compare_quantities(2**53, 2**53 + 1, rtol=0, atol=1).ok
    assert not check_identity([("count", 2**53, 2**53 + 1)], rtol=0, atol=0).ok
    assert check_identity([("count", 2**53, 2**53)], rtol=0, atol=0).ok
    q = np.full(4096, 2**53, dtype=np.int64)
    q[1:] += 1
    assert check_energy_drift(np.arange(q.size), q, qscale=1).status == "FAIL"


def test_rational_stencil_is_checked_exactly():
    from fractions import Fraction

    from physverify.stencils import check_stencil

    assert not check_stencil([0, 1], [-1 + Fraction(1, 10**12), 1], 1, claimed=1).ok
    assert not check_stencil([-1, 1], [-1, 1 + Fraction(1, 10**12)], 1, divisor=2).ok
    assert check_stencil([-1, 0, 1], [-1, 0, 1], 1, claimed=2, divisor=2).ok


def test_step_independence_with_unequal_ratios_and_infinite_errors():
    from physverify.steps import check_step_independence

    assert check_step_independence(lambda h: h, [1, 0.5, 0.4]).status == "FAIL"
    assert check_step_independence(lambda h: 1 + h, [1, 0.5, 0.4]).ok
    assert check_step_independence(lambda h: (1 / h, np.inf), [1, 0.5, 0.25]).status == "INCONCLUSIVE"


def test_nan_order_band_is_rejected():
    from physverify import check_order

    with pytest.raises(ValueError, match="tol_low"):
        check_order([1, 0.5, 0.25], [1, 0.5, 0.25], 4, tol_low=np.nan)


def test_no_evidence_is_not_a_pass():
    from physverify.identities import vary_one
    from physverify.stochastic.ito import check_ito_integrals

    assert check_ito_integrals(lambda p: (np.empty((10, 0)), np.empty((10, 0, 0)), None)).status == "INCONCLUSIVE"
    assert vary_one(lambda x: ([], []), {"x": 1}, {"x": 2}).status == "INCONCLUSIVE"
    assert vary_one(lambda x: ([1.0], [1.0]) if x == 1 else ([], []), {"x": 1}, {"x": 2}).status == "INCONCLUSIVE"


def test_heisenberg_heat_capacity_at_small_coupling():
    from physverify.references import heisenberg_open_chain

    assert heisenberg_open_chain(2, 1e-9, 1)["c"] == pytest.approx(1e-18 / 6, rel=1e-12, abs=0)
    b = 0.3
    assert heisenberg_open_chain(3, b, 1)["c"] == pytest.approx(2 / 3 * (1 - (b / np.sinh(b)) ** 2), rel=1e-13)


def test_bridge_writes_integers_exactly():
    from physverify.bridge import command

    run = command([sys.executable, "-c", "from decimal import Decimal;import sys;print(Decimal(sys.argv[1])-2**53)",
                   "{x}"])
    assert run(x=[2**53 + 1])[0] == 1.0


# --- second round: the recheck of 83b685c ---------------------------------------------------------------


def test_json_stdout_survives_buffered_and_exit_time_output(tmp_path):
    """Text left in sys.__stdout__'s buffer and an atexit print both reached stdout around the JSON."""
    (tmp_path / "verify_s.py").write_text(
        "import atexit, sys\natexit.register(print, 'late output')\nsys.__stdout__.write('buffered output')\n"
        "from physverify import Check, Result\n"
        "def checks():\n    return [Check('limit', 'one', lambda: Result('PASS', 'ok'))]\n")
    out = subprocess.run([sys.executable, "-m", "physverify", "run", "verify_s.py", "--json", "-"],
                         cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0
    assert json.loads(out.stdout)["checks"][0]["status"] == "PASS"
    assert "late output" in out.stderr and "buffered output" in out.stderr


def test_complex_trajectory_keeps_its_imaginary_part():
    from physverify.mms import ManufacturedODE, mms_trajectory_study

    m = ManufacturedODE(lambda t: t * t, lambda t, y: 2 * t, du=lambda t: 2 * t)
    r = mms_trajectory_study(lambda s, y, T, n: np.linspace(0, T, n + 1) ** 2 + 1j, m, 1, [4, 8, 16], 2)
    assert r.status == "FAIL"


def test_agree_with_a_shared_output_buffer():
    from physverify.identities import check_agree

    buf = np.zeros(1)

    def first(x):
        buf[:] = x + 1
        return buf

    def second(x):
        buf[:] = x
        return buf

    assert not check_agree(first, second, [np.array([0.0])]).ok


def test_step_independence_divergence_and_time_unit():
    from physverify.steps import check_step_independence

    assert check_step_independence(lambda h: 1 / h, [1, 0.5, 0.49]).status == "FAIL"
    for unit in (1e-8, 1.0, 1e8):  # the verdict must not depend on the time unit
        steps = [unit, 0.5 * unit, 0.4 * unit]
        assert check_step_independence(lambda h: h, steps).status == "FAIL"
        assert check_step_independence(lambda h, u=unit: 1 + h / u, steps).ok


def test_integer_tolerance_and_mixed_integer_float_are_exact():
    from physverify.identities import check_identity
    from physverify.quantities import compare_quantities

    e = 2**53 + 3
    assert not compare_quantities(2 * e + 1, e, rtol=1, atol=0).ok
    assert not check_identity([("c", 2 * e + 1, e)], rtol=1, atol=0).ok
    assert compare_quantities(2 * e, e, rtol=1, atol=0).ok
    assert not compare_quantities(2**53 + 1, float(2**53), rtol=0, atol=0).ok
    assert not check_identity([("c", 2**53 + 1, float(2**53))], rtol=0, atol=0).ok
    assert check_identity([("c", 2**53, float(2**53))], rtol=0, atol=0).ok


def test_numpy_integer_offsets_keep_a_rational_stencil_exact():
    from fractions import Fraction

    from physverify.stencils import check_stencil

    assert not check_stencil(np.array([0, 1]), [-1 + Fraction(1, 10**12), 1], 1, claimed=1).ok
    assert check_stencil(np.array([-1, 0, 1]), np.array([1, -2, 1]), 2, claimed=2).ok


def test_exact_tableau_comparison_keeps_small_couplings():
    from physverify.butcher import compare_tableau

    assert not compare_tableau([[0.5, 1e-15], [1, 0]], [1, 0], "implicit_midpoint", tol=0).ok


def test_real_field_stored_as_complex_is_accepted():
    from physverify.heat import check_source_balance

    assert check_source_balance(lambda p, n: np.full_like(p.u0, 0.1, dtype=complex), 2).ok
    assert not check_source_balance(lambda p, n: np.full_like(p.u0, 0.1 + 1j, dtype=complex), 2).ok


def test_time_grid_near_zero_is_resolved():
    from physverify.studies import time_grid_check

    assert time_grid_check(lambda n: [0, 2**-50], 0, 2**-50, [1]).ok
    assert not time_grid_check(lambda n: [0, 0], 0, 2**-50, [1]).ok


def test_deprecation_messages_name_the_release():
    from physverify.agent import DEPRECATION
    from physverify.probes import deprecation_message

    assert "removal in 0.11.0" in DEPRECATION
    assert "removal in 0.11.0" in deprecation_message(["edges"])
