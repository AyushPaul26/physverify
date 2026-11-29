"""What the solver returned is checked before it is compared (issue #117).

Reference problem: y' = y cos t, y(0) = 1, exact y = exp(sin t) (separable; any ODE text). It depends on t, so a
wrong stage time would show; forward Euler on it is first order.
"""

import sys

import numpy as np
import pytest

from physverify.bridge import command_integrate
from physverify.checks import ERROR, FAIL, PASS, Check, run_check
from physverify.heat import check_source_balance
from physverify.mms import (
    ManufacturedODE,
    mms_order_study,
    mms_trajectory_study,
    zero_source,
)
from physverify.studies import (
    invariant_study,
    patch_study,
    reference_study,
    smoke_check,
)

NS = [16, 32, 64, 128]


def rhs(t, y):
    return y * np.cos(t)


def euler(source, y0, t_end, n):
    h, y = t_end / n, np.array(y0, dtype=float)
    for k in range(n):
        y = y + h * (rhs(k * h, y) + source(k * h))
    return y


def euler_in_place(source, y, t_end, n):
    """Correct forward Euler that updates the array it is given, as many solvers do."""
    h = t_end / n
    for k in range(n):
        y += h * (rhs(k * h, y) + source(k * h))
    return y


MANUFACTURED = ManufacturedODE(lambda t: np.array([np.exp(np.sin(t))]), rhs, du=lambda t: np.array([np.cos(t) * np.exp(np.sin(t))]))


def test_forward_euler_control_measures_order_one():
    r = reference_study(euler, rhs, np.array([1.0]), 1.0, NS, 1.0)
    assert r.status == PASS and abs(r.fitted - 1) < 0.1, r.message
    r = mms_order_study(euler, MANUFACTURED, 1.0, NS, 1.0)
    assert r.status == PASS and abs(r.fitted - 1) < 0.1, r.message


@pytest.mark.parametrize("study", ["reference", "mms", "invariant", "patch"])
def test_an_in_place_solver_gets_a_fresh_start_and_leaves_the_callers_state_alone(study):
    y0 = np.array([1.0])
    if study == "reference":
        r = reference_study(euler_in_place, rhs, y0, 1.0, NS, 1.0)
        assert r.status == PASS and abs(r.fitted - 1) < 0.1, r.message
    elif study == "mms":
        r = mms_order_study(euler_in_place, MANUFACTURED, 1.0, NS, 1.0)
        assert r.status == PASS and abs(r.fitted - 1) < 0.1, r.message
    elif study == "invariant":
        rot = lambda t, y: np.array([y[1], -y[0]])  # noqa: E731

        def rk2_in_place(source, y, t_end, n):
            h = t_end / n
            for _ in range(n):
                y += h * rot(0, y + 0.5 * h * rot(0, y))
            return y

        y0 = np.array([1.0, 0.0])
        r = invariant_study(rk2_in_place, lambda y: y @ y, y0, 1.0, NS, 2.0)
        assert r.ok, r.message
    else:
        r = patch_study(euler_in_place, rhs, y0, np.array([0.5]), 1.0, NS)
        assert r.ok, r.message
    assert y0[0] == 1.0  # was 4 on e09d51a for the reference study


def test_the_review_case_in_place_y_plus_t_squared():
    """The outside review's case: the caller's y0 went from 1 to 4 and the study FAILed."""
    y0 = np.array([1.0])

    def inplace(s, y, t, n):
        y += t * t
        return y

    reference_study(inplace, lambda t, y: np.array([2 * t]), y0, 1, [8, 16, 32], 2)
    assert y0.tolist() == [1.0]


def test_one_component_for_a_two_equation_system_is_an_error_not_exact():
    m2 = ManufacturedODE(lambda t: np.full(2, t * t), lambda t, y: np.full(2, 2 * t), du=lambda t: np.full(2, 2 * t))
    with pytest.raises(ValueError, match=r"shape \(1,\).*expected \(2,\)"):
        mms_order_study(lambda s, y, t, n: [t * t], m2, 1, [8, 16, 32], 2)
    check = Check("mms", "one component", lambda: mms_order_study(lambda s, y, t, n: [t * t], m2, 1, [8, 16, 32], 2))
    assert run_check(check).status == ERROR


@pytest.mark.parametrize("bad", [
    lambda s, y, t, n: np.zeros(3),  # too many components
    lambda s, y, t, n: np.zeros((n + 1, 1)),  # a trajectory where the final state was asked for
    lambda s, y, t, n: 0.0,  # a scalar for a 2-component state
])
def test_reference_and_smoke_refuse_a_state_of_the_wrong_shape(bad):
    y0 = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="shape"):
        reference_study(bad, lambda t, y: np.array([y[1], -y[0]]), y0, 1.0, NS, 1.0)
    assert run_check(smoke_check("s", bad, lambda t, y: np.array([y[1], -y[0]]), y0, 1.0, 16)).status == ERROR


def test_a_scalar_state_returned_as_a_length_one_array_is_accepted():
    def scalar_euler(source, y0, t_end, n):
        return euler(source, np.array([y0]), t_end, n)  # gets 1.0, returns [y]

    r = reference_study(scalar_euler, lambda t, y: y * np.cos(t), 1.0, 1.0, NS, 1.0)
    assert r.status == PASS, r.message


def test_trajectory_study_refuses_states_of_the_wrong_width():
    m2 = ManufacturedODE(lambda t: np.full(2, 1 + t), lambda t, y: np.ones(2), du=lambda t: np.ones(2))
    with pytest.raises(ValueError, match="shape"):
        mms_trajectory_study(lambda s, y, t, n: np.zeros((n + 1, 1)), m2, 1.0, NS, 1.0)


def ftcs_neumann(problem, n_steps):
    """FTCS with mirror ghost nodes (zero flux), as in tests/test_heat.py."""
    u, dt = problem.u0.copy(), problem.t_end / n_steps
    for k in range(n_steps):
        lap = np.zeros_like(u)
        for axis in range(problem.dim):
            p = np.pad(u, [(1, 1) if a == axis else (0, 0) for a in range(problem.dim)], mode="reflect")
            lap += (np.take(p, range(2, p.shape[axis]), axis) - 2 * u + np.take(p, range(p.shape[axis] - 2), axis)) / problem.h**2
        u = u + dt * (problem.kappa * lap + problem.source(k * dt))
    return u


def test_source_balance_refuses_an_answer_on_the_wrong_grid():
    assert check_source_balance(ftcs_neumann, 2).status == PASS  # control
    r = check_source_balance(lambda p, n: np.full((2, 2), p.source(0).flat[0] * p.t_end), 2)
    assert r.status == FAIL and "shape (2, 2)" in r.message, r.message


@pytest.fixture
def echo_program(tmp_path):
    p = tmp_path / "echo.py"
    p.write_text("import sys\nprint(sys.argv[1])\n")
    return [sys.executable, str(p), "{y0}"]


@pytest.mark.parametrize("source", [
    lambda s: s * (s - 0.37) * (s - 1),  # zero at the three times the old code sampled
    lambda s: 0.0,  # zero, but not physverify's own zero_source
    lambda s: np.array([s]),
])
def test_command_integrate_accepts_only_zero_source(echo_program, source):
    integrate = command_integrate(echo_program)
    with pytest.raises(ValueError, match="cannot call a Python source"):
        integrate(source, [0.0], 1.0, 8)
    assert integrate(zero_source, [0.0], 1.0, 8).tolist() == [0.0]
