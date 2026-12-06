"""The residual audit: conditions evaluated at an exact solution must vanish (2026-12 SciML round)."""

import numpy as np
import pytest

from physverify.residual import check_residual, residual_audit

# u = sin(x) exp(-nu t) solves u_t = nu u_xx; derivatives written by hand
NU = 0.3
x = np.linspace(0.1, 3.0, 50)
t = np.linspace(0.0, 1.0, 50)
P = np.stack(np.meshgrid(x, t), -1).reshape(-1, 2)


def heat_residual(nu):
    def r(p):
        u_t = -NU * np.sin(p[:, 0]) * np.exp(-NU * p[:, 1])
        u_xx = -np.sin(p[:, 0]) * np.exp(-NU * p[:, 1])
        return u_t - nu * u_xx
    return r


def terms(p):
    return [np.sin(p[:, 0]) * np.exp(-NU * p[:, 1]) * NU]


def test_exact_solution_passes_and_wrong_coefficient_fails():
    assert check_residual(heat_residual(NU), P, scale=terms).status == "PASS"
    r = check_residual(heat_residual(1.1 * NU), P, scale=terms, label="heat")
    assert r.status == "FAIL" and r.message.startswith("heat: max |residual|") and "check the reference first" in r.message


def test_scale_matters_and_absolute_is_stated():
    tiny = lambda p: 1e-6 * np.ones(len(p))
    assert check_residual(tiny, P).status == "FAIL"  # absolute: tolerance 1e-8
    assert "absolute comparison" in check_residual(lambda p: np.zeros(len(p)), P).message
    assert check_residual(tiny, P, scale=1e3).status == "PASS"  # tolerance 1e-5 for terms of size 1000
    assert check_residual(tiny, P, scale=lambda p: np.zeros(len(p))).status == "INCONCLUSIVE"
    # a u = 0 boundary: the solution there is round-off, so it gives no scale (PINA retest, 2026-12)
    r = check_residual(lambda p: 1e-16 * np.ones(len(p)), P, scale=lambda p: 1e-16 * np.ones(len(p)))
    assert r.status == "INCONCLUSIVE" and "pass scale as a number" in r.message
    with pytest.raises(ValueError):
        check_residual(tiny, P, scale=-1.0)


def test_nan_empty_and_control():
    assert check_residual(lambda p: np.array([0.0, np.nan]), P).status == "FAIL"
    assert check_residual(lambda p: np.zeros(0), P).status == "INCONCLUSIVE"
    # a residual that ignores the solution passes on its own; the control exposes it
    r = check_residual(lambda p: np.zeros(len(p)), P, scale=1.0, control=lambda p: np.zeros(len(p)))
    assert r.status == "FAIL" and "change its shape" in r.message
    r = check_residual(heat_residual(NU), P, scale=terms, control=heat_residual(1.1 * NU))
    assert r.status == "PASS" and "responds" in r.message


def test_audit_names_the_failing_condition():
    left = lambda p: np.sin(0.0) * np.exp(-NU * p[:, 1])  # u(0, t) = 0
    shifted = lambda p: np.sin(0.1) * np.exp(-NU * p[:, 1])  # wrong boundary value
    res = residual_audit({"pde": {"residual": heat_residual(NU), "points": P, "scale": terms},
                          "x = 0": {"residual": left, "points": P, "scale": 1.0},
                          "x = 0.1": {"residual": shifted, "points": P, "scale": 1.0}})
    assert res.status == "FAIL" and "1 of 3 conditions" in res.message and "x = 0.1: FAIL" in res.message
    assert residual_audit({}).status == "INCONCLUSIVE"
    with pytest.raises(ValueError):
        residual_audit({"pde": {"points": P}})


def test_torch_autograd_and_float32():
    torch = pytest.importorskip("torch")
    pts = torch.tensor(P, dtype=torch.float64, requires_grad=True)

    def resid(p, nu=NU, dtype=torch.float64):
        p = p.to(dtype)
        u = torch.sin(p[:, 0]) * torch.exp(-NU * p[:, 1])
        g = torch.autograd.grad(u.sum(), p, create_graph=True)[0]
        u_xx = torch.autograd.grad(g[:, 0].sum(), p, create_graph=True)[0][:, 0]
        return g[:, 1] - nu * u_xx

    assert check_residual(resid, pts, scale=1.0).status == "PASS"
    assert check_residual(lambda p: resid(p, nu=2 * NU), pts, scale=1.0).status == "FAIL"
    p32 = torch.tensor(P, dtype=torch.float32, requires_grad=True)
    r = check_residual(lambda p: resid(p, dtype=torch.float32), p32, scale=1.0)
    assert r.status == "PASS" and "float32" in r.message
