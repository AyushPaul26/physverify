"""Comparison with units: refuse to compare quantities of different dimension.

Most adapter mistakes in one corpus batch were units or origins: a result in km compared with a reference
in m, or an energy per mole with an energy per particle. `compare_quantities` compares two values that may
carry pint units (https://pint.readthedocs.io). With units on both sides it converts the value to the
reference's units first and FAILs when the dimensions differ; with units on one side only it FAILs too,
since a bare number cannot be checked against a unit. Plain numbers on both sides are compared as numbers,
as `close_result` does.

pint is optional: physverify imports it only when a value carries units, so code without pint is unaffected.
"""

from __future__ import annotations

import numpy as np

from .checks import FAIL, INCONCLUSIVE, PASS, Result, as_numbers


def _has_units(x) -> bool:
    return hasattr(x, "units") and hasattr(x, "magnitude") and hasattr(x, "dimensionality")


def _integers(x):
    """`x` as an array of Python ints when every entry is an integer type (not bool), else None."""
    a = np.asarray(x)
    if a.dtype.kind in "iu":
        return a.astype(object)
    if a.dtype == object and a.size and all(isinstance(t, (int, np.integer)) and not isinstance(t, bool) for t in a.flat):
        return a
    return None


def compare_quantities(value, expected, *, rtol: float = 1e-8, atol=0.0) -> Result:
    """PASS when `value` is within rtol (relative to the largest |expected|) plus atol of `expected`.

    Either may be a pint Quantity (scalar or array). `atol` may carry units too; a bare atol is taken in the
    reference's units. A difference in dimension, or units on one side only, is a FAIL that says which."""
    vu, eu = _has_units(value), _has_units(expected)
    if vu != eu:
        side, other = ("value", "reference") if vu else ("reference", "value")
        units = value.units if vu else expected.units
        return Result(FAIL, f"the {side} has units ({units:~}) and the {other} is a bare number; give both units,"
                            " or neither, so that a unit mistake cannot pass")
    unit_text = ""
    if vu:
        if value.dimensionality != expected.dimensionality:
            return Result(FAIL, f"different dimensions: the value is in {value.units:~} ({value.dimensionality}) and"
                                f" the reference in {expected.units:~} ({expected.dimensionality}); these cannot be"
                                " compared, so a unit or formula is wrong in the test or the code")
        unit_text = f" (compared in {expected.units:~})"
        value = value.to(expected.units).magnitude
        if _has_units(atol):
            if atol.dimensionality != expected.dimensionality:
                return Result(FAIL, f"atol is in {atol.units:~}, which is not a unit of the reference ({expected.units:~})")
            atol = atol.to(expected.units).magnitude
        expected = expected.magnitude
    elif _has_units(atol):
        return Result(FAIL, "atol has units but the value and reference are bare numbers")
    v = as_numbers(value)  # complex kept: 1+100j against 1+0j compared as 1 against 1 (issue #118)
    e = as_numbers(expected)
    if v.size == 0 or e.size == 0:  # [] against 2.0 gave PASS "largest difference 0" (issue #118)
        return Result(INCONCLUSIVE, f"no values to compare (value shape {v.shape}, reference shape {e.shape}), so"
                                    " nothing was tested")
    if v.shape != e.shape and v.size != 1 and e.size != 1:
        return Result(FAIL, f"shapes differ: value {v.shape}, reference {e.shape}")
    if not (np.all(np.isfinite(v)) and np.all(np.isfinite(e))):
        return Result(FAIL, "the value or the reference has NaN or inf entries")
    if rtol == 0 and float(atol) == 0:  # exact equality asked for: compare integers as integers
        iv, ie = _integers(value), _integers(expected)
        if iv is not None and ie is not None:  # 2**53 against 2**53 + 1 was "difference 0" in floats (Codex review)
            gap = int(np.max(np.abs(iv - ie)))
            return Result(PASS if gap == 0 else FAIL, f"integers compared exactly: largest difference {gap}{unit_text}")
    scale = float(np.max(np.abs(e)))
    diff = float(np.max(np.abs(v - e)))
    allowed = rtol * scale + float(atol)
    msg = f"largest difference {diff:.3g}, allowed {allowed:.3g} (rtol {rtol:g}, atol {float(atol):g}){unit_text}"
    return Result(PASS if diff <= allowed else FAIL, msg)
