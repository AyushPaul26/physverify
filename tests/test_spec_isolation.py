"""Several specs in one process each check the code in their own folder (issue #116).

Two folders hold a `solver.py` and a sibling `helper.py` with the same names. In `good` the helper gives 1, in
`bad` it gives 999, and each spec checks that the answer is 1. Without isolation, the module cached by the first
spec is reused by the second, and the bad solver was reported PASS with exit code 0.
"""

import io
import json
import sys
from pathlib import Path

import pytest

from physverify.agent import hook_main, run_specs, run_specs_isolated
from physverify.checks import run_check
from physverify.cli import main
from physverify.declarative import load_toml_spec
from physverify.report import load_spec

SOLVER = '''
import helper

def answer():
    return helper.VALUE

def answer_late():
    import helper as h  # a sibling imported only when the check runs
    return h.VALUE
'''
SPEC = '''
from physverify import Check, Result
import solver

def _now():
    return Result("PASS" if solver.answer() == 1 else "FAIL", f"answer {solver.answer()}")

def _late():
    import solver as s  # imported while the check runs, not when the spec is loaded
    return Result("PASS" if s.answer_late() == 1 else "FAIL", f"answer {s.answer_late()}")

def checks():
    return [Check("limit", "answer at import", _now), Check("limit", "answer imported late", _late)]
'''
NAMES = ("solver", "helper", "stepper", "rhs")


@pytest.fixture
def folders(tmp_path):
    saved = list(sys.path)
    for name, value in (("good", 1), ("bad", 999)):
        d = tmp_path / name
        d.mkdir()
        (d / "helper.py").write_text(f"VALUE = {value}\n")
        (d / "solver.py").write_text(SOLVER)
        (d / "verify_solver.py").write_text(SPEC)
    yield tmp_path
    sys.path[:] = saved
    for name in NAMES:
        sys.modules.pop(name, None)


def spec(root, name):
    return root / name / "verify_solver.py"


def run_cli(capsys, *specs):
    code = main(["run", *map(str, specs), "--json", "-"])
    report = json.loads(capsys.readouterr().out)
    return code, [c["status"] for c in report["checks"]]


@pytest.mark.parametrize("order, expected", [
    (["good"], [0, ["PASS", "PASS"]]),
    (["bad"], [1, ["FAIL", "FAIL"]]),
    (["good", "bad"], [1, ["PASS", "PASS", "FAIL", "FAIL"]]),
    (["bad", "good"], [1, ["FAIL", "FAIL", "PASS", "PASS"]]),
])
def test_physverify_run_checks_each_spec_against_its_own_folder(folders, capsys, order, expected):
    assert list(run_cli(capsys, *(spec(folders, n) for n in order))) == expected


def test_checks_run_after_every_spec_is_loaded_still_see_their_own_modules(folders):
    """The pytest plugin loads every file first and runs the checks later; late imports must still resolve per folder."""
    good, bad = load_spec(spec(folders, "good")), load_spec(spec(folders, "bad"))
    assert [run_check(c).status for c in bad + good + bad] == ["FAIL"] * 2 + ["PASS"] * 2 + ["FAIL"] * 2


def test_the_same_process_runs_each_spec_and_both_orders_twice(folders, capsys):
    """`physverify run` drops a repeated path, so a spec run twice means two runs in one process."""
    for _ in range(2):
        assert list(run_cli(capsys, spec(folders, "good"))) == [0, ["PASS", "PASS"]]
        assert list(run_cli(capsys, spec(folders, "bad"))) == [1, ["FAIL", "FAIL"]]
        assert list(run_cli(capsys, spec(folders, "good"), spec(folders, "bad")))[0] == 1
        assert list(run_cli(capsys, spec(folders, "bad"), spec(folders, "good")))[0] == 1


def test_loading_a_spec_leaves_sys_modules_and_sys_path_as_they_were(folders):
    path_before = list(sys.path)
    checks = load_spec(spec(folders, "good"))
    assert [run_check(c).status for c in checks] == ["PASS", "PASS"]
    assert sys.path == path_before
    assert not {"solver", "helper"} & set(sys.modules)


def test_an_edit_between_two_loads_is_seen(folders):
    """A long-running process (a pytest session, a notebook) must check the solver as it is now."""
    assert [run_check(c).status for c in load_spec(spec(folders, "good"))] == ["PASS", "PASS"]
    (folders / "good" / "helper.py").write_text("VALUE = 2\n")
    assert [run_check(c).status for c in load_spec(spec(folders, "good"))] == ["FAIL", "FAIL"]


@pytest.mark.parametrize("runner", [run_specs, run_specs_isolated], ids=["hook", "isolated"])
@pytest.mark.parametrize("names", [("good", "bad"), ("bad", "good")])
def test_run_specs_used_by_the_hook_and_by_mutate(folders, names, runner):
    report = runner([spec(folders, n) for n in names])
    assert not report["load_errors"]
    by_folder = {n: [c["status"] for c in report["checks"]][2 * i:2 * i + 2] for i, n in enumerate(names)}
    assert by_folder == {"good": ["PASS", "PASS"], "bad": ["FAIL", "FAIL"]}


def test_the_hook_blocks_when_one_of_several_specs_fails(folders):
    (folders / "pyproject.toml").write_text("[project]\nname = 'two-solvers'\n")  # one project with both folders
    event = {"tool_input": {"file_path": str(folders / "notes.py")}, "cwd": str(folders)}
    stderr = io.StringIO()
    assert hook_main(stdin=io.StringIO(json.dumps(event)), stderr=stderr) == 2
    assert stderr.getvalue().count("FAIL") == 2


def test_the_pytest_plugin_fails_the_bad_spec_whatever_the_collection_order(folders, pytester, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
    for name in ("good", "bad"):
        target = pytester.path / name
        target.mkdir()
        for f in (folders / name).iterdir():
            (target / f.name).write_text(f.read_text())
    plugin_args = ("-p", "no:physverify", "-p", "physverify.pytest_plugin", "-q")
    for order in (("bad", "good"), ("good", "bad")):
        result = pytester.runpytest_subprocess(*plugin_args, *order)
        result.assert_outcomes(passed=2, failed=2)
        result.stdout.fnmatch_lines(["*bad/verify_solver.py::limit: answer at import*", "*answer 999*"],
                                    consecutive=False)


STEPPER = '''
import numpy as np
from rhs import f

def plain(y0, h, n_steps):
    y = np.array(y0, dtype=float)
    for _ in range(n_steps):
        y = y + h * f(y + 0.5 * h * f(y))
    return y
'''
TOML = '''
[[tool.physverify.ode]]
solver = "stepper:plain"
args = ["y0", "h", "n_steps"]
order = 2
t_end = 1.0
y0 = { x = 1.0, v = 0.5 }
equations = { x = "v", v = "-x" }
'''


def test_toml_specs_with_the_same_module_names_use_their_own_sibling_modules(tmp_path):
    saved = list(sys.path)
    try:
        for name, rhs in (("good", "[y[1], -y[0]]"), ("bad", "[y[1], y[0]]")):
            d = tmp_path / name
            d.mkdir()
            (d / "rhs.py").write_text(f"import numpy as np\n\ndef f(y):\n    return np.array({rhs})\n")
            (d / "stepper.py").write_text(STEPPER)
            (d / "pyproject.toml").write_text(TOML)
        for order in (("good", "bad"), ("bad", "good"), ("good", "bad")):
            loaded = {n: load_toml_spec(tmp_path / n / "pyproject.toml") for n in order}
            got = {n: [run_check(c).status for c in checks] for n, checks in loaded.items()}
            assert got["good"] == ["PASS"], got
            assert got["bad"] == ["FAIL"], got
    finally:
        sys.path[:] = saved
        for name in NAMES:
            sys.modules.pop(name, None)
