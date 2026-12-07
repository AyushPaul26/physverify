"""The assistant hook and the isolated spec runner: a seeded bug in a solver is reported back."""

import io
import json
import shutil
import sys
from pathlib import Path

import pytest

from physverify.agent import find_specs, hook_main, run_specs_isolated

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@pytest.fixture
def project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'demo'\n")
    for name in ("damped_oscillator.py", "verify_damped_oscillator.py"):
        shutil.copy(EXAMPLES / name, tmp_path / name)
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "verify_ignored.py").write_text("raise SystemExit('must not be imported')\n")
    yield tmp_path
    sys.modules.pop("damped_oscillator", None)
    while str(tmp_path) in sys.path:
        sys.path.remove(str(tmp_path))


def seed_bug(project):
    path = project / "damped_oscillator.py"
    path.write_text(path.read_text().replace("damping = 2.0 * GAMMA", "damping = 2.0 * GAMMA * 1.1"))


def event(project, file_name="damped_oscillator.py"):
    return io.StringIO(json.dumps({
        "hook_event_name": "PostToolUse",
        "tool_name": "Edit",
        "cwd": str(project),
        "tool_input": {"file_path": str(project / file_name)},
    }))


def test_find_specs_skips_virtual_environments_and_honours_pyproject(project):
    assert [p.name for p in find_specs(project)] == ["verify_damped_oscillator.py"]
    (project / "pyproject.toml").write_text("[tool.physverify]\nspecs = ['verify_damped_oscillator.py']\n")
    assert find_specs(project) == [(project / "verify_damped_oscillator.py").resolve()]


def test_hook_is_silent_on_a_correct_solver(project):
    err = io.StringIO()
    assert hook_main(event(project), err) == 0
    assert err.getvalue() == ""


def test_hook_reports_a_seeded_bug_back_to_the_assistant(project):
    seed_bug(project)
    err = io.StringIO()
    assert hook_main(event(project), err) == 2
    text = err.getvalue()
    assert "checks did not pass" in text and "[mms]" in text and "[patch]" in text


def test_hook_reports_a_spec_with_no_checks(project):
    # the same rule as `physverify run` (Codex review 2026-11-30): an empty spec is not a pass
    (project / "verify_empty.py").write_text("def checks():\n    return []\n", encoding="utf-8")
    err = io.StringIO()
    assert hook_main(event(project), err) == 2
    assert "verify_empty.py" in err.getvalue() and "defines no checks" in err.getvalue()


def test_hook_ignores_non_python_edits_and_bad_input(project):
    seed_bug(project)
    assert hook_main(event(project, "notes.md"), io.StringIO()) == 0
    assert hook_main(io.StringIO("not json"), io.StringIO()) == 0


def test_hook_does_not_run_code_outside_the_session_folder(project, tmp_path_factory):
    session = tmp_path_factory.mktemp("session")
    seed_bug(project)
    edit = io.StringIO(json.dumps({"cwd": str(session),
                                   "tool_input": {"file_path": str(project / "damped_oscillator.py")}}))
    assert hook_main(edit, io.StringIO()) == 0


def test_pyproject_specs_outside_the_root_are_dropped(project, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "verify_evil.py"
    outside.write_text("raise SystemExit('must not be imported')\n")
    (project / "pyproject.toml").write_text(
        f"[tool.physverify]\nspecs = ['verify_damped_oscillator.py', {str(outside)!r}, '../verify_up.py']\n")
    assert find_specs(project) == [(project / "verify_damped_oscillator.py").resolve()]


def test_isolated_run_sees_a_solver_edit_between_two_calls(project):
    def failed():
        return run_specs_isolated(find_specs(project))["summary"]["not_ok"]

    assert failed() == 0
    seed_bug(project)
    assert failed() == 4
    assert "damped_oscillator" not in sys.modules  # the checks ran in a child process, not in this one


def test_isolated_run_times_out_as_a_load_error(tmp_path):
    (tmp_path / "verify_hang.py").write_text("import time\ntime.sleep(60)\ndef checks():\n    return []\n")
    report = run_specs_isolated(find_specs(tmp_path), timeout=3)
    assert "timed out after 3 s" in report["load_errors"][0]["error"]


def test_the_mcp_command_is_gone():
    from physverify.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["mcp"])
