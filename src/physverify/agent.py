"""Connect physverify to an AI coding assistant: a Claude Code hook.

It is a thin layer over `physverify.report` (the same code as `physverify run`),
and the core works without it.

Hook (`physverify hook`)
    For Claude Code's PostToolUse event. It reads the event JSON on stdin. After
    an edit to a .py file it runs the project's specs, and when a check fails it
    prints a summary on stderr and exits 2, which Claude Code passes back to the
    assistant. Otherwise it exits 0 and prints nothing. See docs/agent.md.

The MCP server (`physverify mcp`) was removed in 0.11.0 after a deprecation in
0.10.0 with no reported users (issue #123); an assistant runs the checks with
`physverify run` or pytest instead (AGENTS.md).

Specs are found in this order: `[tool.physverify] specs = [...]` in the nearest
pyproject.toml, otherwise every verify_*.py under the project folder (skipping
hidden folders, virtual environments and build output). A pyproject.toml with
[[tool.physverify.ode]] tables is a spec too (physverify.declarative).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RUN_TIMEOUT = 600.0  # seconds for one run_specs_isolated call in its own process
SKIP_DIRS = {"venv", ".venv", "env", "node_modules", "build", "dist", "__pycache__", "site-packages"}
MAX_REPORTED = 10


def find_project_root(start: Path) -> Path:
    start = start.resolve()
    for folder in [start, *start.parents]:
        if (folder / "pyproject.toml").is_file() or (folder / ".git").exists():
            return folder
    return start


def find_specs(root: Path) -> list[Path]:
    root = Path(root)
    declared: list[Path] = []
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            from .declarative import read_config

            config = read_config(pyproject)
        except Exception:
            config = {}
        if config.get("ode"):
            declared = [pyproject.resolve()]
        if config.get("specs"):
            # Entries that leave the root are dropped (GCVE-110-VULN-PYPI-2026-000391).
            inside = root.resolve()
            return [p for p in ((root / s).resolve() for s in config["specs"]) if p.is_relative_to(inside)] + declared
    specs = []
    for path in sorted(root.rglob("verify_*.py")):
        parts = path.relative_to(root).parts[:-1]
        if any(p.startswith(".") or p in SKIP_DIRS for p in parts):
            continue
        specs.append(path)
    return specs + declared


def run_specs(specs) -> dict:
    """Run every spec; returns the JSON report as a dict, with load errors listed separately.

    Anything the code under test prints goes to stderr, so that it cannot corrupt
    a result written on stdout (physverify.isolate).
    """
    import contextlib

    from .report import NO_CHECKS, load_spec, run_checks, to_json

    outcomes, load_errors = [], []
    with contextlib.redirect_stdout(sys.stderr):
        for spec in specs:
            try:
                checks = load_spec(spec)
            except Exception as exc:
                load_errors.append({"spec": str(spec), "error": f"{type(exc).__name__}: {exc}"})
                continue
            if not checks:  # the same rule as `physverify run`: an empty spec is an error, not a silent pass
                load_errors.append({"spec": str(spec), "error": NO_CHECKS})
                continue
            try:
                outcomes += run_checks(checks)
            except Exception as exc:
                load_errors.append({"spec": str(spec), "error": f"{type(exc).__name__}: {exc}"})
    report = json.loads(to_json(outcomes, ", ".join(str(s) for s in specs)))
    report["load_errors"] = load_errors
    return report


def failure_summary(report: dict) -> str:
    failed = [c for c in report["checks"] if not c["ok"]]
    lines = [f"physverify: {len(failed)} of {report['summary']['total']} checks did not pass."]
    for c in failed[:MAX_REPORTED]:
        lines.append(f"- {c['status']} [{c['family']}] {c['label']}: {c['message']}")
    if len(failed) > MAX_REPORTED:
        lines.append(f"- ... and {len(failed) - MAX_REPORTED} more")
    for e in report["load_errors"]:
        lines.append(f"- could not load {e['spec']}: {e['error']}")
    lines.append("Run `physverify run <spec> --html report.html` for convergence plots.")
    return "\n".join(lines)


def hook_main(stdin=None, stderr=None) -> int:
    stdin = stdin or sys.stdin
    stderr = stderr or sys.stderr
    try:
        event = json.load(stdin)
    except (json.JSONDecodeError, ValueError):
        return 0  # not a hook event; never block the assistant on our own input problem
    if not isinstance(event, dict):
        return 0
    tool_input = event.get("tool_input")
    tool_input = tool_input if isinstance(tool_input, dict) else {}
    edited = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    if not isinstance(edited, str) or (edited and not edited.endswith(".py")):
        return 0
    cwd = Path(event.get("cwd") or ".").resolve()
    edited_path = (cwd / edited).resolve() if edited else None  # a relative path is relative to the session folder
    if edited_path is not None and not edited_path.is_relative_to(cwd):
        return 0  # an edit outside the session folder must not run that folder's code (GCVE-110-VULN-PYPI-2026-000391)
    root = find_project_root(edited_path.parent if edited_path is not None else cwd)
    if not root.is_relative_to(cwd):
        root = cwd  # never climb above the session folder
    specs = find_specs(root)
    if not specs:
        return 0
    report = run_specs(specs)
    if report["summary"]["not_ok"] or report["load_errors"]:
        print(failure_summary(report), file=stderr)
        return 2
    return 0


def run_specs_isolated(specs, timeout: float | None = RUN_TIMEOUT) -> dict:
    """run_specs in a fresh Python process (physverify.isolate): the solver is imported as it is on disk now,
    and a run longer than `timeout` seconds is stopped and reported as a load error of every spec."""
    from .isolate import run_isolated
    from .report import to_json

    specs = [Path(s).resolve() for s in specs]
    run = run_isolated("specs", specs, timeout)
    if run["status"] == "done":
        return run["result"]
    why = (f"timed out after {timeout:g} s; the run was stopped" if run["status"] == "timeout" else run["error"])
    if run["stderr_tail"]:
        why += "; last output: " + run["stderr_tail"][-500:]
    report = json.loads(to_json([], ", ".join(str(s) for s in specs)))
    report["load_errors"] = [{"spec": str(s), "error": why} for s in specs]
    return report
