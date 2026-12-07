"""`physverify scan PATH --run`: probes that call the code with small inputs (Phase 2 of the scan plan, ROADMAP.md).

Unlike the static scan, these probes **run the code**: use them only on code you trust, or inside the sandbox
(sandbox/). Each probe needs no reference, only a rule that must hold, and each comes from defects in the corpus study:

- smoke      every script runs to the end; the project's own tests can be collected (J253, J264, J265, J147, J157)
- branches   a result does not jump where the code switches formula at `if x < a` (J400 jump at rho = d/2, J133)

Six more probes (deadargs, edges, roundtrip, siblings, known, monotone) were removed in 0.11.0 (issue #132):
none found a real defect in the 626-repository sweep of 2026-10-26 (results/corpus/FEATURES.md).

Only module-level functions are probed, and only in files whose top level defines things and runs nothing else
(scripts are covered by the smoke probe). Inputs are the function's own numeric defaults, then guesses from the
parameter names. Each file runs in its own process with a time limit; a file or function that runs out of time,
or that the probes cannot call, is reported as SKIP, never as passed.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

from .probing.branches import _probe_branches
from .probing.common import _CALL_LIMIT, _baseline, _Fn, _import
from .stages.common import NOTE, WARN, Finding, python_files

SKIP = "SKIP"
PROBES = ("smoke", "branches")
DEFAULT_PROBES = PROBES  # kept for code that imported it; `scan --run` runs both
REMOVED_PROBES = ("edges", "deadargs", "roundtrip", "siblings", "known", "monotone")  # removed in 0.11.0, issue #132


# functions that write, plot, fetch or start things are not called
_SIDE_EFFECT = re.compile(r"(^|_)(main|run|save|write|plot|show|draw|load|read|download|fetch|open|print|export|"
                          r"animate|gui|app|cli|parse|setup|install|test|clean|delete|remove|mkdir|serve)(_|$)", re.I)


def _safe_module(tree) -> bool:
    """True when importing the file only defines things: no top-level calls, loops or `with` blocks."""
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                             ast.Assign, ast.AnnAssign, ast.Try, ast.Pass)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # docstring
        if isinstance(node, ast.If):
            continue  # `if __name__ == "__main__":` and version switches
        return False
    return True


def _runs_something(tree) -> bool:
    """True for scripts: a `__main__` block or top-level statements beyond definitions."""
    for node in tree.body:
        if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
            return True
    return not _safe_module(tree)


def worker(path: str, root: str, rel: str, probes) -> list[Finding]:
    """Probe the module-level functions of one file (runs in its own process)."""
    import numpy as np  # noqa: F401 - fail early when NumPy is missing

    os.environ.setdefault("MPLBACKEND", "Agg")
    p, out = Path(path), []
    tree = ast.parse(p.read_text(encoding="utf-8-sig", errors="replace"))
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = _import(p, Path(root))
    except BaseException as exc:  # noqa: BLE001 - SystemExit too
        return [Finding("run", SKIP, rel, 1, f"not probed: the module does not import ({type(exc).__name__}: {str(exc)[:200]})")]
    fns = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_") or _SIDE_EFFECT.search(node.name):
            continue
        fn = getattr(mod, node.name, None)
        if callable(fn) and not node.args.kwonlyargs and getattr(fn, "__module__", None) == mod.__name__:
            fns[node.name] = _Fn(node.name, fn, node, mod)
    for f in fns.values():
        if not f.params:
            continue
        start = _baseline(f)
        if start is None:
            continue  # functions taking objects, strings or callables are not probed (not a SKIP: nothing applies)
        base, y0, dt = start
        if dt > _CALL_LIMIT:
            out.append(Finding("run", SKIP, rel, f.node.lineno, f"{f.name}: one call took {dt:.1f} s; its probes were skipped"))
            continue
        if "branches" in probes:
            try:
                _probe_branches(f, base, y0, out, rel)
            except Exception as exc:  # noqa: BLE001
                out.append(Finding("run", SKIP, rel, f.node.lineno, f"{f.name}: branches probe stopped ({type(exc).__name__})"))
    return out


# --- driver ---------------------------------------------------------------------------------------

def _collect_tests(root: Path, timeout: float) -> list[Finding]:
    if not any((root / d).is_dir() for d in ("tests", "test")) and not list(root.glob("test_*.py")):
        return []
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"], cwd=root,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
                           env=dict(os.environ, MPLBACKEND="Agg"))
    except subprocess.TimeoutExpired:
        return [Finding("smoke", SKIP, "tests", 1, f"collecting the project's tests took longer than {timeout:g} s")]
    errors = [ln for ln in p.stdout.splitlines() if ln.startswith("ERROR ")]
    if "No module named pytest" in p.stderr:
        return [Finding("smoke", SKIP, "tests", 1, "pytest is not installed, so the project's tests were not collected")]
    return [Finding("smoke", NOTE, ln.split()[1].split("::")[0], 1,
                    f"the project's own test file does not import under pytest: {ln[6:][:200]}", rule="PV909") for ln in errors[:20]]


_CODE_ERRORS = ("NameError", "TypeError", "AttributeError", "IndexError", "ZeroDivisionError", "UnboundLocalError",
                "SyntaxError", "KeyError")


def _code_error(detail: str, src: str) -> bool:
    """True when the script's last error points at the code rather than at what it was given or what is installed."""
    kind = detail.split(":")[0].strip()
    if kind not in _CODE_ERRORS:
        return False
    if kind in ("IndexError", "KeyError") and re.search(r"\bargv\b|os\.environ|getenv", src):
        return False  # run without the command-line arguments or environment variables it expects (J265 from sys import argv)
    if kind == "IndexError" and re.search(r"\.glob\(|iterdir\(|listdir\(|read_csv\(|loadtxt\(", src):
        return False  # a list of data files or rows that is empty in a bare clone (F04 summarize, J099)
    m = re.match(r"NameError: name '(\w+)'", detail)
    if m and re.search(r"\bargv\b", src) and re.search(rf"^\s+{m.group(1)}\s*=", src, re.M):
        return False  # set only on the command-line branch the probe did not take (K15 ROOT = sys.argv[2])
    if kind == "TypeError" and re.search(r"not NoneType|'NoneType' object is not (iterable|subscriptable)", detail) \
            and re.search(r"argparse|sys\.argv|os\.environ|getenv|input\(", src):
        return False  # a path or option that would come from the command line was None
    if kind == "AttributeError" and "'NoneType' object has no attribute" in detail and re.search(r"=\s*None|\bcp\b|cupy|cuda|torch|jax", src):
        return False  # an optional package set to None when it is not installed (torch = None)
    m = re.search(r"module '([\w.]+)' has no attribute", detail)
    if m and m.group(1).split(".")[0] not in ("numpy", "scipy", "matplotlib"):
        return False  # a platform module (ctypes.windll) or a stub of a package that is not installed
    return True


def probe(path, *, probes=PROBES, timeout: float = 60.0) -> list[Finding]:
    """Run the probes on every Python file under `path`. Runs the code: trusted code or the sandbox only."""
    from .smoke import OK, TIMEOUT, smoke_script

    probes = tuple(probes)  # read more than once below, so an iterator or generator must not run out
    unknown = [p for p in probes if p not in PROBES]
    if unknown:
        removed = [p for p in unknown if p in REMOVED_PROBES]
        why = f"; {', '.join(removed)} {'were' if len(removed) > 1 else 'was'} removed in 0.11.0 (issue #132)" if removed else ""
        raise ValueError(f"unknown probe {', '.join(unknown)}: choose from {', '.join(PROBES)}{why}")

    root = Path(path)
    out = []
    for f in python_files(root):
        rel = str(f.relative_to(root)) if root.is_dir() else f.name
        try:
            tree = ast.parse(f.read_text(encoding="utf-8-sig", errors="replace"))
        except (SyntaxError, ValueError):
            continue  # the static scan reports files that do not parse
        if f.name.startswith("test_") or "tests" in Path(rel).parts or f.name in ("setup.py", "conftest.py"):
            continue
        # a module inside a package is written to be imported (top-level calls there are registrations, not runs),
        # and run by path it fails on its relative imports; loose files are scripts unless they only define things
        in_package = (f.parent / "__init__.py").exists() and f.name != "__main__.py"
        if not in_package and _runs_something(tree):
            if "smoke" in probes:
                r = smoke_script(f, timeout=timeout)
                if r.outcome == TIMEOUT:
                    out.append(Finding("smoke", SKIP, rel, 1, f"the script was still running after {timeout:g} s"))
                elif r.outcome != OK:
                    level = WARN if _code_error(r.detail, f.read_text(encoding="utf-8", errors="replace")) else NOTE
                    out.append(Finding("smoke", level, rel, 1, f"the script stops with an error: {r.detail}", rule="PV910"))
            if not _safe_module(tree):
                continue
        func_probes = [p for p in probes if p != "smoke"]
        if not func_probes or not any(isinstance(n, ast.FunctionDef) for n in tree.body):
            continue
        out += _run_worker(f, root if root.is_dir() else f.parent, rel, func_probes, timeout)
    if "smoke" in probes and root.is_dir():
        out += _collect_tests(root, timeout)
    return out


def _run_worker(f: Path, root: Path, rel: str, probes, timeout: float) -> list[Finding]:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp) / "out.json"
        cmd = [sys.executable, "-m", "physverify.probes", str(f.resolve()), str(root.resolve()), rel, ",".join(probes), str(res)]
        # the worker must import this copy of physverify, installed or not
        here = str(Path(__file__).resolve().parents[1])
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=os.pathsep.join(filter(None, [here, os.environ.get("PYTHONPATH")])))
        try:
            r = subprocess.run(cmd, cwd=tmp, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            return [Finding("run", SKIP, rel, 1, f"probing this file took longer than {timeout:g} s; its functions were not probed")]
        if not res.exists():
            last = [ln for ln in (r.stderr or "").strip().splitlines() if ln.strip()][-1:] or [f"exit code {r.returncode}"]
            return [Finding("run", SKIP, rel, 1, f"the probe process stopped before reporting: {last[0][:200]}")]
        return [Finding(**d) for d in json.loads(res.read_text(encoding="utf-8"))]


def _main(argv) -> int:
    from dataclasses import asdict

    path, root, rel, probes, res = argv
    found = worker(path, root, rel, probes.split(","))
    Path(res).write_text(json.dumps([asdict(f) for f in found]), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
