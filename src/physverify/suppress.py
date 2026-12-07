"""Leaving out scan findings: `# pv: ignore[RULE]` comments and a baseline file.

A comment on the line of a finding hides it: `# pv: ignore[PV401]` hides that rule, `# pv: ignore[PV401,PV502]`
several, and `# pv: ignore` every rule on the line. A baseline file lists the findings a project already has, so
an existing project can adopt `scan` in CI and see only new ones. A finding is matched by its file, its rule and
the text of its line, not by the line number, so it stays matched when lines above it are added or removed.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import tokenize
from collections import Counter
from pathlib import Path

_IGNORE = re.compile(r"#\s*pv:\s*ignore", re.I)
_RULE_LIST = re.compile(r"\[([A-Za-z0-9_, ]*)\]")
BASELINE_VERSION = 1


def _lines(root: Path, rel: str, cache: dict) -> list[str]:
    if rel not in cache:
        f = root / rel if root.is_dir() else root
        try:
            cache[rel] = f.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        except OSError:
            cache[rel] = []
    return cache[rel]


def _line_text(root: Path, f, cache: dict) -> str:
    lines = _lines(root, f.path, cache)
    return lines[f.line - 1].strip() if 0 < f.line <= len(lines) else ""


def _comments(text: str) -> dict[int, list[str]]:
    """Line number -> the comment tokens on it. Only real comments count: `s = "# pv: ignore"` is a string and
    hid the findings on its line (issue #121). A file that does not tokenize keeps the comments read so far."""
    out: dict[int, list[str]] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                out.setdefault(tok.start[0], []).append(tok.string)
    except (tokenize.TokenError, SyntaxError):
        pass
    return out


def parse_ignores(comment: str) -> tuple[list, list[str]]:
    """The `# pv: ignore` directives in one comment, and what is wrong with them.

    Each directive is None (every rule) or a set of rule IDs. A rule list without its closing bracket
    (`# pv: ignore[PV4O1`) used to be read as a bare `# pv: ignore` and hid every rule; it is now reported and
    hides nothing. Unknown rule IDs are reported too (they can hide nothing)."""
    from .rules import RETIRED, RULES

    directives: list = []
    problems: list[str] = []
    for m in _IGNORE.finditer(comment):
        after = comment[m.end():]
        if after.startswith("["):
            listed = _RULE_LIST.match(after)
            if not listed:
                problems.append(f"malformed rule list in {comment.strip()!r}: write # pv: ignore[PV401,PV502]")
                continue
            rules = {r.strip().upper() for r in listed.group(1).split(",") if r.strip()}
            retired = sorted(r for r in rules if r in RETIRED)
            if retired:
                problems.append(f"rule ID{'s' if len(retired) > 1 else ''} {', '.join(retired)} in {comment.strip()!r}"
                                f" {'were' if len(retired) > 1 else 'was'} retired in {RETIRED[retired[0]]}; it hides nothing"
                                " and can be deleted")
            unknown = sorted(r for r in rules if r not in RULES and r not in RETIRED)
            if unknown:
                problems.append(f"unknown rule ID{'s' if len(unknown) > 1 else ''} {', '.join(unknown)} in"
                                f" {comment.strip()!r} (see docs/scan-rules.md)")
            if not rules:
                problems.append(f"empty rule list in {comment.strip()!r}")
                continue
            directives.append(rules)
        elif not after or not (after[0].isalnum() or after[0] == "_"):  # `# pv: ignored` is not a directive
            directives.append(None)
    return directives, problems


def _covers(directives, rule: str) -> bool:
    return any(d is None or (rule and rule.upper() in d) for d in directives)


def ignored_by_comment(finding, line: str) -> bool:
    """True if `line` (one line of source) carries a `# pv: ignore` comment that covers this finding's rule."""
    directives = [d for c in _comments(line + "\n").get(1, []) for d in parse_ignores(c)[0]]
    return _covers(directives, finding.rule)


def apply_ignores(findings, path, problems: list | None = None) -> tuple[list, int]:
    """The findings not hidden by a `# pv: ignore` comment on their line, and how many were hidden.
    Malformed or unknown directives on those lines are appended to `problems` as text, when it is given."""
    root, texts = Path(path), {}
    kept, seen = [], set()
    for f in findings:
        if f.path not in texts:
            texts[f.path] = _comments("\n".join(_lines(root, f.path, {})) + "\n")
        directives = []
        for c in texts[f.path].get(f.line, []):
            found, bad = parse_ignores(c)
            directives += found
            for b in bad:
                if problems is not None and (f.path, f.line, b) not in seen:
                    seen.add((f.path, f.line, b))
                    problems.append(f"{f.path}:{f.line}: {b}")
        if not (f.rule and _covers(directives, f.rule)):
            kept.append(f)
    return kept, len(findings) - len(kept)


def _key(root: Path, f, cache: dict) -> tuple[str, str, str]:
    return (Path(f.path).as_posix(), f.rule, _line_text(root, f, cache))


def write_baseline(findings, path, out) -> int:
    """Write every finding with a rule to the baseline file `out`; returns how many were written."""
    root, cache = Path(path), {}
    rows = sorted(_key(root, f, cache) for f in findings if f.rule)
    data = {"version": BASELINE_VERSION, "tool": "physverify scan",
            "findings": [{"path": p, "rule": r, "line_text": t} for p, r, t in rows]}
    Path(out).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return len(rows)


def apply_baseline(findings, path, baseline) -> tuple[list, int]:
    """The findings not listed in the baseline file, and how many were left out.

    Each baseline entry matches one finding, so a second copy of a known finding on a new line is still reported.
    """
    data = json.loads(Path(baseline).read_text(encoding="utf-8"))
    if data.get("version") != BASELINE_VERSION:
        raise ValueError(f"{baseline}: baseline version {data.get('version')!r}, expected {BASELINE_VERSION}")
    known = Counter((e["path"], e["rule"], e["line_text"]) for e in data["findings"])
    root, cache, kept = Path(path), {}, []
    for f in findings:
        k = _key(root, f, cache)
        if f.rule and known[k] > 0:
            known[k] -= 1
        else:
            kept.append(f)
    return kept, len(findings) - len(kept)


def changed_files(path, ref: str) -> set[str]:
    """Python files under `path` that differ from the git revision `ref` (or are new and untracked), as paths
    relative to `path` like the findings use. Raises RuntimeError when git cannot answer."""
    root = Path(path)
    where = root if root.is_dir() else root.parent
    out = set()
    # NUL-delimited paths are emitted verbatim, including non-ASCII and newline characters.
    for cmd in (["git", "diff", "--name-only", "-z", "--relative", "--diff-filter=ACMR", ref, "--"],
                ["git", "ls-files", "-z", "--others", "--exclude-standard"]):
        r = subprocess.run(cmd, cwd=where, capture_output=True, stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            detail = os.fsdecode(r.stderr).strip()[:200]
            raise RuntimeError(f"{' '.join(cmd[:2])} failed: {detail}")
        out.update(Path(os.fsdecode(name)).as_posix() for name in r.stdout.split(b"\0") if name.endswith(b".py"))
    if not root.is_dir():
        return {root.name} & out  # git ran in the file's folder, so the file is listed by its name
    return out


def only_changed(findings, path, ref: str) -> tuple[list, int]:
    """The findings in files changed since `ref`, and how many in unchanged files were left out."""
    changed = changed_files(path, ref)
    kept = [f for f in findings if Path(f.path).as_posix() in changed]
    return kept, len(findings) - len(kept)
