"""physverify scan --run: each probe finds its seeded defect and stays quiet on correct code."""

import textwrap

import pytest

from physverify.cli import main
from physverify.probes import DEFAULT_PROBES, PROBES, REMOVED_PROBES, SKIP, probe
from physverify.scan import NOTE, WARN


def _write(tmp_path, name, src):
    p = tmp_path / name
    p.write_text(textwrap.dedent(src), encoding="utf-8")
    return p


def _by(findings, stage):
    return [f for f in findings if f.stage == stage]


def test_jump_at_branch_point(tmp_path):
    # J400-style: the inner formula is off by a factor at rho = d/2
    _write(tmp_path, "field.py", '''
        def potential(rho, d=1.0):
            if rho < d / 2:
                return 2.0 * rho**2 / d**2
            return 1.0 - 2.0 * (d - rho)**2 / d**2 + 0.5
        def smooth(rho, d=1.0):
            if rho < d / 2:
                return 2.0 * rho**2 / d**2
            return 1.0 - 2.0 * (d - rho)**2 / d**2
        ''')
    b = _by(probe(tmp_path, probes=["branches"]), "branches")
    assert len(b) == 1 and "potential" in b[0].message and "d / 2" in b[0].message


def test_smoke_crash_and_timeout(tmp_path):
    _write(tmp_path, "crash.py", "x = [1, 2]\nprint(x[3])\n")
    _write(tmp_path, "slow.py", "while True:\n    pass\n")
    _write(tmp_path, "fine.py", "print(1 + 1)\n")
    s = {f.path: f for f in _by(probe(tmp_path, probes=["smoke"], timeout=5), "smoke")}
    assert s["crash.py"].level == WARN and "IndexError" in s["crash.py"].message
    assert s["slow.py"].level == SKIP
    assert "fine.py" not in s


def test_scripts_are_not_imported_for_function_probes(tmp_path):
    _write(tmp_path, "script.py", '''
        def potential(rho, d=1.0):
            if rho < d / 2:
                return 2.0 * rho**2 / d**2
            return 1.0 - 2.0 * (d - rho)**2 / d**2 + 0.5
        open("touched", "w").close()
        ''')
    assert _by(probe(tmp_path, probes=["branches"]), "branches") == []
    assert not (tmp_path / "touched").exists()


def test_cli_run_flag(tmp_path, capsys):
    _write(tmp_path, "field.py", '''
        def potential(rho, d=1.0):
            if rho < d / 2:
                return 2.0 * rho**2 / d**2
            return 1.0 - 2.0 * (d - rho)**2 / d**2 + 0.5
        ''')
    assert main(["scan", str(tmp_path), "--only", "branches"]) == 2  # probes need --run
    assert main(["scan", str(tmp_path)]) == 0  # the static scan runs nothing
    capsys.readouterr()
    main(["scan", str(tmp_path), "--run"])
    assert "potential" in capsys.readouterr().out


def test_jump_at_mask_boundary(tmp_path):
    # J400: a mask `inside = r <= d/2` selects the near-field formula; the far-field one does not meet it
    _write(tmp_path, "psf.py", '''
        import numpy as np
        def psf(rho, d):
            r = np.asarray(rho, float)
            out = np.empty_like(r)
            inside = r <= d / 2
            out[inside] = 1.0 + (2 * r[inside] / d) ** 2
            out[~inside] = d / (4 * r[~inside])
            return out
        ''')
    b = _by(probe(tmp_path, probes=["branches"]), "branches")
    assert len(b) == 1 and "rho" in b[0].message


def test_script_that_needs_arguments_is_a_note(tmp_path):
    _write(tmp_path, "convert.py", "import sys\nname = sys.argv[1]\nprint(name)\n")
    s = _by(probe(tmp_path, probes=["smoke"]), "smoke")
    assert len(s) == 1 and s[0].level == NOTE


def test_own_module_in_another_folder_is_found(tmp_path):
    (tmp_path / "lib").mkdir()
    _write(tmp_path / "lib", "physics.py", "def ke(m, v):\n    return 0.5 * m * v * v\n")
    (tmp_path / "scripts").mkdir()
    _write(tmp_path / "scripts", "helpers.py", '''
        from physics import ke
        def energy(m, v, d=1.0):
            if v < d / 2:
                return ke(m, v)
            return ke(m, v) + 0.5
        ''')
    found = probe(tmp_path, probes=["branches"])
    assert not [f for f in found if f.level == SKIP]
    b = _by(found, "branches")
    assert len(b) == 1 and "energy" in b[0].message and b[0].path.startswith("scripts")


def test_package_module_with_top_level_calls_is_probed_not_run(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    _write(pkg, "__init__.py", "")
    _write(pkg, "core.py", '''
        import numpy as np
        REGISTRY = []
        REGISTRY.append("trace")
        def potential(rho, d=1.0):
            if rho < d / 2:
                return 2.0 * rho**2 / d**2
            return 1.0 - 2.0 * (d - rho)**2 / d**2 + 0.5
        ''')
    found = probe(tmp_path, probes=["smoke", "branches"])
    assert [f.stage for f in found] == ["branches"]


def test_probes_given_as_an_iterator_still_run(tmp_path):
    # the name check reads `probes` once before the probes run; an iterator must not be used up by it
    _write(tmp_path, "field.py", '''
        def potential(rho, d=1.0):
            if rho < d / 2:
                return 2.0 * rho**2 / d**2
            return 1.0 - 2.0 * (d - rho)**2 / d**2 + 0.5
        ''')
    as_list = _by(probe(tmp_path, probes=["branches"]), "branches")
    as_iter = _by(probe(tmp_path, probes=iter(["branches"])), "branches")
    assert len(as_list) == 1 and [f.message for f in as_iter] == [f.message for f in as_list]


# --- the six probes removed in 0.11.0 (issue #132) ---

def test_only_smoke_and_branches_are_left():
    assert PROBES == DEFAULT_PROBES == ("smoke", "branches")
    assert not set(REMOVED_PROBES) & set(PROBES)


def test_a_removed_probe_is_refused_with_the_reason(tmp_path):
    with pytest.raises(ValueError, match="deadargs was removed in 0.11.0"):
        probe(tmp_path, probes=["deadargs"])


def test_cli_names_the_removed_probes(tmp_path, capsys):
    assert main(["scan", str(tmp_path), "--run", "--only", "edges,monotone"]) == 2
    assert "edges, monotone were removed in 0.11.0" in capsys.readouterr().err
