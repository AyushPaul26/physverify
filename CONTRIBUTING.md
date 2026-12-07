# Contributing

Thanks for your interest. physverify is actively evolving, and contributions and test cases from the computational physics community are what make its results trustworthy. You do not need to be an expert programmer: several of the most useful contributions below need no change to physverify's code at all.

## What physverify is

This wording is fixed. Use it, unchanged, wherever the project describes itself: the README, the docs home page, the GitHub About box, the PyPI summary, `CITATION.cff`, the CLI help and any paper.

> **physverify — code verification for numerical simulation**
>
> Test whether simulation code behaves as the mathematics predicts. Check convergence order, agreement with exact or manufactured solutions, conservation laws, and time-integration coefficients.

- **Name:** `physverify`, all lower case, for the package, the import, the command, the repository and the GitHub Action.
- **Scope:** code verification in the sense of Roache and of Oberkampf and Roy: does the code solve its equations correctly? Not validation against experiment, and not uncertainty quantification. The strongest coverage is ODE time integration; PDEs are covered in selected cases.
- **The main way in** is verifying simulation code with reusable checks (Python, CLI, pytest, CI). `physverify confirm` (one suspected defect), `physverify scan` (reading without running) and the MCP server (deprecated) are helpers, documented on their own pages. In every case the reference comes from the physics, never from the code under test.
- New studies and new kinds of checks fit under this description. They add examples and evidence; they do not change the description. The GitHub Action and the MCP server have their own short descriptions that say what each one does.

## Help wanted

1. **A trial report on your own solver (most wanted).** Install physverify from PyPI, write a spec for a solver you know well, and tell us how it went: what was flagged, what was missed, and where you got stuck. Even "everything passed in 20 minutes" is useful. Use the [trial report template](https://github.com/rcgiri-physics/physverify/issues/new?template=trial_report.md).
2. **A blind test.** Make a few copies of your solver with bugs you choose (and keep one correct copy), without telling us which is which. Run physverify on all of them and report, for each: detected, missed, false alarm, or could not be set up. Results from someone other than the author are the evidence the project needs most; they will be published in `results/independent/` (anonymously if you prefer), misses first.
3. **New seeded bugs.** Of the benchmark's 38 bugs, 37 were written by the author (who also wrote the checks) and one by an outside contributor. A bug written by someone else, added to one of the problems in `benchmark/pvbench/problems/` with its expected symptom, tests the checks more fairly.
4. **Adapters for common solver styles,** for example a SciPy `solve_ivp`-style function, or a solver that writes its output to files.
5. **Documentation:** a step that confused you, a missing example, a typo. Small pull requests are welcome.
6. **Exact reference solutions** from your field (with a citation), for `physverify.references`.
7. **Run `physverify scan` on code you know** and tell us about every WARN: real, harmless, or a false alarm. This is how each check gets a false-alarm rate on real code (see "Test each feature on as many repositories as possible" in the [roadmap until 2026-11](docs/history/roadmap-2026-11.md)).

8. **An AI review run, with any model you have (free tiers are fine).** Pick a public physics repository with a bug that its maintainers have since fixed and that is documented in an issue or commit. Export the commit before the fix without its history (`git archive <commit> | tar -x -C review/`), open a new chat, and give the model read-only access with exactly this prompt:

   > Review this physics simulation repository for bugs in the physics or numerics. For each: file, line, what is wrong, how sure you are (high/medium/low). Bugs only, no style.

   Send us the model name, the date, the repository and both commits, and the full answer, in a [trial report](https://github.com/rcgiri-physics/physverify/issues/new?template=trial_report.md). Runs on a repository without a known bug are just as useful, because they measure false alarms. We score every run the same way and check unmatched claims with a run before counting them ([Checking an AI code review](https://rcgiri-physics.github.io/physverify/ai-review/)).

Everyone taking part is asked to follow the [code of conduct](CODE_OF_CONDUCT.md). Questions are welcome as [question issues](https://github.com/rcgiri-physics/physverify/issues/new?template=question.md). If you work with an AI assistant, point it to [AGENTS.md](AGENTS.md), and say in the pull request that it helped.

## Reporting a problem

- **A check that fails when it should pass, or passes when it should fail:** use the [bug report template](https://github.com/rcgiri-physics/physverify/issues/new?template=bug_report.md) with a minimal example and the output. First read [Troubleshooting](https://rcgiri-physics.github.io/physverify/troubleshooting/): many failures come from the spec or the adapter, not the solver.

## Changing the code

As in many open-source projects, good first issues are kept for people making their first contributions. After two merged pull requests, please pick from **help wanted** or other open issues instead, and keep at most two pull requests open at a time.

Fork, make a branch, and open a pull request. Run the tests first:

```bash
pip install -e ".[dev]"
python -m pytest -q
```

- `tests/test_seeded_bugs.py` requires the committed tables in `results/` to match a fresh run, and `tests/test_figures.py` does the same for the figures. If your change alters them on purpose, run `python scripts/reproduce_all.py` and commit the new files (see [results/README.md](results/README.md)).
- `tests/test_docs_examples.py` re-runs every example in `docs/examples/` and compares its output with `docs/examples/output/`.
- The installed package, `src/physverify/`, holds only the checks and imports only NumPy at import time. The benchmark (seeded-bug problems, adapters, detection tables, mutation runs) is in `benchmark/pvbench/` and is not installed.
- Where things are in `src/physverify/`: `order.py` (observed order and the PASS/FAIL rules), `mms.py` and `studies.py` (manufactured, reference, invariant and patch studies), `butcher.py` (Runge-Kutta, Rosenbrock, IMEX and dense-output order conditions), `heat.py`, `longtime.py`, `operators.py`, `identities.py`, `quantities.py`, `fluxes.py` and `stencils.py` (the other check families), `references.py` (exact references), `stochastic/` (Ising and Ito checks), `loaders.py` (importing other people's code), `report.py`, `cli.py` and `pytest_plugin.py` (running specs), `declarative.py` (specs in `pyproject.toml`), `bridge.py` (compiled solvers), `mutate.py`, `confirm.py` and `smoke.py` (the commands of the same name), and `scan.py` with `stages/` and `probing/` (`physverify scan`).
- Before adding a new kind of check, open an issue first. New checks should deepen what exists (ODE and PDE time integration, convergence, conservation) rather than widen the scope; see the principles in [ROADMAP.md](ROADMAP.md).

### Adding an exact reference

A function in `physverify.references` is what other people's results are compared with, so a wrong value there would report bugs that are not there. What it needs:

- **The right formula, from a source.** Cite a textbook or paper in the docstring, and check the function against something independent of it: plug it into its own equation (`physverify.residual.check_residual`), compare it with a high-accuracy numerical solve, or check an invariant such as energy, a mean or a symmetry.
- **Accurate values for physically sensible inputs.** Test ordinary cases and the limits that matter physically, such as t = 0, long times, zero damping or noise, and arrays as well as scalars.
- **A clear `ValueError` for inputs it cannot handle,** such as a negative time or a parameter out of range, instead of a wrong number.

It does not need to be accurate to the last bit at extreme floating-point inputs (values near 1e308, subnormal numbers). If you find such a case, say so in the docstring or open an issue; a reference that raises an error there is fine.

### How pull requests are reviewed

Every pull request is read and run by the maintainer, often with help from an automated review. Besides the usual requirements (tests that can fail, docs, staying within the linked issue), the maintainer decides which findings block the merge. As a rule, a wrong value or a wrong verdict from a check, for an input someone could realistically use, is fixed before merging, however many review rounds that takes. Cases that need extreme inputs, or that raise a clear error rather than give a wrong answer, usually go into the documentation or a follow-up issue, so the pull request is not held up. You are welcome to fix your own pull request; for small or urgent fixes the maintainer may push to it and will say so in a comment.
