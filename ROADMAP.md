# Roadmap

Where physverify stands and what may come next. Nothing here is promised or scheduled; the order is a rough guess at what would help users most. Suggestions are welcome as [GitHub issues](https://github.com/rcgiri-physics/physverify/issues). The roadmap as it stood until 2026-11-28, with the October plan for `scan`, is kept in [docs/history/roadmap-2026-11.md](docs/history/roadmap-2026-11.md).

## Principles

- **Evidence before features.** Independent trial reports (see CONTRIBUTING.md) come before new check families.
- **Independence of the reference is the first concern.** Every recipe and template asks for equations written from the physics, and for a second, independent check.
- **A PASS is a bounded claim.** Every output says what was tested; [What a PASS means](docs/assumptions.md) says what was not.
- **Deepen before widening.** Coverage grows where it adds value for ODE/PDE time integration, convergence or conservation. Statistical (Monte Carlo) checks grow carefully: each new one with its false-alarm rate and power measured over repeated seeds.
- **Every published number is regenerable** with `python scripts/reproduce_all.py`, or says why not.
- **Confirm suspected defects rather than hunt for them.** Reading code (by a person or an AI reviewer) finds many suspicions; physverify settles them by running the code against an independent reference. `scan` stays a fast, safe first pass with no new rules (decided 2026-11-14).

## Released

| Version | Date | Main additions |
|---|---|---|
| 0.5.0 | 2026-10-24 | `physverify scan` (static checks); the benchmark moved out of the installed package |
| 0.6.0 | 2026-10-26 | `scan --run` probes, in the sandbox only |
| 0.7.0 | 2026-10-31 | checks from the daily corpus sessions; `fit_order_error`, `gci`; real tableaux in `check_tableau` |
| 0.8.0 | 2026-11-15 | `physverify confirm`: one suspected defect, one run, one recorded verdict |
| 0.9.0 | 2026-11-21 | checks from the Runge-Kutta table census: Rosenbrock and W-methods, IMEX coupling, dense output |
| 0.9.1 | 2026-11-21 | fixes for checks that could report success when they should not |
| 0.10.0 | 2026-11-30 | 2D and 3D heat checks, long-run energy drift, units, Monte Carlo order; declarative specs, compiled solvers, `mutate`; `scan` in CI; a correctness round and two audit rounds |

## In 0.10.0

Listed under 0.10.0 in the [changelog](CHANGELOG.md):

- **New checks:** 2D and 3D heat equation (`physverify.heat`); long-run energy drift (`physverify.longtime`); comparison with units (`physverify.quantities`, pint optional); `check_order_mc` for Monte Carlo errors with standard errors.
- **New ways to run:** a declarative spec in `pyproject.toml`; compiled solvers through the command line (`physverify.bridge`); `physverify mutate`, which tests whether the specs catch small changes to the solver; an agent skill.
- **`scan` in CI:** rule IDs, `# pv: ignore[RULE]` comments, a baseline file, SARIF and changed-files mode.
- **A correctness round** after an outside review (issues #116 to #121): several specs in one run, the shape of what a solver returns, no PASS from empty or non-finite input, energy-drift and order edge cases, the Monte Carlo path design, scan suppression and `mutate` tracing.
- **Two pre-release audit rounds** (PRs #137 and #138): false verdicts in the order, MMS, tableau, heat, identity, integer, stencil, step-independence and time-grid checks; `--json -` keeps stdout to the JSON; `mutate` never overwrites a recovery copy; solvers are compiled from source, never from a stale `.pyc`.
- **Deprecated:** `physverify mcp` (#123) and the six opt-in `scan --run` probes (#132), all to be removed in 0.11.0. The MCP registry entry is no longer updated (it stays at 0.9.1 until the server is removed).

## Open, in rough order

1. **0.11.0: remove what 0.10.0 deprecated:** `physverify mcp`, the MCP registry files and the README `mcp-name` line, and the six opt-in `scan --run` probes.
2. **Held-out measurement** (#30) on 0.10.0: repositories not used to tune anything, every finding checked by hand, inconclusive results kept apart from confirmed false alarms.
3. **Runge-Kutta catalogue v0.2** ([runge-kutta-catalog](https://github.com/rcgiri-physics/runge-kutta-catalog)): outcomes refreshed from each library, then the IMEX pairs, dense output, splitting and multistep results already checked in the census.
4. **Real steppers whose tables pass:** run a few libraries' own stepping code on an autonomous problem and on y′ = y cos t, with a separate verdict for the endpoint order, the error estimate and the dense output.
5. **A step-size diagnosis for `check_derivative`:** tell "limited by the finite difference" from "really wrong".
6. **Smaller items:** IMEX stiff-order conditions and the time conditions when the parts use different nodes; wave and advection-diffusion checks after heat; whole PDE order studies from SymPy; stochastic checks that stop sampling once the result is decisive.
7. **Next census of hand-copied tables:** quadrature rules first (Gauss-Kronrod, Lebedev, Gauss-Jacobi), then finite-difference stencils, then physical constants against CODATA 2022.
8. **1.0:** freeze the API, remove what is deprecated, and move from Alpha to Beta.

## Not planned

- New `scan` rules or stages (2026-11-14: #17, #18, #19, #20 and #55 closed as not planned).
- A general bug rate for physics code: the corpus counts describe their samples only.
