# What a PASS means

A PASS means the checks found nothing wrong. It does not prove the simulation correct. Each check family rests on assumptions; when one is false, a check can pass on wrong code.

| Family | Assumes | Independent of the code? |
|---|---|---|
| Manufactured solutions | The reference equations are right; the solution is smooth; the steps are in the asymptotic range; the adapter adds the source where the solver evaluates the right-hand side. | Only if the reference equations were written from the physics, not copied from the code. |
| Reference solutions | The same, plus a trustworthy reference integrator (RK4 at fine steps). | Same as above. |
| Conserved quantities | The quantity really is conserved (or its budget is known) for this problem. | Yes, if it comes from the physics. A good second check. |
| Known limits | The limit is exact and the code can reach it. | Yes. |
| Patch tests | The scheme represents the chosen solution exactly (see [patch test theory](patch.md)). | Yes, but only for the parts of the scheme the patch touches. |
| Runge-Kutta tables | The table you pass is the one the code uses. | Yes: pure algebra on the coefficients. |

## A check that shares the code's mistake

The solver below should solve a spring, x'' = -omega² x, but has the sign of the force wrong. The reference right-hand side was written by looking at the solver, so it has the same wrong sign:

```python
--8<-- "docs/examples/shared_sign_error.py"
```

```text
--8<-- "docs/examples/output/shared_sign_error.txt"
```

Both order checks pass, because the code converges at second order, to the wrong equations. The energy check fails, because energy conservation comes from the physics and not from the code. **Always include at least one check that is independent of how the equations were typed in:** a conserved quantity, a known limit or an exact solution.

## Known limits

- **Coverage.** Fixed-step ODE solvers get the full treatment: manufactured solutions, reference solutions, conservation, patch tests and the Runge-Kutta table checks. PDEs are covered in selected cases: the 1D heat equation and Sod's shock tube in the benchmark, and the 2D and 3D heat equation in `physverify.heat`. `physverify.symbolic` derives PDE source terms with SymPy (optional), but does not run a whole PDE order study for you.
- **Patch tests** need a manufactured solution the scheme reproduces exactly. Finding one is easy for explicit Runge-Kutta methods (a solution linear in t) and for a three-point stencil with forward Euler, and can be hard or impossible for other schemes. Studies that refine only the time step or only the grid isolate one kind of error to leading order only: the time-stepping error is itself smoothed by the discrete Laplacian, a cross term of order dt dx^2.
- **The noise floor** in `check_order` is 1e-12, or 1e-13 times the size of the solution if that is larger (`physverify.order.effective_floor`). Round-off grows with the number of steps too, so very long runs may need a larger floor.
- **Manufactured solutions need a way to add a source term.** A code without one needs a small adapter, and an adapter can itself be wrong.
- **Monte Carlo order fits** (`check_order_mc`) assume new random paths for every step size; see [Order of convergence](checks/order.md).
- No claim is made that physverify finds bugs outside the cases it was tested on.

## Checklist before trusting a PASS

- Are the reference equations written from the physics (paper, textbook, notes), not copied from the code?
- Are units and signs stated, and do they match the code's conventions?
- Are initial and boundary conditions checked separately (they are easy to get wrong and a convergence study may not reach them)?
- Does the test reach the part of the state space where bugs hide (large amplitudes, boundaries, odd grid sizes)?
- Is there a second, independent check, such as a conserved quantity or a limiting case?
- Does the check measure the number you report? An order check on the smooth part of a run does not cover contacts, switches or other events, or a number taken over them (see [pitfalls](pitfalls.md#checking-the-trajectory-reporting-something-else)).
