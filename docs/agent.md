# Using physverify from an AI coding assistant

An assistant that writes simulation code can make the same mistakes a person does: a wrong sign, a missing factor, an RK stage at the wrong time. The assistant can run the checks itself with `physverify run` or pytest, and a **hook** can run them after every edit. The hook calls the same code as `physverify run` and needs nothing beyond physverify itself.

It is not switched on by installing the package. You add it to your own assistant's configuration, as shown below.

## 0. A prompt you can paste

[Start here](start-here.md#with-an-ai-assistant) has a prompt that asks an assistant to find what the code claims, write each reference from the physics (not from the code), test the claims as pytest tests and report what was and was not tested. An assistant working on physverify itself should read [AGENTS.md](https://github.com/rcgiri-physics/physverify/blob/main/AGENTS.md) in the repository.

### As an agent skill

The same rules are packaged as an [agent skill](https://agentskills.io): the folder [skills/physverify](https://github.com/rcgiri-physics/physverify/tree/main/skills/physverify). Copy that folder into your assistant's skills folder; for Claude Code that is `~/.claude/skills/` (all your projects) or `.claude/skills/` in one project. The assistant then loads it when you ask it to verify a solver. The skill is instructions only and contains no scripts; the steps it describes run your code.

## 1. Write a spec next to the solver

A spec is a `verify_*.py` file that defines `checks()`. [examples/verify_damped_oscillator.py](../examples/verify_damped_oscillator.py) is a complete one. The reference right-hand side in the spec must be written independently of the solver. If the assistant writes both, ask it to derive the reference from the equations, not from its solver.

The hook finds specs in this order:
1. `[tool.physverify] specs = ["path/verify_x.py", ...]` in the project's `pyproject.toml`;
2. otherwise, every `verify_*.py` under the project folder. Hidden folders, virtual environments and build output are skipped.

In both cases a `pyproject.toml` with [`[[tool.physverify.ode]]` tables](declarative.md) is run too.

## 2. Claude Code hook

Add this to `.claude/settings.json` in your project, or to your user settings:

```json
{
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "Edit|Write|MultiEdit",
        "hooks": [{ "type": "command", "command": "physverify hook" }]
      }
    ]
  }
}
```

After each edit to a `.py` file, the hook runs the specs.
- **All checks pass:** it prints nothing and exits 0.
- **A check fails, or a spec cannot be loaded:** it prints a short summary on stderr and exits 2. Claude Code shows that summary to the assistant, which can then fix the code.

Real output for a 10% error in the damping term of the example solver:

```
physverify: 4 of 4 checks did not pass.
- FAIL [mms] midpoint damped oscillator: error does not decrease with resolution (about 0.0114 at the finest level)
- FAIL [reference] midpoint damped oscillator: error does not decrease with resolution (about 0.028 at the finest level)
- FAIL [mms] midpoint damped oscillator (whole trajectory): error does not decrease with resolution (about 0.0207 at the finest level)
- FAIL [patch] midpoint damped oscillator: expected an exact solution to round-off, but the error reaches 0.0152 and shrinks at about order 0.01
Run `physverify run <spec> --html report.html` for convergence plots.
```

The checks run on every Python edit. For a slow suite, list only the fast specs under `[tool.physverify] specs`.

## 3. MCP server (removed)

`physverify mcp` was deprecated in 0.10.0 and removed in 0.11.0, because no one reported using it ([issue 123](https://github.com/rcgiri-physics/physverify/issues/123)). An assistant runs the checks directly with `physverify run`, pytest or `physverify confirm` (see [AGENTS.md](https://github.com/rcgiri-physics/physverify/blob/main/AGENTS.md)). If you used it, pin `physverify<0.11` or switch to one of these commands.

## What has been tested

`tests/test_agent.py` feeds the hook a PostToolUse event for a solver with a seeded 10% damping error and checks that the failure is reported with exit code 2.

These tests simulate the assistant's side. The installed `physverify hook` command was also run by hand on a PostToolUse event, which produced the output above. As of 2026-10-19, it has not been run inside a live Claude Code session.
