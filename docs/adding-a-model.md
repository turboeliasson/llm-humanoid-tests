# Adding a model to test 2

Test 2 reaches a model through an agent CLI: Claude Code for Opus and Fable, Codex for GPT-6.3 Astra. The
code that starts that CLI is an adapter in `test2-freestanding-mujoco/controller/adapters/`. Everything else
is shared by all models: the prompt, the single `run_robot_code` tool, the 60-call budget, the run folder and
the referee. A new model needs a new adapter and nothing else.

## What happens in a run

1. `controller/run.py` creates `runs/<run id>/`, writes `run.json` and `system.md`, and starts the robot on
   the pod.
2. It builds a `Session` and calls `for_model(args.model).run(session)`.
3. The adapter starts the agent CLI with `controller/robot_mcp.py` as an MCP server. Every `run_robot_code`
   call goes through `controller/core.py`, which ships the program to the pod, runs it there and records
   `step-NNN/` and the timings in `run.json`.
4. When the adapter returns, or raises, run.py reads the simulator's ground truth and writes the referee
   block into `run.json`. If the adapter raised, the error is saved as `session_error` in `run.json`.

## The interface

An adapter is a module in `controller/adapters/` with two names:

- `MODEL_PREFIXES`: a tuple of strings. run.py uses the adapter when `--model` starts with one of them.
- `run(session)`: runs one whole session and returns when it has ended.

`session` is an `adapters.Session`:

| Field | What it is |
|---|---|
| `system_prompt` | the text of `prompts/<cond>.md`, unchanged |
| `first_message` | `Task: ...` followed by `Start by observing the robot with run_robot_code.` |
| `run_dir` | the run folder. Write the CLI's event log to `run_dir / "agent_transcript.jsonl"` |
| `mcp_server` | path to `controller/robot_mcp.py`, an MCP stdio server |
| `model`, `effort` | `--model` and `--effort` as given to run.py |
| `timeout_s` | stop the session after this many seconds |
| `max_calls` | the tool-call budget. robot_mcp.py enforces it, but you can also cap turns |

Add the module name to `ADAPTERS` in `adapters/__init__.py`, before `claude_code`. Any model name that no
adapter claims goes to `claude_code`, which keeps the old default.

## Rules that keep runs comparable

- The only tool is `run_robot_code`. Start `mcp_server` with `sys.executable` and `RUN_DIR=<run_dir>` in its
  environment. Turn off everything else the CLI has: shell, file edits, web search, sub-agents, plugins, and
  any MCP servers or settings from the user's own config.
- Pass the system prompt unchanged. If the CLI has no system prompt option, put it in the first message and
  save exactly what you sent, as the Codex adapter does with `prompt.txt`. Mention that difference when you
  compare results.
- Start the CLI in an empty temporary directory, so the model can't read the repo or the run logs.
- Use the vendor's subscription login if the CLI has one, and keep API keys out of the CLI's environment.
  The Claude Code adapter removes `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN`. The Codex adapter forces
  the ChatGPT login and passes only `HOME`, `PATH`, `USER`, `LANG`, `TMPDIR` and `CODEX_HOME`. If your CLI only
  works with an API key, say so in the adapter's docstring.
- Save the CLI's own event stream as `agent_transcript.jsonl` without editing it. Extra files such as
  stderr logs are fine.
- Stop the CLI after `timeout_s`, including its child processes.
- If the CLI can tell you which model and effort it actually ran with, check that and raise on a mismatch.
  The Codex adapter does this in `verify()`, because a CLI that silently swaps an effort level would make
  the results wrong without anyone noticing.
- Leave `run.json` and the `step-NNN/` folders alone. core.py and run.py write them.
- Import only the standard library at module level, so `run.py --help` works without the CLI installed.

## A skeleton

```python
"""Example adapter: one session of `examplecli`, plan login only."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

from . import Session

MODEL_PREFIXES = ("example-",)


def run(s: Session) -> None:
    env = {k: v for k, v in os.environ.items() if k != "EXAMPLE_API_KEY"}  # plan login only
    mcp = [sys.executable, str(s.mcp_server)]  # give this to the CLI as its only MCP server, with RUN_DIR set
    cmd = ["examplecli", "--model", s.model, "--effort", s.effort, "--json",
           "--mcp-command", " ".join(mcp), "--mcp-env", f"RUN_DIR={s.run_dir}", "--no-other-tools"]
    prompt = s.system_prompt + "\n\n" + s.first_message  # only if the CLI has no system prompt option
    (s.run_dir / "prompt.txt").write_text(prompt)
    with tempfile.TemporaryDirectory(prefix="bench-") as cwd, (s.run_dir / "agent_transcript.jsonl").open("w") as out:
        try:
            subprocess.run(cmd, input=prompt, text=True, stdout=out, stderr=subprocess.STDOUT,
                           env=env, cwd=cwd, timeout=s.timeout_s)
        except subprocess.TimeoutExpired:
            pass
```

The flags are made up. Look up how your CLI takes an MCP stdio server and how it turns off its other
tools. `claude_code.py` (about 40 lines) and `codex.py` are the two real examples.

## Checking it before a real run

Without a robot or a model:

```
python3 test2-freestanding-mujoco/controller/run.py --help
python3 -c "import sys; sys.path.insert(0, 'test2-freestanding-mujoco/controller'); from adapters import for_model; print(for_model('example-1').__name__)"
```

The second line should print `adapters.example`. To test the session code itself, put a small fake
`examplecli` script first on `PATH` that prints a few JSON lines and exits, call `run()` on a scratch folder,
and check which files it wrote and which environment variables the fake received.

With a robot: start a run with a label that names the model and effort, for example
`--label example-carry-high`. Then check that `agent_transcript.jsonl` shows only `run_robot_code` calls and
that `run.json` has one step per call. For Harness 2 carry runs, `tools/effort_sweep.py --glob
'*-example-carry-*'` makes the same results table as the Astra sweep, if each folder name ends with the
effort level.
