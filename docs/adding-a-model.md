# Adding a model to test 2

Test 2 reaches a model through an agent CLI: Claude Code for Opus and Fable, Codex for GPT-6.3 Astra. The
code that starts that CLI is an adapter in `test2-freestanding-mujoco/controller/adapters/`. Everything else
is shared by all models: the prompt, the single `run_robot_code` tool, the 60-call budget, the run folder and
the referee. A new model needs a new adapter and nothing else. For a model you host yourself there is a third
adapter that needs no CLI; see [the last section](#a-model-you-host-yourself-the-openai-compatible-adapter).

## What happens in a run

1. `controller/run.py` picks the adapter, creates `runs/<run id>/` (also with `--pod local`), writes `system.md`
   and `prompt.txt`, starts the robot on the pod or on this machine, records the run's provenance and writes
   `run.json`.
2. It builds a `Session` and calls the adapter's `run(session)`.
3. The adapter starts the agent CLI with `controller/robot_mcp.py` as an MCP server. Every `run_robot_code`
   call goes through `controller/core.py`, which ships the program to the pod, runs it there and records
   `step-NNN/` and the timings in `run.json`.
4. When the adapter returns, or raises, run.py reads the simulator's ground truth and writes the referee
   block into `run.json`. If the adapter raised, the error is saved as `session_error` in `run.json`.

## The interface

An adapter is a module in `controller/adapters/` with two names:

- `MODEL_PREFIXES`: a tuple of strings. run.py uses the adapter when `--model` starts with one of them.
- `run(session)`: runs one whole session and returns when it has ended.

and, so that `run.json` records what the model was given ([run-format.md](run-format.md#runjson-provenance)), up to
three more:

- `sent_prompt(session)`: `(system prompt or None, first message)`, exactly as `run()` sends them. run.py saves the
  first message as `prompt.txt` and its hash in `run.json`. Without it the run has no `prompt.txt`.
- `cli_version()`: the CLI's version string, read without a model call (for example `--version`).
- `settings(session)`: optional, the non-secret settings `run()` reads besides `--model` and `--effort`. Never a key
  or a hash of one.

The docstring of [`adapters/__init__.py`](../test2-freestanding-mujoco/controller/adapters/__init__.py "def save_prompt(adapter, session: Session)")
describes all five.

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
- Pass the system prompt unchanged. If the CLI has no system prompt option, put it in the first message, as the
  Codex adapter does, and return exactly what you send from `sent_prompt()`; run.py then saves it as `prompt.txt`
  and records `prompt_via` as `first_message`. Mention that difference when you compare results.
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


def sent_prompt(s: Session) -> tuple[str | None, str]:
    """No system prompt option in this CLI: everything goes in the first message. run.py saves it as prompt.txt."""
    return None, s.system_prompt + "\n\n" + s.first_message


def cli_version() -> str:
    return subprocess.run(["examplecli", "--version"], capture_output=True, text=True, check=True).stdout.strip()


def run(s: Session) -> None:
    env = {k: v for k, v in os.environ.items() if k != "EXAMPLE_API_KEY"}  # plan login only
    mcp = [sys.executable, str(s.mcp_server)]  # give this to the CLI as its only MCP server, with RUN_DIR set
    cmd = ["examplecli", "--model", s.model, "--effort", s.effort, "--json",
           "--mcp-command", " ".join(mcp), "--mcp-env", f"RUN_DIR={s.run_dir}", "--no-other-tools"]
    prompt = sent_prompt(s)[1]
    with tempfile.TemporaryDirectory(prefix="bench-") as cwd, (s.run_dir / "agent_transcript.jsonl").open("w") as out:
        try:
            subprocess.run(cmd, input=prompt, text=True, stdout=out, stderr=subprocess.STDOUT,
                           env=env, cwd=cwd, timeout=s.timeout_s)
        except subprocess.TimeoutExpired:
            pass
```

The flags are made up. Look up how your CLI takes an MCP stdio server and how it turns off its other
tools. `claude_code.py` (about 50 lines) and `codex.py` are the two real examples.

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
`--label example-carry-high`. Then check that `agent_transcript.jsonl` shows only `run_robot_code` calls, that
`run.json` has one step per call, and that `python3 tools/verify_run.py runs/<run id>` reports every file as `same`.
run.py writes the run folder into `runs/` even with `--pod local`; move a local test run out before you commit
anything ([open question 17](open-questions.md#17-keep-local-model-runs-out-of-runs)). For Harness 2 carry runs, `tools/effort_sweep.py --glob
'*-example-carry-*'` makes the same results table as the Astra sweep, if each folder name ends with the
effort level.

## A model you host yourself: the OpenAI-compatible adapter

`controller/adapters/openai_compat.py` talks to any server that speaks the OpenAI chat completions protocol with
tool calls. Ollama, the llama.cpp server, vLLM and LM Studio all offer that protocol. There is no agent CLI in
between: the adapter sends the conversation over HTTP, runs every `run_robot_code` call itself through
`core.call_tool`, the same function `robot_mcp.py` uses, and sends the result back. The step folders, notes,
timings, images and `run.json` come out the same as with the other two adapters.

Nothing in this repository has been run against a real model through this adapter. It has only been tested
against a scripted fake server (`tests/test_openai_compat.py`), including one full stand episode on the local
simulator in which the fake server sends `tests/stand.py` as its tool call. So there is no claim here that any
model can do the task, or even that a given model and server will work with the adapter.

### Pointing it at a local server

Start your server with the model loaded, then pick the adapter with a model name that starts with
`openai-compat:`. The part after the prefix is the name the server knows the model by, and it is sent as is:

```
export OPENAI_COMPAT_BASE_URL=http://127.0.0.1:11434/v1
.venv/bin/python test2-freestanding-mujoco/controller/run.py --pod local --cond harness --scenario stand \
    --label harness-stand-mymodel-1 --model openai-compat:<model name> --effort none --max-calls 20
```

| Variable | What it does |
|---|---|
| `OPENAI_COMPAT_BASE_URL` | The server's address up to and including `/v1`. Default `http://127.0.0.1:11434/v1`. The adapter posts to `<base URL>/chat/completions`. Each server has its own default port (Ollama 11434, llama.cpp 8080, vLLM 8000, LM Studio 1234); use the address your server prints when it starts. |
| `OPENAI_COMPAT_MODEL` | The model name, used only when `--model` is plain `openai-compat`. A name in `--model` is better, because `run.json` records it. |
| `OPENAI_COMPAT_API_KEY` | Optional. Leave it unset if the server needs no key. Sent as a bearer token. |
| `OPENAI_COMPAT_EXTRA` | Optional JSON object added to every request, for example `{"temperature": 0.2, "stream": true}`. It is written to the transcript, so keep secrets out of it. |
| `OPENAI_COMPAT_IMAGES` | `1` (default) sends camera frames as image parts. `0` is for text-only models: the frames are still saved in the run folder, and the model is told it was not shown them. |

`--effort` is not sent to the server. run.py records it in `run.json` as part of the model field, so for this
adapter it is only a label. Use `--effort none`, or put `"reasoning_effort"` in `OPENAI_COMPAT_EXTRA`, in which
case it must equal `--effort` or the session refuses to start.

### What the model and server need

- Tool calls in the OpenAI format: the request carries `tools`, the reply carries `tool_calls`. A reply without
  tool calls counts as the model's final answer and ends the session, so a server or model that cannot call tools
  ends every session after one reply. Some servers return tool calls only when started with a chat template or
  option that supports them; check your server's documentation.
- Images are optional (`OPENAI_COMPAT_IMAGES=0`). When they are on, the frames go in a user message after the tool
  results, because many servers accept only text in tool messages.
- A long enough context. The whole conversation, frames included, is sent with every request. If the server
  rejects a request as too long, the session ends with that error.

The loop ends on a reply without tool calls; one reply after core.py turns down a call because the call budget is
used up or the task is already marked finished; after `max_calls + 8` replies; when the time limit
(`--timeout-h`) has passed; or on an error. Server errors 408, 409, 425, 429 and 5xx, dropped connections and
replies that cannot be read are retried up to five times, after 1, 2, 4, 8 and 16 s (or the server's
`Retry-After`). Any other HTTP error, 401 and 403 included, ends the session at once, and run.py records it as
`session_error`.

The model name the server reports in each reply is recorded in the transcript, but not checked against the one
that was asked for, because servers fill that field in different ways.

### The transcript

`agent_transcript.jsonl` is the adapter's own record, not a vendor's event stream. Each line is one JSON object
with a `type`: `session` (the endpoint, model, extra fields, image setting, limits and the tool definition), then
every `message` of the conversation once and in order, a `request` and a `response` line for every HTTP call
(retries included), and an `end` line with the reason the session stopped. Image data is not repeated: an image
part names the PNG in the step folder and its SHA-256. The adapter's docstring describes every field, and
`schemas/run-test2.schema.json` has a schema for one line (`$defs/openai_compat_transcript_line`).
`tests/test_run_structure.py` checks such a transcript against the step folders the same way it checks the Claude
Code and Codex formats, and `tools/build_site.py` renders such runs.

### Before you run it: the risks

In local mode (`--pod local`) every program the model writes runs on your computer as your own user. It can read
your files, SSH keys and saved credentials, use your network and delete things; nothing in local mode stops it,
and a buggy program can do damage by accident. A model you host yourself is no safer here than a hosted one. Run
the whole thing, model server included, inside a throwaway virtual machine or container that has none of your
files or credentials. [quickstart-local.md](quickstart-local.md#the-risk-local-mode-is-not-a-sandbox) has the full
explanation.

The adapter refuses to send `OPENAI_COMPAT_API_KEY` over plain http to an address that is not this machine, does
not follow redirects and does not use a proxy for local addresses. The key is never written to the transcript,
the run folder or stderr. Text that contains it is redacted, and a tool call whose arguments contain it is not run.

### Comparing results

Results from this adapter are not comparable with the published runs unless they are made with the same
sandboxed pod setup (`pod/setup.sh`, `pod/install.sh`, `plant/exec_code.py`). In local mode a program can read the
scene model, talk to the operator socket and, in the bare setup, import MuJoCo, which the pod rules out. Even on a
pod the tool loop is this adapter's own rather than a vendor CLI, so say which adapter, server and server version
you used when you report a result.

### Testing it without a model

```
python -m pytest tests/test_openai_compat.py
TEST2_SIM_PYTHON=.venv/bin/python python -m pytest tests/test_openai_compat.py -k end_to_end
```

The first line needs only the check dependencies. The second runs the full stand episode on the local simulator
with the fake server in place of the model; it needs a Python with MuJoCo (from the quickstart) and the built model
files, and it skips without them.
