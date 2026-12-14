"""Model adapters: how controller/run.py starts one agent session.

An adapter is a module in this package that defines two names:

    MODEL_PREFIXES   tuple of strings. run.py uses this adapter when --model starts with one of them.
    run(session)     run one whole session and return when it has ended. It must write the agent's own
                     event log to session.run_dir / "agent_transcript.jsonl". It may raise if the session
                     could not start or ended abnormally; run.py records the error and still runs the referee.

and, so that a run records what the model was given (controller/provenance.py), up to three more:

    sent_prompt(session)  (system prompt or None, first user message): exactly the text run() gives the model.
                          None means there is no system prompt option and the prompt is inside the first
                          message. run.py saves the first message as prompt.txt (save_prompt below) and its
                          hash in run.json.
    cli_version()         the agent CLI's version string, read without a model call (for example `--version`).
                          It may raise; run.py then records why the version is missing. An adapter without a
                          CLI raises NotImplementedError with a short explanation, which is recorded as is.
    settings(session)     optional: the non-secret settings run() reads besides --model and --effort (for
                          example from environment variables), as a JSON object. Never a key or a hash of one.

Rules every adapter follows:

- The model acts only through the run_robot_code tool, and every call goes through core.call_tool, which
  records it. An adapter around an agent CLI (claude_code, codex) starts session.mcp_server
  (controller/robot_mcp.py, which calls core.call_tool) as an MCP stdio server with RUN_DIR=session.run_dir
  in its environment, and turns off every other tool the CLI has (shell, file edits, web search, sub-agents).
  An adapter without a CLI (openai_compat) runs the tool loop itself and calls core.call_tool directly; it
  does not use session.mcp_server.
- No paid API use behind the user's back: an adapter around a vendor's CLI runs it with its normal plan login
  and keeps API keys out of its environment. openai_compat talks to a server the user points it at, and sends
  an API key only if the user sets one (see its docstring); it never writes the key to the run folder.
- Do not touch the robot, the referee or run.json. core.call_tool records every tool call and run.py
  scores the episode.

Adapters only use the standard library at import time, so `run.py --help` works without any agent CLI
installed. See docs/adding-a-model.md for a walkthrough.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path

# Checked in this order. claude_code is also the fallback, which keeps the old default for any model name.
ADAPTERS = ("codex", "openai_compat", "claude_code")
FALLBACK = "claude_code"
PROMPT_FILE = "prompt.txt"     # the first user message as sent, in every run folder (save_prompt)


@dataclass(frozen=True)
class Session:
    system_prompt: str   # prompts/<cond>.md, unchanged
    first_message: str   # "Task: ...\n\nStart by observing the robot with run_robot_code."
    run_dir: Path        # runs/<run id>/, already holds run.json; write agent_transcript.jsonl here
    mcp_server: Path     # controller/robot_mcp.py
    model: str           # --model as given to run.py
    effort: str          # --effort as given to run.py
    timeout_s: float     # end the session after this many seconds of wall time
    max_calls: int       # tool-call budget; robot_mcp.py enforces it, an adapter may also cap turns


def for_model(model: str):
    """Return the adapter module for a model name."""
    for name in ADAPTERS:
        mod = importlib.import_module(f"{__name__}.{name}")
        if model.startswith(mod.MODEL_PREFIXES):
            return mod
    return importlib.import_module(f"{__name__}.{FALLBACK}")


def save_prompt(adapter, session: Session) -> bool:
    """Write the first user message, exactly as ADAPTER sends it, to session.run_dir / "prompt.txt" (UTF-8).
    run.py has already saved the prompt file itself as system.md. Returns False for an adapter without
    sent_prompt(), which then leaves no prompt.txt."""
    if not hasattr(adapter, "sent_prompt"):
        return False
    (session.run_dir / PROMPT_FILE).write_text(adapter.sent_prompt(session)[1], encoding="utf-8")
    return True
