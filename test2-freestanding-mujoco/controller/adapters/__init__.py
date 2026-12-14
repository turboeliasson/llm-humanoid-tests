"""Model adapters: how controller/run.py starts one agent session.

An adapter is a module in this package that defines two names:

    MODEL_PREFIXES   tuple of strings. run.py uses this adapter when --model starts with one of them.
    run(session)     run one whole session and return when it has ended. It must write the agent's own
                     event log to session.run_dir / "agent_transcript.jsonl". It may raise if the session
                     could not start or ended abnormally; run.py records the error and still runs the referee.

Rules every adapter follows:

- The model acts only through the run_robot_code tool. Start session.mcp_server (controller/robot_mcp.py)
  as an MCP stdio server with RUN_DIR=session.run_dir in its environment, and turn off every other tool the
  agent CLI has (shell, file edits, web search, sub-agents).
- Subscription login only: run the vendor's CLI with its normal plan login and keep API keys out of its
  environment.
- Do not touch the robot, the referee or run.json. robot_mcp.py records every tool call and run.py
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
