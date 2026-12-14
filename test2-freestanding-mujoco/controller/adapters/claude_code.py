"""Claude Code adapter: one long `claude -p` session, stream-json in and out, subscription login only.

This is the session code that produced every Claude run in runs/ (Opus 5.5 and Fable 5.2), moved here from
run.py without changes. Claude Code gets the prompt as its system prompt, the run_robot_code MCP server as its
only tool, no settings files and no session persistence. ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN are
removed from its environment so it can only use the claude.ai plan login.

Writes agent_transcript.jsonl (Claude Code's stream-json output, stderr included). run.py saves prompt.txt.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from . import Session

MODEL_PREFIXES = ("claude", "opus", "sonnet", "haiku", "fable")


def run(s: Session) -> None:
    mcp = {"mcpServers": {"robot": {"command": sys.executable, "args": [str(s.mcp_server)], "env": {"RUN_DIR": str(s.run_dir)}}}}
    first = json.dumps({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": s.first_message}]}}) + "\n"
    empty = Path(os.environ.get("TMPDIR", "/tmp")) / f"bench-{s.run_dir.name}"
    empty.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}  # subscription login only
    env.update(RUN_DIR=str(s.run_dir), MCP_TOOL_TIMEOUT="3600000", MCP_TIMEOUT="60000")
    cmd = ["claude", "-p", "--input-format", "stream-json", "--model", s.model, "--effort", s.effort, "--system-prompt", s.system_prompt,
           "--mcp-config", json.dumps(mcp), "--strict-mcp-config", "--tools", "", "--allowedTools", "mcp__robot__run_robot_code",
           "--output-format", "stream-json", "--verbose", "--setting-sources", "", "--no-session-persistence",
           "--max-turns", str(s.max_calls + 8)]
    with (s.run_dir / "agent_transcript.jsonl").open("w") as out:
        try:
            subprocess.run(cmd, input=first, text=True, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(empty), timeout=s.timeout_s)
        except subprocess.TimeoutExpired:
            pass


def sent_prompt(s: Session) -> tuple[str | None, str]:
    """(system prompt, first user message) as run() sends them: the prompt file unchanged through --system-prompt,
    and the first message as the one stream-json user turn."""
    return s.system_prompt, s.first_message


def cli_version() -> str:
    """`claude --version`, which prints the version and makes no model call."""
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    return subprocess.run(["claude", "--version"], capture_output=True, text=True, timeout=30, check=True,
                          env=env, stdin=subprocess.DEVNULL).stdout.strip()
