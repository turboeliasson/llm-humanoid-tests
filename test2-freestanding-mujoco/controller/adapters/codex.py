"""Codex adapter: one `codex exec` session signed in with a ChatGPT plan, subscription login only.

The GPT-6.3 Astra runs in runs/*-astra63-carry-* were made with the script this adapter was ported from, before
adapters existed, which is why their run.json has no adapter field. What it does:

- Runs `codex exec --json` with the user's Codex config and rules ignored, a read-only sandbox, web search off,
  and the shell, sub-agents, apps and hooks disabled. The run_robot_code MCP server is the only extra tool, and
  its calls are pre-approved.
- `codex exec` has no system prompt option, so the model gets one message:
  PREAMBLE + blank line + the system prompt + "---" + the first user message (see build_prompt). It is saved
  as prompt.txt, the file that is fed to `codex exec` (run.py has already written the same text there).
- forced_login_method=chatgpt plus a minimal environment (HOME, PATH, USER, LANG, TMPDIR, CODEX_HOME; no
  OPENAI_API_KEY) keep it on the ChatGPT plan login.
- While and after the session it reads Codex's own session record ($CODEX_HOME/sessions, default
  $HOME/.codex/sessions) and checks that the model and reasoning effort Codex actually used are the ones asked
  for. The result goes to verified.json. A mismatch stops the session, so an effort level that Codex silently
  replaced can never end up in the results.

Files written to the run folder: agent_transcript.jsonl (the --json event stream), codex.log (stderr),
prompt.txt, answer.txt (the model's last message) and verified.json.

Optional usage guard (off unless CODEX_USAGE_GUARD_PCT is set, for example to 90):
  Before the session and every 10 s during it, read the newest rate_limits record Codex wrote into its local
  session files. Refuse to start, or stop the session, when any reported window is at or above that percentage,
  or when the plan's credit balance goes down (paid credits being spent). No network calls. When the guard is
  on and the newest record is more than 15 minutes old it refuses to start; Codex only writes these records
  during a session, so run any short Codex prompt first.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from . import Session

MODEL_PREFIXES = ("gpt-",)
PREAMBLE = "Use only the supplied robot interface. No other tools, delegation, model APIs, keys or paid usage."
ENV_KEEP = ("HOME", "PATH", "USER", "LANG", "TMPDIR", "CODEX_HOME")
GUARD_ENV = "CODEX_USAGE_GUARD_PCT"


def build_prompt(system_prompt: str, first_message: str) -> str:
    """The exact text sent to `codex exec` on stdin."""
    return PREAMBLE + "\n\n" + system_prompt + "\n\n---\n\n" + first_message


def sent_prompt(s: Session) -> tuple[str | None, str]:
    """(system prompt, first user message) as run() sends them: no system prompt, everything in the first message."""
    return None, build_prompt(s.system_prompt, s.first_message)


def cli_version() -> str:
    """`codex --version`, run with the same minimal environment as a session. It makes no model call."""
    env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}
    return subprocess.run(["codex", "--version"], capture_output=True, text=True, timeout=30, check=True,
                          env=env, stdin=subprocess.DEVNULL).stdout.strip()


def sessions_dir() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "sessions"


def sessions():
    """Codex session files from today and yesterday, in local time and UTC."""
    for day in {time.strftime("%Y/%m/%d", conv(time.time() - ago))
                for ago in (0, 86400) for conv in (time.localtime, time.gmtime)}:
        yield from (sessions_dir() / day).glob("*.jsonl")


def last_limits():
    """(highest used_percent over the reported windows, credit balance or None) from the newest usage record."""
    latest = None
    for path in sorted(sessions(), key=lambda p: p.stat().st_mtime, reverse=True)[:12]:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 1024 * 1024))
            for line in reversed(f.readlines()):
                if b'"rate_limits":{' not in line:
                    continue
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                r = e["payload"]["rate_limits"]
                if r.get("limit_id") not in (None, "codex") or not r.get("primary"):
                    continue
                if latest is None or e["timestamp"] > latest[0]:
                    latest = e["timestamp"], r
                break
    if latest is None:
        raise RuntimeError("No current subscription usage record")
    stamp, r = latest
    if time.time() - datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() > 900:
        raise RuntimeError("Stale subscription usage record")
    windows = [r[k] for k in ("primary", "secondary") if r.get(k)]
    if not any(w["window_minutes"] == 10080 for w in windows):
        raise RuntimeError("No weekly limit reported")
    credits = r.get("credits") or {}
    return max(w["used_percent"] for w in windows), float(credits["balance"]) if credits.get("balance") is not None else None


def guard_pct() -> float | None:
    value = os.environ.get(GUARD_ENV, "").strip()
    return float(value) if value else None


def verify(transcript: Path, model: str, effort: str) -> dict:
    """Confirm from Codex's own session record which model and effort it ran with."""
    with transcript.open() as f:
        for line in f:
            if '"thread.started"' in line:
                tid = json.loads(line)["thread_id"]
                break
        else:
            raise RuntimeError(f"No Codex thread in {transcript}")
    for path in sessions():
        if not path.stem.endswith(tid):
            continue
        with path.open() as f:
            for line in f:
                if '"turn_context"' in line:
                    ctx = json.loads(line)["payload"]
                    if (ctx.get("model"), ctx.get("effort")) != (model, effort):
                        raise RuntimeError(f"Unexpected model/effort {ctx.get('model')} / {ctx.get('effort')}")
                    return {"model": ctx["model"], "effort": ctx["effort"], "thread": tid}
    raise RuntimeError(f"Cannot confirm Codex settings for {tid}")


def run(s: Session) -> None:
    folder = s.run_dir
    cmd = ["codex", "exec", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
           "--json", "-s", "read-only", "-m", s.model, "--disable", "shell_tool",
           "--disable", "multi_agent", "--disable", "apps", "--disable", "hooks"]
    settings = {"forced_login_method": "chatgpt", "model_reasoning_effort": s.effort,
                "approval_policy": "never", "web_search": "disabled", "project_doc_max_bytes": 0}
    settings.update({"mcp_servers.robot.command": sys.executable,
                     "mcp_servers.robot.args": [str(s.mcp_server)],
                     "mcp_servers.robot.tool_timeout_sec": 3600,
                     "mcp_servers.robot.startup_timeout_sec": 60,
                     "mcp_servers.robot.required": True,
                     "mcp_servers.robot.default_tools_approval_mode": "approve",
                     "mcp_servers.robot.env.RUN_DIR": str(folder)})
    for key, value in settings.items():
        cmd += ["-c", key + "=" + json.dumps(value)]
    safe_env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}  # subscription login only
    guard = guard_pct()
    out = folder / "answer.txt"
    transcript = folder / "agent_transcript.jsonl"
    with tempfile.TemporaryDirectory(prefix="bench-codex-") as cwd, transcript.open("w") as log, (folder / "codex.log").open("w") as err:
        balance = None
        if guard is not None:
            usage, balance = last_limits()
            if usage >= guard:
                raise RuntimeError("Subscription guard reached")
        with (folder / "prompt.txt").open("w+") as request:
            request.write(build_prompt(s.system_prompt, s.first_message))
            request.seek(0)
            proc = subprocess.Popen(cmd + ["-C", cwd, "-o", str(out), "-"], stdin=request, cwd=cwd,
                                    stdout=log, stderr=err, env=safe_env, start_new_session=True)
            deadline = time.monotonic() + s.timeout_s
            try:
                confirmed = None
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                    if guard is not None:
                        used, current = last_limits()
                        if used >= guard or (balance is not None and (current is None or current < balance)):
                            raise RuntimeError("Subscription guard reached")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Episode timeout")
                    if not confirmed and transcript.stat().st_size:
                        try:
                            confirmed = verify(transcript, s.model, s.effort)
                        except RuntimeError as e:
                            if "Unexpected" in str(e):
                                raise
                        if confirmed:
                            (folder / "verified.json").write_text(json.dumps(confirmed, indent=2))
                if proc.returncode:
                    raise RuntimeError(f"Codex exited {proc.returncode}, see codex.log and agent_transcript.jsonl in {folder.name}")
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
    confirmed = verify(transcript, s.model, s.effort)
    (folder / "verified.json").write_text(json.dumps(confirmed, indent=2))
