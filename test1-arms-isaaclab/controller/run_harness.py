"""Continuous harness: one long agent session per run, acting only through run_robot_code.

    .venv/bin/python controller/run_harness.py --llm claude:opus:xhigh --label opus-h1 [--system prompts/system_v2.md]
    llm: claude:<model>:<effort> (Claude Code + MCP) | codex:<model>:<effort> (Codex + MCP) | vertex:<model>:<level>

The model keeps its own conversation; each tool call runs one program on the robot. Jev
watches every move (robot_sdk). A referee checks the cube's true height at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from harness_core import TOOL_DESCRIPTION, run_robot_code  # noqa: E402
from run_episode import vertex_generate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
PY = ROOT / ".venv" / "bin" / "python"
TASK = ("Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, "
        "and hold it there for 2 seconds. Then print TASK_COMPLETE.")

ap = argparse.ArgumentParser()
ap.add_argument("--llm", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--system", default=str(ROOT / "prompts" / "system_v2.md"))
ap.add_argument("--viewer", default="http://localhost:8080")
ap.add_argument("--max-calls", type=int, default=40, help="0 = no limit")
ap.add_argument("--notes", default=None, help="text file appended to the first message (e.g. notes from an earlier attempt)")
ap.add_argument("--task", default=TASK)
ap.add_argument("--images", nargs="*", default=[], help="reference images attached to the first message")
ap.add_argument("--referee", choices=["cube", "cover_off"], default="cube")
args = ap.parse_args()
API = os.environ.get("ROBOT_API", "http://127.0.0.1:18765")


def http(path: str, payload: dict | None = None) -> dict:
    req = urllib.request.Request(API + path, data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{args.label}"
run = RUNS / run_id
run.mkdir(parents=True)
system = Path(args.system).read_text()
(run / "system.md").write_text(system)
backend, model, *rest = args.llm.split(":")
effort = rest[0] if rest else None
http("/reset", {})
rec = http("/record", {"action": "start", "name": run_id})
summary = {"id": run_id, "task": args.task, "model": args.llm, "label": args.label, "api": API, "viewer": args.viewer,
           "harness": "continuous", "system_prompt": Path(args.system).name, "status": "running", "steps": [],
           "started": time.time(), "max_calls": args.max_calls or 10**9, "video_on_pod": rec.get("recording")}
(run / "run.json").write_text(json.dumps(summary, indent=1))
(RUNS / "LATEST").write_text(run_id)
env = dict(os.environ, RUN_DIR=str(run), ROBOT_API=API, MCP_TOOL_TIMEOUT="3600000", MCP_TIMEOUT="60000")
empty = Path(os.environ.get("TMPDIR", "/tmp")) / f"h2-harness-{run_id}"
empty.mkdir(exist_ok=True)
user_msg = f"Task: {args.task}\n\nStart by observing the robot with run_robot_code."
if args.notes:
    user_msg += "\n\n" + Path(args.notes).read_text()
transcript = run / "agent_transcript.jsonl"

if backend == "claude":
    mcp = {"mcpServers": {"robot": {"command": str(PY), "args": [str(ROOT / "controller" / "robot_mcp.py")],
                                    "env": {"RUN_DIR": str(run), "ROBOT_API": API}}}}
    import base64  # noqa: PLC0415

    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                            "data": base64.b64encode(Path(f).read_bytes()).decode()}} for f in args.images]
    content.append({"type": "text", "text": user_msg})
    first = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
    cmd = ["claude", "-p", "--input-format", "stream-json", "--model", model, "--system-prompt", system,
           "--mcp-config", json.dumps(mcp),
           "--strict-mcp-config", "--tools", "", "--allowedTools", "mcp__robot__run_robot_code",
           "--output-format", "stream-json", "--verbose", "--setting-sources", "", "--no-session-persistence",
           "--max-turns", str((args.max_calls or 100000) + 5)]
    if effort:
        cmd += ["--effort", effort]
    with transcript.open("w") as out:
        subprocess.run(cmd, input=first, text=True, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(empty),
                       timeout=6 * 3600)
elif backend == "codex":
    cfg = [f'mcp_servers.robot.command="{PY}"', f'mcp_servers.robot.args=["{ROOT / "controller" / "robot_mcp.py"}"]',
           f'mcp_servers.robot.env={{RUN_DIR="{run}", ROBOT_API="{API}"}}', "mcp_servers.robot.tool_timeout_sec=3600",
           "mcp_servers.robot.startup_timeout_sec=60", 'mcp_servers.robot.default_tools_approval_mode="approve"', 'approval_policy="never"']
    cmd = ["codex", "exec", "-m", model, "-s", "read-only", "--skip-git-repo-check", "--ephemeral", "--ignore-rules",
           "--ignore-user-config", "--json", "-C", str(empty)]
    if effort:
        cmd += ["-c", f'model_reasoning_effort="{effort}"']
    for c in cfg:
        cmd += ["-c", c]
    cmd += ["-"]
    with transcript.open("w") as out:
        subprocess.run(cmd, input=f"{system}\n\n---\n\n{user_msg}", stdout=out, stderr=subprocess.STDOUT, text=True,
                       env=env, cwd=str(empty), timeout=4 * 3600)
elif backend == "vertex":
    tools = [{"functionDeclarations": [{
        "name": "run_robot_code", "description": TOOL_DESCRIPTION,
        "parameters": {"type": "OBJECT", "properties": {
            "code": {"type": "STRING", "description": "The Python program to run."},
            "note": {"type": "STRING", "description": "One sentence: what this code does and why."}},
            "required": ["code"]}}]}]
    contents = [{"role": "user", "parts": [{"text": user_msg}]}]
    with transcript.open("w") as out:
        for _ in range((args.max_calls or 100000) + 5):
            data, meta = vertex_generate(system, contents, model, effort, tools=tools)
            out.write(json.dumps({"meta": meta, "response": data})[:20000] + "\n")
            cand = (data.get("candidates") or [{}])[0].get("content")
            if not cand:
                break
            contents.append(cand)  # keep the model turn verbatim (thought signatures included)
            calls = [p["functionCall"] for p in cand.get("parts", []) if "functionCall" in p]
            if not calls:
                break
            responses = []
            for c in calls:
                a = c.get("args", {})
                text = run_robot_code(run, a.get("code", ""), a.get("note", ""))
                responses.append({"functionResponse": {"name": c["name"], "response": {"output": text}}})
            contents.append({"role": "user", "parts": responses})
            if json.loads((run / "run.json").read_text())["status"] in ("complete", "failed", "out_of_steps"):
                break
else:
    raise SystemExit(f"unknown backend {backend}")

if args.referee == "cover_off":
    truth = http("/truth")
    data = json.loads((run / "run.json").read_text())
    data["status"] = "stopped" if data["status"] == "running" else data["status"]
    duvet_center_z = truth["extent"]["duvet"]["center"][2]
    data["referee"] = {"cover_on_duvet": truth["cover_on_duvet"], "duvet_center_z": duvet_center_z,
                       "success": bool(truth["cover_on_duvet"] < 0.10 and duvet_center_z > 0.45),
                       "ai_claimed_complete": data["status"] == "complete"}
    http("/record", {"action": "stop"})
    data["finished"] = time.time()
    (run / "run.json").write_text(json.dumps(data, indent=1, default=str))
    print(json.dumps({"run": run_id, "status": data["status"], "calls": len(data["steps"]), "referee": data["referee"]}))
    raise SystemExit(0)

# Referee: true cube height now and after the robot holds 2 more seconds.
before = http("/truth")["cube_bottom_above_table_m"]
touch_end = (http("/obs").get("right_hand_touch_N") or {})
http("/act", {"targets": {}, "duration": 2.0})
after = http("/truth")["cube_bottom_above_table_m"]
http("/record", {"action": "stop"})
data = json.loads((run / "run.json").read_text())
if data["status"] == "running":
    data["status"] = "stopped"
data["referee"] = {"lift_end_m": before, "lift_after_hold_m": after, "success": bool(before >= 0.10 and after >= 0.10),
                   "ai_claimed_complete": data["status"] == "complete",
                   "touch_at_end_N": touch_end, "parts_in_contact": [k for k, v in touch_end.items() if v > 0.2]}
data["finished"] = time.time()
(run / "run.json").write_text(json.dumps(data, indent=1, default=str))
print(json.dumps({"run": run_id, "status": data["status"], "calls": len(data["steps"]), "referee": data["referee"]}))
