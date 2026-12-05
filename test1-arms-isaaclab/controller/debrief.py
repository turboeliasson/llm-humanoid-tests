"""Ask a model to explain its own run: it gets its system prompt, every turn's code and output,
and frames from the run video, plus a question.

    .venv/bin/python controller/debrief.py RUN_ID --frames results/opus-detail.png --question "..."
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--frames", nargs="*", default=[])
ap.add_argument("--question", required=True)
ap.add_argument("--model", default="opus")
ap.add_argument("--effort", default="xhigh")
args = ap.parse_args()

run_dir = RUNS / args.run
run = json.loads((run_dir / "run.json").read_text())
parts = [f"# Your run\n\nTask: {run['task']}\n\nThis is the system prompt you had:\n\n<system_prompt>\n"
         f"{(run_dir / 'system.md').read_text()}\n</system_prompt>\n"]
for s in run["steps"]:
    moves = [e for e in s.get("events", []) if e["kind"] == "move_joints"]
    jev = [e for e in s.get("events", []) if e["kind"] == "jev"]
    parts.append(
        f"## Turn {s['n']} (you thought {s.get('llm_wall_s')} s; robot clock {s['sim_time_before']} -> {s.get('sim_time_after')} s;"
        f" cube bottom above table afterwards {s['truth_after']['cube_bottom_above_table_m']} m)\n\n"
        f"Your explanation: {s.get('explanation', '')}\n\n```python\n{s.get('code', '')}\n```\n\n"
        f"Output:\n```\n{(s.get('output') or '')[-4000:]}\n```\n"
        f"Moves executed: {[(m['n_joints'], m['duration']) for m in moves]}\n"
        + (f"Jev: {[(e['questions'], e['answers']) for e in jev]}\n" if jev else ""))
parts.append(f"Referee result: {json.dumps(run.get('referee'))}\n\n# Question\n\n{args.question}")
text = "\n".join(parts)

content = []
for f in args.frames:
    content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                "data": base64.b64encode(Path(f).read_bytes()).decode()}})
content.append({"type": "text", "text": text})
msg = json.dumps({"type": "user", "message": {"role": "user", "content": content}})

system = ("You are the model that controlled this robot in the run below. You wrote every code block. "
          "Answer as yourself, honestly, from the evidence in the transcript and the video frames. You have no tools.")
proc = subprocess.run(
    ["claude", "-p", "--model", args.model, "--effort", args.effort, "--tools", "", "--system-prompt", system,
     "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
     "--no-session-persistence", "--strict-mcp-config", "--setting-sources", ""],
    input=msg + "\n", capture_output=True, text=True, timeout=3600, cwd=str(RUNS))
answer = ""
for line in proc.stdout.splitlines():
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        continue
    if ev.get("type") == "result":
        answer = ev.get("result", "")
out = run_dir / "debrief.md"
out.write_text(f"# Debrief of {args.run}\n\n## Question\n\n{args.question}\n\n## Answer ({args.model}, {args.effort})\n\n{answer}\n")
print(answer or proc.stderr[-2000:])
