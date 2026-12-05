"""Run the same task with several models in parallel, one robot (pod) per model.

    .venv/bin/python controller/bench.py --round 1

Every lane gets the same system prompt, task, start state (reset), turn limit and referee.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASK = ("Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, "
        "and hold it there for 2 seconds. Then print TASK_COMPLETE.")
LANES = [
    # label prefix, llm spec, local robot API, live viewer
    ("opus-5.5-xhigh", "claude:opus:xhigh", "http://127.0.0.1:18765", "http://localhost:8080"),
    ("astra-xhigh", "codex:gpt-6-astra:xhigh", "http://127.0.0.1:18766", "http://localhost:8081"),
    ("gemini-4-argon-high", "agy:gemini-4-argon-high:high", "http://127.0.0.1:18767", "http://localhost:8082"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--round", type=int, default=1)
ap.add_argument("--max-steps", type=int, default=20)
ap.add_argument("--only", default="", help="comma list of label prefixes to run")
args = ap.parse_args()

procs = []
for label, llm, api, viewer in LANES:
    if args.only and not any(label.startswith(o) for o in args.only.split(",")):
        continue
    log = open(ROOT / "runs" / f"bench-{label}-{args.round}.log", "w")
    cmd = [str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "controller" / "run_episode.py"), "--reset",
           "--llm", llm, "--label", f"{label}-{args.round}", "--viewer", viewer,
           "--max-steps", str(args.max_steps), "--task", TASK]
    procs.append((label, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, ROBOT_API=api))))
    time.sleep(2)  # distinct run ids
    print(f"started {label} on {api}", flush=True)

results = {}
for label, p in procs:
    p.wait()
    lines = (ROOT / "runs" / f"bench-{label}-{args.round}.log").read_text().strip().splitlines()
    try:
        results[label] = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        results[label] = {"error": "\n".join(lines[-15:])}
    print(label, json.dumps(results[label]), flush=True)
(ROOT / "runs" / f"bench-round-{args.round}.json").write_text(json.dumps(results, indent=1))
sys.exit(0)
