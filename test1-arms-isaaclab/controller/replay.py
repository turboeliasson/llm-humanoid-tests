"""Replay a run on the live robot: reset, then execute each turn's code in order.

Between turns it waits the AI's real thinking time divided by --speedup (default 36), so the
viewer shows roughly what the run would look like with a 36x faster model.

    .venv/bin/python controller/replay.py [RUN_ID] [--speedup 36]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
API = os.environ.get("ROBOT_API", "http://127.0.0.1:18765")
PY = ROOT / ".venv" / "bin" / "python"

ap = argparse.ArgumentParser()
ap.add_argument("run", nargs="?", default=None)
ap.add_argument("--speedup", type=float, default=36.0)
ap.add_argument("--record", default=None, help="save an mp4 with this name on the pod")
args = ap.parse_args()
rid = args.run or (RUNS / "LATEST").read_text().strip()
run = json.loads((RUNS / rid / "run.json").read_text())

def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(API + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))


post("/reset", {})
if args.record:
    print(post("/record", {"action": "start", "name": args.record}), flush=True)
print(f"replaying {rid}: {run['task']}", flush=True)
time.sleep(2)
scratch = Path(os.environ.get("TMPDIR", "/tmp")) / f"h2-replay-{rid}"
scratch.mkdir(exist_ok=True)
for s in run["steps"]:
    code = RUNS / rid / f"step-{s['n']:02d}" / "code.py"
    if not code.exists():
        continue
    pause = (s.get("llm_wall_s") or 0) / args.speedup
    time.sleep(pause)
    t0 = time.time()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "controller"), STEP_EVENTS=str(scratch / f"events-{s['n']:02d}.jsonl"))
    out = subprocess.run([str(PY), str(code)], capture_output=True, text=True, env=env, cwd=str(scratch))
    last = (out.stdout.strip().splitlines() or [""])[-1][:120]
    print(f"turn {s['n']:2d}  think {pause:4.1f}s  move {time.time() - t0:4.1f}s  {last}", flush=True)
if args.record:
    print(post("/record", {"action": "stop"}), flush=True)
