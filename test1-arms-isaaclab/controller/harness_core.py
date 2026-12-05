"""The single tool every model gets in the continuous harness: run_robot_code(code, note).

Each call runs the code once against robot_sdk (with the SDK pre-imported), records it as one
turn in the run's run.json (the dashboard reads that), and returns the printed output.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "bin" / "python"
PREAMBLE = ("from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log\n"
            "from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS\n"
            "import numpy as np\n\n")
TOOL_DESCRIPTION = (
    "Run one Python program on the robot and return everything it printed. The robot SDK is already "
    "imported (robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log, np). "
    "Variables do not survive between calls, so print what you need next time. Every robot move is real and "
    "cannot be undone. Print TASK_COMPLETE when the task is done, or TASK_FAILED: <reason>.")


def _api() -> str:
    return os.environ.get("ROBOT_API", "http://127.0.0.1:18765")


def _get(path: str) -> dict:
    with urllib.request.urlopen(_api() + path, timeout=600) as r:
        return json.load(r)


def _update(run_dir: Path, fn) -> dict:
    """Read-modify-write run.json under a file lock."""
    lock = open(run_dir / ".lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        data = json.loads((run_dir / "run.json").read_text())
        fn(data)
        tmp = run_dir / "run.json.tmp"
        tmp.write_text(json.dumps(data, indent=1, default=str))
        tmp.replace(run_dir / "run.json")
        return data
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def run_robot_code(run_dir: Path, code: str, note: str = "") -> str:
    run_dir = Path(run_dir)
    now = time.time()
    state = json.loads((run_dir / "run.json").read_text())
    if state.get("status") in ("complete", "failed"):
        return "The task is already marked finished. Stop now and reply with a one-line summary."
    n = len(state["steps"]) + 1
    if n > state.get("max_calls", 40):
        _update(run_dir, lambda d: d.update(status="out_of_steps"))
        return "Tool-call budget used up. Stop now."
    last = state.get("last_tool_return", state["started"])
    obs = _get("/obs")
    step_dir = run_dir / f"step-{n:02d}"
    step_dir.mkdir(exist_ok=True)
    (step_dir / "code.py").write_text(PREAMBLE + code + "\n")
    entry = {"n": n, "status": "running", "code": code, "explanation": note, "llm_wall_s": round(now - last, 1),
             "sim_time_before": obs["sim_time"], "t_start": now}
    _update(run_dir, lambda d: d["steps"].append(entry))
    t0 = time.time()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "controller"), STEP_EVENTS=str(step_dir / "events.jsonl"))
    try:
        proc = subprocess.run([str(PY), str(step_dir / "code.py")], capture_output=True, text=True, timeout=3600,
                              env=env, cwd=str(step_dir))
        output = (proc.stdout + ("\n[stderr]\n" + proc.stderr[-3000:] if proc.returncode else "")).strip()
    except subprocess.TimeoutExpired:
        output = "[timeout after 3600 s]"
    (step_dir / "output.txt").write_text(output)
    obs = _get("/obs")
    truth = _get("/truth")
    events = [json.loads(x) for x in (step_dir / "events.jsonl").read_text().splitlines()] \
        if (step_dir / "events.jsonl").exists() else []

    def done(d):
        s = d["steps"][n - 1]
        cube = obs["perceived_objects"].get("orange_cube", {}).get("position")
        s.update(status="done", output=output, exec_wall_s=round(time.time() - t0, 1), sim_time_after=obs["sim_time"],
                 events=events, truth_after={k: v for k, v in truth.items() if k != "landmarks_true"}, cube_after=cube)
        if "cube_bottom_above_table_m" in truth:
            d["max_lift_m"] = max(d.get("max_lift_m", -1.0), truth["cube_bottom_above_table_m"])
        if "cover_on_duvet" in truth:
            d["min_cover_on_duvet"] = min(d.get("min_cover_on_duvet", 1.0), truth["cover_on_duvet"])
        if "TASK_COMPLETE" in output:
            d["status"] = "complete"
        elif "TASK_FAILED" in output:
            d["status"] = "failed"
        d["last_tool_return"] = time.time()

    _update(run_dir, done)
    if len(output) > 8000:
        output = output[:2000] + "\n...[middle cut]...\n" + output[-6000:]
    return output or "(no output)"
