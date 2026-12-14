"""Run one episode: one long agent session (subscription login) that acts only through run_robot_code.

    python3 controller/run.py --pod POD --cond bare|harness|harness2 --scenario pick|walk|carry --label NAME [--model opus --effort xhigh] [--seed 0]

cond bare     = the model gets the task and the robot's own interface, nothing else   (prompts/bare.md)
cond harness  = the model also gets the hand-written harness: balance, kinematics, grasps, perception, Jev  (prompts/harness.md)
cond harness2 = trained walking and balance with hand-written manipulation and Jev  (prompts/harness2.md)
A referee reads the simulator's ground truth at the end.

The model name picks the session adapter in controller/adapters/: gpt-* runs through Codex (adapters/codex.py),
openai-compat:<name> talks to an OpenAI-compatible server directly (adapters/openai_compat.py), everything else
runs through Claude Code (adapters/claude_code.py). See docs/adding-a-model.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from adapters import Session, for_model, save_prompt  # noqa: E402
from core import ROOT, TASKS, op, start_robot, stop_robot, traj_path  # noqa: E402
from provenance import collect, seed_arg  # noqa: E402
from referee import referee_record  # noqa: E402

ap = argparse.ArgumentParser(
    description="Run one episode on a robot pod (or on this machine with --pod local) and score it with the referee.",
    epilog="Codex only: set CODEX_USAGE_GUARD_PCT=90 to stop a Codex session near the plan's usage cap "
           "(see controller/adapters/codex.py).")
ap.add_argument("--pod", required=True, help='robot machine id, or "local" to run the plant on this machine')
ap.add_argument("--cond", choices=["bare", "harness", "harness2"], required=True)
ap.add_argument("--scenario", choices=list(TASKS), required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--model", default="opus", help="model name; it also picks the adapter: gpt-* uses Codex, openai-compat:<name> an "
                                         "OpenAI-compatible server (OPENAI_COMPAT_* settings), anything else Claude Code")
ap.add_argument("--effort", default="xhigh", help="reasoning effort, passed to the agent CLI as is")
ap.add_argument("--max-calls", type=int, default=60)
ap.add_argument("--timeout-h", type=float, default=3.0)
ap.add_argument("--seed", type=seed_arg, default=0, help="seed of the plant's sensor noise (default %(default)s, as in every published run)")
a = ap.parse_args()

adapter = for_model(a.model)
run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{a.label}"
run = ROOT / "runs" / run_id
run.mkdir(parents=True)
name = a.label.replace("/", "_")
system = (ROOT / "prompts" / f"{a.cond}.md").read_text()
(run / "system.md").write_text(system)
user_msg = f"Task: {TASKS[a.scenario]}\n\nStart by observing the robot with run_robot_code."
session = Session(system_prompt=system, first_message=user_msg, run_dir=run, mcp_server=ROOT / "controller" / "robot_mcp.py",
                  model=a.model, effort=a.effort, timeout_s=a.timeout_h * 3600, max_calls=a.max_calls)
save_prompt(adapter, session)  # prompt.txt: the first message exactly as the adapter sends it
plant = start_robot(a.pod, name, a.scenario, seed=a.seed)
print(plant.strip())
provenance = collect("run.py", a.cond, a.pod, a.seed, a.max_calls, plant, adapter=adapter, session=session)
summary = {"id": run_id, "name": name, "pod": a.pod, "cond": a.cond, "scenario": a.scenario, "task": TASKS[a.scenario],
           "model": f"{a.model}:{a.effort}", "adapter": adapter.__name__.rsplit(".", 1)[-1], "status": "running", "steps": [],
           "started": time.time(), "max_calls": a.max_calls, "provenance": provenance}
(run / "run.json").write_text(json.dumps(summary, indent=1))
(ROOT / "runs" / "LATEST").write_text(run_id)

session_error = None
try:
    adapter.run(session)
except Exception as e:  # still run the referee, so the folder records where the robot ended up
    session_error = f"{type(e).__name__}: {e}"
    print(f"session ended with an error: {session_error}", file=sys.stderr)

# ---- referee ----
try:
    truth = op(a.pod, name, {"op": "truth"})
    dump = op(a.pod, name, {"op": "dump", "path": traj_path(a.pod, run_id, run)})
finally:
    stop_robot(a.pod, name)  # shuts a local plant down; a pod's plant keeps running as before
data = json.loads((run / "run.json").read_text())
if data["status"] == "running":
    data["status"] = "stopped"
if session_error:
    data["session_error"] = session_error
data["referee"] = referee_record(a.scenario, truth, data["status"], dump.get("frames"), cond=a.cond)
data["finished"] = time.time()
data["llm_wall_s"] = round(sum(s.get("llm_wall_s", 0) for s in data["steps"]), 1)
data["exec_wall_s"] = round(sum(s.get("exec_wall_s", 0) for s in data["steps"]), 1)
(run / "run.json").write_text(json.dumps(data, indent=1, default=str))
print(json.dumps({"run": run_id, "status": data["status"], "calls": len(data["steps"]), "referee": data["referee"]}, indent=1))
sys.exit(1 if session_error else 0)
