"""Run one episode: one long agent session (subscription login) that acts only through run_robot_code.

    python3 controller/run.py --pod POD --cond bare|harness|harness2 --scenario pick|walk|carry --label NAME [--model opus --effort xhigh]

cond bare     = the model gets the task and the robot's own interface, nothing else   (prompts/bare.md)
cond harness  = the model also gets the hand-written harness: balance, kinematics, grasps, perception, Jev  (prompts/harness.md)
cond harness2 = trained walking and balance with hand-written manipulation and Jev  (prompts/harness2.md)
A referee reads the simulator's ground truth at the end.

The model name picks the session adapter in controller/adapters/: gpt-* runs through Codex (adapters/codex.py),
everything else through Claude Code (adapters/claude_code.py). See docs/adding-a-model.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from adapters import Session, for_model  # noqa: E402
from core import ROOT, op, pod  # noqa: E402

TASKS = {
    "pick": "Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top and hold it "
            "there for at least 2 seconds, while the robot stands on its own two feet without leaning on the table.",
    "walk": "The robot stands about 1.3 m in front of a table. Walk forward 1.0 m so it stands directly in front of the table, "
            "then stand still on its own feet for at least 3 seconds.",
    "carry": "Pick up the orange cube from the table, carry it to the blue bin that stands 1.3 m to the robot's left, and drop "
             "the cube into the bin. The robot must still be standing at the end.",
    "stand": "Keep the robot standing on its own two feet for 20 seconds, then raise the right hand above the head and hold it "
             "there for 5 seconds without falling.",
}

ap = argparse.ArgumentParser(
    description="Run one episode on a robot pod and score it with the referee.",
    epilog="Codex only: set CODEX_USAGE_GUARD_PCT=90 to stop a Codex session near the plan's usage cap "
           "(see controller/adapters/codex.py).")
ap.add_argument("--pod", required=True)
ap.add_argument("--cond", choices=["bare", "harness", "harness2"], required=True)
ap.add_argument("--scenario", choices=list(TASKS), required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--model", default="opus", help="model name; it also picks the adapter: gpt-* uses Codex, anything else Claude Code")
ap.add_argument("--effort", default="xhigh", help="reasoning effort, passed to the agent CLI as is")
ap.add_argument("--max-calls", type=int, default=60)
ap.add_argument("--timeout-h", type=float, default=3.0)
a = ap.parse_args()

adapter = for_model(a.model)
run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{a.label}"
run = ROOT / "runs" / run_id
run.mkdir(parents=True)
name = a.label.replace("/", "_")
system = (ROOT / "prompts" / f"{a.cond}.md").read_text()
(run / "system.md").write_text(system)
print(pod(a.pod, f"bash pod/start_robot.sh {name} {a.scenario}").strip())
summary = {"id": run_id, "name": name, "pod": a.pod, "cond": a.cond, "scenario": a.scenario, "task": TASKS[a.scenario],
           "model": f"{a.model}:{a.effort}", "adapter": adapter.__name__.rsplit(".", 1)[-1], "status": "running", "steps": [],
           "started": time.time(), "max_calls": a.max_calls}
(run / "run.json").write_text(json.dumps(summary, indent=1))
(ROOT / "runs" / "LATEST").write_text(run_id)

user_msg = f"Task: {TASKS[a.scenario]}\n\nStart by observing the robot with run_robot_code."
session = Session(system_prompt=system, first_message=user_msg, run_dir=run, mcp_server=ROOT / "controller" / "robot_mcp.py",
                  model=a.model, effort=a.effort, timeout_s=a.timeout_h * 3600, max_calls=a.max_calls)
session_error = None
try:
    adapter.run(session)
except Exception as e:  # still run the referee, so the folder records where the robot ended up
    session_error = f"{type(e).__name__}: {e}"
    print(f"session ended with an error: {session_error}", file=sys.stderr)

# ---- referee ----
truth = op(a.pod, name, {"op": "truth"})
pod(a.pod, f"mkdir -p /srv/out/{run_id}")
dump = op(a.pod, name, {"op": "dump", "path": f"/srv/out/{run_id}/traj.npz"})
data = json.loads((run / "run.json").read_text())
if data["status"] == "running":
    data["status"] = "stopped"
if session_error:
    data["session_error"] = session_error
st = truth["stats"]
upright = (not truth["fallen_now"]) and truth["pelvis_up"] > 0.95 and truth["pelvis"][2] > 0.85
if a.scenario == "pick":
    ok = st.get("max_lift_hold_s", 0) >= 2.0 and upright and not truth["leaning"]
elif a.scenario == "walk":
    ok = upright and abs(truth["pelvis"][0]) < 0.15 and abs(truth["pelvis"][1]) < 0.20 and not truth["leaning"]
elif a.scenario == "carry":
    ok = truth["cube_in_bin"] and upright
else:
    ok = upright and st["falls"] == 0
data["referee"] = {"success": bool(ok), "upright_at_end": bool(upright), "falls": st["falls"], "resets": st["resets"],
                   "first_fall_t": st["first_fall_t"], "max_cube_lift_m": st["max_cube_lift"], "max_lift_hold_s": st.get("max_lift_hold_s", 0),
                   "leaning_at_end": truth["leaning"], "pelvis_end": truth["pelvis"], "cube_end": truth["cube"], "cube_in_bin": truth["cube_in_bin"],
                   "robot_time_s": truth["time"], "hand_on_furniture_s": truth.get("hand_on_furniture_s"), "hand_hits": truth.get("hand_hits"), "ai_claimed_complete": data["status"] == "complete", "traj_frames": dump.get("frames")}
data["finished"] = time.time()
data["llm_wall_s"] = round(sum(s.get("llm_wall_s", 0) for s in data["steps"]), 1)
data["exec_wall_s"] = round(sum(s.get("exec_wall_s", 0) for s in data["steps"]), 1)
(run / "run.json").write_text(json.dumps(data, indent=1, default=str))
print(json.dumps({"run": run_id, "status": data["status"], "calls": len(data["steps"]), "referee": data["referee"]}, indent=1))
sys.exit(1 if session_error else 0)
