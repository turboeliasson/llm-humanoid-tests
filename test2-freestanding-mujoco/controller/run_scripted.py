"""Run one episode with hand-written robot programs instead of a model. No LLM, no Jev, no SSH.

    python controller/run_scripted.py --cond harness --scenario stand tests/stand.py
    python controller/run_scripted.py --cond harness --scenario pick tests/pick.py
    python controller/run_scripted.py --cond harness --scenario stand --seed 3 tests/stand.py   (other sensor noise)

It starts a plant on this machine (pod "local"), sends each program through the same path a model's program takes
(core.run_robot_code -> plant/exec_code.py), asks the referee for the verdict, writes a run folder in the same
format as runs/ and shuts the plant down. Exit code 0 when the referee passes the episode, 1 when it fails it,
2 when a program did not run at all. --pod POD runs the same thing against a pod instead (untested so far).

The programs run as you, with your files and network. Only run programs you have read. See docs/quickstart-local.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from core import LOCAL, ROOT, TASKS, op, referee, run_robot_code, start_robot, stop_robot, traj_path  # noqa: E402
from provenance import collect, seed_arg  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("programs", nargs="+", help="robot programs to run in order, one tool call each (e.g. tests/stand.py)")
ap.add_argument("--cond", choices=["bare", "harness", "harness2"], required=True,
                help="which SDK the programs import: bare = robot_sdk only, harness / harness2 = h2 on top")
ap.add_argument("--scenario", choices=list(TASKS), required=True)
ap.add_argument("--label", help="run name (default: scripted-<cond>-<scenario>-<first program>)")
ap.add_argument("--out", type=Path, default=ROOT / "runs-local", help="where the run folder goes (default: %(default)s)")
ap.add_argument("--pod", default=LOCAL, help='plant to use (default "local": on this machine)')
ap.add_argument("--seed", type=seed_arg, default=0, help="seed of the plant's sensor noise (default %(default)s, as in every published run)")
a = ap.parse_args()

progs = []
for p in a.programs:
    path = Path(p) if Path(p).exists() else ROOT / p
    if not path.exists():
        sys.exit(f"program not found: {p}")
    progs.append(path.resolve())

# Jev is a model, and this runner must not call one: point the harness at an address where nothing answers.
# harness2 then carries on without Jev and records the failed checks, as it does on the pod when Jev is down.
os.environ["JEV_PROXY"] = "http://127.0.0.1:9"

label = a.label or f"scripted-{a.cond}-{a.scenario}-{progs[0].stem}"
run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{label}"
run = a.out.resolve() / run_id
run.mkdir(parents=True)
name = "scripted"
t_wall = time.time()
plant = start_robot(a.pod, name, a.scenario, seed=a.seed)
print(plant.strip(), flush=True)
rel = [str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name for p in progs]
provenance = collect("run_scripted.py", a.cond, a.pod, a.seed, len(progs), plant)
summary = {"id": run_id, "name": name, "pod": a.pod, "cond": a.cond, "scenario": a.scenario, "task": TASKS[a.scenario],
           "model": "scripted", "programs": rel, "status": "running", "steps": [], "started": time.time(), "max_calls": len(progs),
           "provenance": provenance}
(run / "run.json").write_text(json.dumps(summary, indent=1))

harness_error = False
try:
    for path, r in zip(progs, rel):
        print(f"--- program {r}", flush=True)
        text, images = run_robot_code(run, path.read_text(), note=f"scripted: {r}")
        print(text if len(text) < 4000 else text[:1000] + "\n...\n" + text[-2500:], flush=True)
        harness_error |= text.startswith("[harness error")

    # ---- referee ----
    truth = op(a.pod, name, {"op": "truth"})
    dump = op(a.pod, name, {"op": "dump", "path": traj_path(a.pod, run_id, run)})
finally:
    stop_robot(a.pod, name)

data = json.loads((run / "run.json").read_text())
if data["status"] == "running":
    data["status"] = "stopped"
data["referee"] = referee(a.scenario, truth, dump, data["status"], cond=a.cond)
data["finished"] = time.time()
data["llm_wall_s"] = round(sum(s.get("llm_wall_s", 0) for s in data["steps"]), 1)
data["exec_wall_s"] = round(sum(s.get("exec_wall_s", 0) for s in data["steps"]), 1)
data["total_wall_s"] = round(time.time() - t_wall, 1)
(run / "run.json").write_text(json.dumps(data, indent=1, default=str))
ref = data["referee"]
print(json.dumps({"run": str(run), "status": data["status"], "calls": len(data["steps"]), "referee": ref}, indent=1))
verdict = "PASS" if ref["success"] else "FAIL"
print(f"referee: {verdict} ({a.scenario}, {a.cond}) robot time {ref['robot_time_s']} s, wall {data['total_wall_s']} s, "
      f"falls {ref['falls']}, upright {ref['upright_at_end']}, max lift hold {ref['max_lift_hold_s']} s")
sys.exit(2 if harness_error else 0 if ref["success"] else 1)
