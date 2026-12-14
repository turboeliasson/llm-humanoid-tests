"""Run one of the AI's programs on the robot machine, as the unprivileged user "ai". Operator side (root).

    python plant/exec_code.py NAME RUN_ID STEP COND < code.py      -> prints one JSON object

The program runs in /srv/ai/RUN_ID (files there survive between programs), sees only the robot socket and the
SDK for its condition, and gets at most WALL seconds of wall time. Before it starts, the plant is told the rules of
its setup (plant/setups.py): the robot-time budget, and whether robot.locomotion() may switch on the walking policy.

Local mode (ROBOT_LOCAL_DIR set, see plant/localplant.py): the same steps on your own machine, with working and
result folders under ROBOT_LOCAL_DIR and the SDK read straight from the repo. The program runs as YOU, not as a
locked-down user: nothing stops it from reading your files or using the network. Local mode is not a sandbox.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from opclient import op  # noqa: E402
from setups import WALL_S as WALL, rules  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOCAL = os.environ.get("ROBOT_LOCAL_DIR")
RUN_DIR = os.environ.get("ROBOT_RUN_DIR", "/run/robot")
name, run_id, step, cond = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
rule = rules(cond)          # an unknown setup stops here, before anything runs
code = sys.stdin.read()
work = (Path(LOCAL) / "ai" if LOCAL else Path("/srv/ai")) / run_id
res_dir = (Path(LOCAL) / "results" if LOCAL else Path("/srv/results")) / run_id
res_dir.mkdir(parents=True, exist_ok=True)
res_file, running = res_dir / f"step_{step:03d}.json", res_dir / f"step_{step:03d}.running"
if not res_file.exists() and running.exists():   # a dropped connection is retrying while the program still runs
    for _ in range(WALL + 60):
        if res_file.exists():
            break
        time.sleep(1)
if res_file.exists():
    print(res_file.read_text())
    sys.exit(0)
running.write_text(str(os.getpid()))
steps = work / "programs"
attach = work / "attach"
for d in (work, steps):
    d.mkdir(parents=True, exist_ok=True)
if attach.exists():
    shutil.rmtree(attach)
attach.mkdir()
src = steps / f"step_{step:03d}.py"
src.write_text(code)
if not LOCAL:
    subprocess.run(["chown", "-R", "ai:ai", str(work)], check=False)
before = op(name, {"op": "truth"})
op(name, {"op": "budget", "seconds": rule["robot_time_s"], "walking_policy": rule["walking_policy"]})
env = {"ROBOT_SOCK": os.path.join(RUN_DIR, f"{name}.sock"), "ROBOT_ATTACH": str(attach), "HOME": str(work),
       "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2",
       "JEV_PROXY": os.environ.get("JEV_PROXY", "http://127.0.0.1:18770"), "ROBOT_COND": cond}
if LOCAL:
    # the repo's own folders stand in for /srv/sdk/<cond> and /srv/ai/share
    sdk = [ROOT / "sdk"] if cond == "bare" else [ROOT / cond, ROOT / "sdk"]
    missing = [str(p) for p in sdk if not p.is_dir()]
    if missing:
        sys.exit(f"no SDK folder for condition {cond!r}: {missing}")
    python = os.environ.get("ROBOT_AI_PYTHON", sys.executable)
    env.update(PYTHONPATH=os.pathsep.join(str(p) for p in sdk), PATH=os.pathsep.join([str(Path(python).parent), "/usr/bin", "/bin"]),
               ROBOT_MODEL=str(ROOT / "model" / "kinematics.json"), ROBOT_KIN_MODEL=str(ROOT / "model" / "robot_only.mjb"))
    cmd = [python, str(src)]
else:
    pypath = "/srv/sdk/bare" if cond == "bare" else f"/srv/sdk/{cond}:/srv/sdk/bare"
    aienv = "/srv/aienv" if cond == "bare" else "/srv/aienv_h"
    env.update(PYTHONPATH=pypath, PATH=f"{aienv}/bin:/usr/bin:/bin")
    cmd = ["setpriv", "--reuid", "ai", "--regid", "ai", "--init-groups", f"{aienv}/bin/python", str(src)]
t0 = time.time()
try:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=WALL, env=env, cwd=str(work))
    out = p.stdout
    if p.returncode:
        out += "\n[error]\n" + p.stderr[-3500:]
except subprocess.TimeoutExpired as e:
    out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
    out += f"\n[stopped: the program ran longer than {WALL} s of wall time]"
after = op(name, {"op": "truth"})
images = []
for f in sorted(attach.glob("*.png"))[:4]:
    images.append({"name": f.name, "png_b64": base64.b64encode(f.read_bytes()).decode()})
result = json.dumps({"output": out.strip(), "images": images, "exec_wall_s": round(time.time() - t0, 1),
                     "robot_time_before": before["time"], "robot_time_after": after["time"], "truth_after": after})
res_file.write_text(result)
running.unlink(missing_ok=True)
print(result)
