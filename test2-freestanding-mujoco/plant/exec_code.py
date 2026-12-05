"""Run one of the AI's programs on the robot machine, as the unprivileged user "ai". Operator side (root).

    python plant/exec_code.py NAME RUN_ID STEP COND < code.py      -> prints one JSON object

The program runs in /srv/ai/RUN_ID (files there survive between programs), sees only the robot socket and the
SDK for its condition, and gets at most BUDGET seconds of robot time and WALL seconds of wall time.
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

BUDGET, WALL = 300.0, 900
name, run_id, step, cond = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
code = sys.stdin.read()
work = Path("/srv/ai") / run_id
res_dir = Path("/srv/results") / run_id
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
subprocess.run(["chown", "-R", "ai:ai", str(work)], check=False)
before = op(name, {"op": "truth"})
op(name, {"op": "budget", "seconds": BUDGET})
pypath = "/srv/sdk/bare" if cond == "bare" else f"/srv/sdk/{cond}:/srv/sdk/bare"
aienv = "/srv/aienv" if cond == "bare" else "/srv/aienv_h"
env = {"ROBOT_SOCK": f"/run/robot/{name}.sock", "ROBOT_ATTACH": str(attach), "PYTHONPATH": pypath, "HOME": str(work),
       "PATH": f"{aienv}/bin:/usr/bin:/bin", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2",
       "JEV_PROXY": os.environ.get("JEV_PROXY", "http://127.0.0.1:18770"), "ROBOT_COND": cond}
t0 = time.time()
try:
    p = subprocess.run(["setpriv", "--reuid", "ai", "--regid", "ai", "--init-groups", f"{aienv}/bin/python", str(src)],
                       capture_output=True, text=True, timeout=WALL, env=env, cwd=str(work))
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
