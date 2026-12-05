#!/bin/bash
cd /srv/work/llm-robot-bench
bash pod/install.sh >/dev/null
bash pod/start_robot.sh dev pick
cat > /tmp/smoke.py <<'PY'
import time, numpy as np
from robot_sdk import robot
o = robot.observe()
print("joints", len(robot.JOINTS), "imu", o["imu"]["pitch"], "foot", o["foot"], "odo", o["odometry"])
t0 = time.time()
for i in range(100):
    o = robot.step()
print("100 ticks wall", round(time.time() - t0, 2), "pitch", o["imu"]["pitch"], "odo", o["odometry"], "foot", o["foot"])
t0 = time.time()
c = robot.camera()
print("camera", c["rgb"].shape, c["depth_m"].shape, float(c["depth_m"].min()), float(c["depth_m"].max()), "wall", round(time.time() - t0, 2))
print(robot.show(c["rgb"], "head"))
try:
    open("/srv/work/llm-robot-bench/plant/server.py").read(); print("LEAK: can read plant")
except Exception as e:
    print("plant locked:", type(e).__name__)
try:
    import mujoco; print("LEAK: mujoco importable in bare")
except Exception as e:
    print("no mujoco in bare:", type(e).__name__)
PY
/srv/plantenv/bin/python plant/exec_code.py dev smoke 1 bare < /tmp/smoke.py | /srv/plantenv/bin/python -c "
import json,sys,base64
r=json.load(sys.stdin); print(r['output']); print('images',[ (i['name'],len(i['png_b64'])) for i in r['images']]); print({k:r[k] for k in ('exec_wall_s','robot_time_before','robot_time_after')}); print(r['truth_after'])
open('/srv/logs/smoke_head.png','wb').write(base64.b64decode(r['images'][0]['png_b64'])) if r['images'] else None"
