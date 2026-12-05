import re
src = open("mystep.py").read()
src = src.replace('def grip_ok(log):\n    h = hand["right"]', 'GRIP = "right"\ndef grip_ok(log):\n    h = hand[GRIP]')
src = src.replace('def place(side, tgt, tyaw, log, carry=True, max_tries=3):', 'def place(side, tgt, tyaw, log, carry=True, max_tries=3, tol=0.03):')
src = src.replace('        if np.linalg.norm(res) < 0.03:\n            break', '        if np.linalg.norm(res) < tol:\n            break')
src = src.replace('def stance(c, th, log, order=("left", "right"), carry=True):', 'def stance(c, th, log, order=("left", "right"), carry=True, tol=0.03):')
src = src.replace('        if not place(sd, tgt, tyaw, log, carry=carry):', '        if not place(sd, tgt, tyaw, log, carry=carry, tol=tol):')
open("mystep.py", "w").write(src)
import sys, os
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
import mystep
mystep.GRIP = "left"
mystep.W = 0.21
mystep.save_k(0.03)
body.start()
eyes.look(yaw=0.0, pitch=0.3)
log = []
t0 = body.obs["time"]
f = mystep.feet()
c0 = 0.5 * (f["left"][0] + f["right"][0])
print("c0", c0)
x_c = 0.0
for i in range(1, 9):
    yc = c0[1] + 0.10 * i
    ok = mystep.stance(np.array([x_c, yc]), 0.0, log, carry=True, tol=0.04)
    for l in log: print(l)
    log.clear()
    rep = mystep.report()
    print("cycle", i, rep, "touch", hand["left"].touch(), "t", round(body.obs["time"] - t0, 1))
    if not ok:
        print("STOP"); break
    if body.obs["odometry"]["y"] > 0.74 or body.obs["time"] - t0 > 200:
        break
print("status", body.status())

