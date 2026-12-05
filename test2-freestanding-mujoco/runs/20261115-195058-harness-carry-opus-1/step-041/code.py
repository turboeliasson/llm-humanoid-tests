import sys, os
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
import mystep
mystep.W = 0.21
mystep.save_k(0.03)
body.start()
eyes.look(yaw=0.0, pitch=0.3)
log = []
t0 = body.obs["time"]
f = mystep.feet()
c0 = 0.5 * (f["left"][0] + f["right"][0])
print("c0", c0, "odom", body.obs["odometry"])
for i in range(1, 11):
    yc = c0[1] + 0.10 * i
    ok = mystep.stance(np.array([-0.03, yc]), 0.0, log, carry=False, tol=1.0)
    for l in log: print(l)
    log.clear()
    od = body.obs["odometry"]
    print("cycle", i, mystep.report(), "t", round(body.obs["time"] - t0, 1))
    if not ok:
        print("STOP"); break
    if od["y"] >= 0.78 or body.obs["time"] - t0 > 250:
        break
body.settle()
print("status", body.status())
print("pelvis kin", kin.pelvis_pose()[0], "odom", body.obs["odometry"])

