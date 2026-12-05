import sys, os
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
import mystep
mystep.GRIP = "left"
mystep.W = 0.21
body.start()
eyes.look(yaw=0.0, pitch=0.3)
log = []
t0 = body.obs["time"]
f = mystep.feet()
c0 = 0.5 * (f["left"][0] + f["right"][0])
print("c0", c0, "odom", body.obs["odometry"])
for i in range(1, 3):
    yc = c0[1] + 0.10 * i
    ok = mystep.stance(np.array([0.0, yc]), 0.0, log, carry=True, tol=0.04)
    for l in log: print(l)
    log.clear()
    print("cycle", i, mystep.report(), "touch", hand["left"].touch(), "t", round(body.obs["time"] - t0, 1))
    if not ok:
        print("STOP"); break
body.settle()
print("status", body.status())
print("pelvis kin", kin.pelvis_pose()[0], "odom", body.obs["odometry"])

