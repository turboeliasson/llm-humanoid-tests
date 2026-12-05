import sys, os
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
import mystep
mystep.W = 0.21
mystep.save_k(0.03)
body.start()
print("tuck L", body.reach("left", [{"point": "left_hand_c", "pos": [0.12, 0.24, 1.10], "w": 1.0}], duration=2.0))
body.settle()
eyes.look(yaw=0.0, pitch=0.3)
log = []
t0 = body.obs["time"]
for i in range(1, 7):
    od = body.obs["odometry"]
    if od["y"] >= 0.76:
        break
    f = mystep.feet()
    cc = 0.5 * (f["left"][0] + f["right"][0])
    dy = float(np.clip((0.80 - od["y"]) * 1.15, 0.03, 0.15))
    ok = mystep.stance(np.array([-0.02, cc[1] + dy]), 0.0, log, carry=False, tol=1.0)
    for l in log: print(l)
    log.clear()
    print("cycle", i, "dy", round(dy, 3), mystep.report(), "t", round(body.obs["time"] - t0, 1))
    if not ok:
        print("STOP"); break
    if body.obs["time"] - t0 > 250:
        print("time"); break
body.settle()
print("status", body.status())
print("pelvis kin", kin.pelvis_pose()[0], "odom", body.obs["odometry"])

