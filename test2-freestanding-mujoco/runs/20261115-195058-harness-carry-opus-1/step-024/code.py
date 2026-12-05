import sys, os
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
robot.reset()
body.start(fresh=True)
body.settle()
print("status", body.status())
eyes.look(yaw=0.0, pitch=0.75)
body.wait(1.0)
s = eyes.snap()
c = eyes.find_cube(s)
print("cube", c)
# check reachability of relay poses with IK only (no motion)
arm_r = [k for k in body.target if k.startswith("right_") and ("shoulder" in k or "elbow" in k or "wrist" in k)]
arm_l = [k for k in body.target if k.startswith("left_") and ("shoulder" in k or "elbow" in k or "wrist" in k)]
print(arm_r, arm_l)
for side, arm, pts in [("right", arm_r, [[0.40, 0.02, 1.10], [0.40, 0.02, 1.032]]), ("left", arm_l, [[0.40, 0.02, 1.10], [0.40, 0.02, 1.032], [0.0, 1.0, 1.05], [0.0, 0.42, 1.05]])]:
    for p in pts:
        g, e = kin.ik(arm, [{"point": f"{side}_hand_c", "pos": p, "w": 1.0}], body.target)
        print(side, p, "ik err", round(float(e), 4))

