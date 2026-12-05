import sys, os
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
robot.reset()
body.start(fresh=True)
body.settle()
print("status", body.status())
import mystep
print("stance", mystep.report())
eyes.look(yaw=0.0, pitch=0.75)
body.wait(1.0)
s = eyes.snap()
c = eyes.find_cube(s)
print("cube", c)
np.save("cube_start.npy", np.array(c["center"]))
# tuck right arm up so the hand stays above table height
r = body.reach("right", [{"point": "right_hand_c", "pos": [0.12, -0.24, 1.12], "w": 1.0}], duration=2.5)
print("reach", r, kin.point("right_hand_c"))
body.settle()
print("status", body.status())

