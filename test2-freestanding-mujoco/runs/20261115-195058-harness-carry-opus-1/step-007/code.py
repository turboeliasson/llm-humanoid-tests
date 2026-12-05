from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
body.start()
h = hand["right"]
s = eyes.snap()
c = eyes.find_cube(s)
ctr = np.array(c["center"]).copy(); ctr[2] = c["top_z"] - 0.018
r = h.pick(ctr, yaw=0.0, width=0.05, lift=0.12)
print("pick", r)
body.settle()
if not r["ok"]:
    print("pick failed")
else:
    print(h.pinch_at([0.30, -0.22, 1.13], 0.0, 0.05, 1.5))
    print(h.pinch_at([0.14, -0.26, 1.02], 0.0, 0.05, 2.0))
    body.settle()
    print("touch", h.touch())
    print("close", h.close_until_touch(["thumb","index","middle"], force=5.0))
    body.wait(0.5)
    print("touch", h.touch())
    print("status", body.status())
    print("rhand", kin.point("right_hand_c"))
    eyes.look_at(kin.point("right_hand_c"))
    body.wait(0.8)
    s = eyes.snap()
    print("cube", eyes.find_cube(s))
    robot.show(s["rgb"], "carry")

