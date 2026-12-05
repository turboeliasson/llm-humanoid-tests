from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
body.start()
h = hand["right"]
r = h.pinch_at([0.36, -0.20, 1.15], 0.0, 0.05, 1.5)
print("pinch_at small", r)
body.settle()
t = h.touch(); print("touch", t)
if t["thumb"] < 2 or (t["index"] + t["middle"]) < 2:
    print("grip weak, stop")
else:
    r = h.pinch_at([0.20, -0.24, 1.10], 0.0, 0.05, 2.5)
    print("pinch_at carry", r)
    body.settle()
    t = h.touch(); print("touch", t)
    print("status", body.status())
    print("odom", body.obs["odometry"])
    if t["thumb"] > 2:
        w = body.walk(forward=-0.15)
        print("walk", w)
        body.settle()
        print("touch", h.touch())
        print("status", body.status())
        print("odom", body.obs["odometry"])
        print("rhand", kin.point("right_hand_c"))

