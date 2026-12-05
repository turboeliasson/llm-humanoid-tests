from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
h = hand["right"]
s = eyes.snap()
c = eyes.find_cube(s)
ctr = np.array(c["center"]).copy(); ctr[2] = c["top_z"] - 0.018
r = h.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
print("pick", r)
body.settle()
if r["ok"]:
    print("carry", h.pinch_at([0.40, 0.0, 1.13], 0.0, 0.05, 2.0), h.touch())
    print("lower", h.pinch_at([0.40, 0.0, 1.036], 0.0, 0.05, 1.5), h.touch())
    body.settle()
    print("release", h.release())
    body.wait(0.5)
    print("touch after release", h.touch())
    print("up", h.pinch_at([0.40, 0.0, 1.16], 0.0, 0.08, 1.0))
    print("tuck", body.reach("right", [{"point": "right_hand_c", "pos": [0.10, -0.27, 1.05], "w": 1.0}], duration=2.0))
    body.settle()
    eyes.look(yaw=0.0, pitch=0.75)
    body.wait(0.8)
    s = eyes.snap()
    c2 = eyes.find_cube(s)
    print("cube now", c2)
    robot.show(s["rgb"], "relay")
print("status", body.status())

