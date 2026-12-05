from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
print("waist limits", kin.limits("waist_yaw_joint"))
body.move({"waist_yaw_joint": -0.30}, 2.0)
body.settle()
print("status", body.status())
h = hand["left"]
eyes.look(yaw=0.3, pitch=0.75)
body.wait(0.8)
s = eyes.snap()
c = eyes.find_cube(s)
print("cube", c)
ctr = np.array(c["center"]).copy(); ctr[2] = c["top_z"] - 0.018
r = h.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
print("pick", r)
body.settle()
print("touch", h.touch())
print("status", body.status())

