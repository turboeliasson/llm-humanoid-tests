from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
h = hand["left"]
ctr = np.array([0.39859, -0.00022, 1.05034 - 0.018])
r = h.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
print("pick", r)
body.settle()
print("touch", h.touch())
print("status", body.status())
print("left hand_c", kin.point("left_hand_c"))

