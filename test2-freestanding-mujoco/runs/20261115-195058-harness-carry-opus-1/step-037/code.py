from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
hl = hand["left"]
print("waist", body.target["waist_yaw_joint"], "left hand_c", kin.point("left_hand_c"))
ctr = np.array([0.39873, 0.00476, 1.05005 - 0.018])
r2 = hl.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
print("pick L", r2)
if not r2["ok"]:
    body.move({"waist_yaw_joint": -0.45}, 1.5); body.settle()
    r2 = hl.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
    print("pick L retry waist -0.45", r2)
body.settle()
print("touch L", hl.touch())
print("status", body.status())

