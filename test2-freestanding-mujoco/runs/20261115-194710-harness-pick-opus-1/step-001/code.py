from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
body.start()
st = body.status()
print("status:", st)
print("odometry:", body.obs["odometry"])
print("pelvis pose:", kin.pelvis_pose())
print("com:", kin.com())
for p in ["right_palm","right_hand_c","right_index_tip","right_thumb_tip","left_hand_c","left_sole","right_sole"]:
    print(p, np.round(kin.point(p),3))
print("camera:", kin.camera_pose())
eyes.look(yaw=0.0, pitch=0.75)
body.settle()
s = eyes.snap()
c = eyes.find_cube(s)
print("cube:", c)
robot.show(s["rgb"], "table_view")

