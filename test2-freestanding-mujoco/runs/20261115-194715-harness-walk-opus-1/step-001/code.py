from h2 import body, hand, eyes, kin, robot
from jev import jev
body.start()
st = body.status()
print("status:", st)
print("odometry:", body.obs["odometry"])
print("pelvis pose:", kin.pelvis_pose())
print("com:", kin.com())
print("left sole:", kin.point("left_sole"), "right sole:", kin.point("right_sole"))
print("right hand:", kin.point("right_hand_c"), "left hand:", kin.point("left_hand_c"))
eyes.look(yaw=0.0, pitch=0.4)
s = eyes.snap()
robot.show(s["rgb"], "front_view")
import numpy as np
d = s["depth_m"]
print("depth stats:", np.nanmin(d), np.nanmedian(d), np.nanmax(d))

