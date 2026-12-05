from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
body.start()
st = body.status()
print("status", st)
print("odom", body.obs["odometry"])
print("pelvis", kin.pelvis_pose())
print("com", kin.com())
print("right_hand_c", kin.point("right_hand_c"), "left_hand_c", kin.point("left_hand_c"))
print("cam", kin.camera_pose())
eyes.look(pitch=0.75)
body.wait(1.0)
s = eyes.snap()
c = eyes.find_cube(s)
print("cube", c)
robot.show(s["rgb"], "table_view")

