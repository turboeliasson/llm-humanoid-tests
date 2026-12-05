from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
print("waist", body.target["waist_yaw_joint"], "left hand_c", kin.point("left_hand_c"))
eyes.look_at([0.40, 0.0, 1.03])
body.wait(0.8)
s = eyes.snap()
c = eyes.find_cube(s)
print("cube", c)
robot.show(s["rgb"], "view")

