from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
robot.reset()
body.start(fresh=True)
body.settle()
print("status", body.status())
print("odom", body.obs["odometry"])
eyes.look(pitch=0.75)
body.wait(1.0)
s = eyes.snap()
c = eyes.find_cube(s)
print("cube", c)
robot.show(s["rgb"], "after_reset")

