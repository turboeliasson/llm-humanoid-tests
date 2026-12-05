from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
eyes.look(yaw=-0.9, pitch=1.0)
body.wait(0.8)
s = eyes.snap()
print("cube", eyes.find_cube(s))
robot.show(s["rgb"], "hand_low")
eyes.look(yaw=-0.3, pitch=1.2)
body.wait(0.8)
s2 = eyes.snap()
print("cube2", eyes.find_cube(s2))
robot.show(s2["rgb"], "floor")

