from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
body.rest_arms()
r = robot.reset()
print("reset:", r)
body.start(fresh=True)
body.settle()
print(body.status())
eyes.look(yaw=0.0, pitch=0.75); body.wait(0.5)
s = eyes.snap()
robot.show(s["rgb"], "after_reset")
print("cube:", eyes.find_cube(s))
