import sys, os; sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
r = robot.reset()
body.start(fresh=True)
body.settle()
print(body.status())
eyes.look(pitch=0.75); body.wait(0.5)
s = eyes.snap(); robot.show(s["rgb"], "after_reset")
print(eyes.find_cube(s))

