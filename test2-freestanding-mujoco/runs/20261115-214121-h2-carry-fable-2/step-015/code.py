import sys, os; sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
print(body.status()["odometry"])
eyes.look(pitch=1.0); body.wait(0.4)
s = eyes.snap(); robot.show(s["rgb"], "down")
rgb = s["rgb"].astype(int); P = s["points"]
m = (rgb[...,0]>170)&(rgb[...,1]>70)&(rgb[...,1]<190)&(rgb[...,2]<90)
print("orange px", m.sum())
if m.sum():
    pts = P[m]; print("mean", pts.mean(0), "min", pts.min(0), "max", pts.max(0))
print(eyes.find_cube(s))
import inspect; print(inspect.getsource(robot.reset))

