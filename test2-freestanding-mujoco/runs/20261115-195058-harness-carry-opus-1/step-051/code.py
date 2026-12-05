import sys, os
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
import mystep
robot.reset()
body.start(fresh=True)
body.settle(); body.wait(1.0)
print("time", body.obs["time"], "status", body.status())
print("before", mystep.report())
eyes.look(yaw=0.0, pitch=0.3)
r = body.step("left", dx=-0.02, dy=0.30, dyaw=0.0, lift=0.05, swing_s=2.5)
print("step", {k: r[k] for k in r if k != "status"}, r["status"])
body.settle(); body.wait(1.0)
print("after", mystep.report())
print("status", body.status())
print("pelvis kin", kin.pelvis_pose()[0])

