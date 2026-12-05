import sys, os, time
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
import mystep
mystep.W = 0.21
body.start()
eyes.look(yaw=0.0, pitch=0.3)
log = []
c = np.array([0.0, 0.0])
t0 = body.obs["time"]
for th in [0.3, 0.6, 0.9, 1.2]:
    ok = mystep.stance(c, th, log, carry=False)
    for l in log: print(l)
    log.clear()
    print("after th", th, mystep.report(), "t", round(body.obs["time"] - t0, 1))
    if not ok:
        print("STOP"); break
    if body.obs["time"] - t0 > 220:
        print("time limit"); break
print("status", body.status())

