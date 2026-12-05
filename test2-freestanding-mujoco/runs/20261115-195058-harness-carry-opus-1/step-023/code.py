import sys, os, time
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
import mystep
mystep.W = 0.21
body.start()
log = []
c = np.array([0.0, -0.01])
t0 = body.obs["time"]
for th in [1.42, math.pi/2]:
    ok = mystep.stance(c, th, log, carry=False)
    for l in log: print(l)
    log.clear()
    print("after th", th, mystep.report(), "t", round(body.obs["time"] - t0, 1))
    if not ok:
        print("STOP"); break
body.settle()
st = body.status()
print("status", st)
print("rhand", kin.point("right_hand_c"))

