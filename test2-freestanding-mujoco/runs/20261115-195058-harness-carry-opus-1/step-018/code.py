import sys, os
sys.path.insert(0, os.getcwd())
print(os.getcwd(), os.path.exists("mystep.py"))
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
import mystep
body.start()
print("before", mystep.report(), "touch", hand["right"].touch())
log = []
c = np.array([-0.15, 0.02])
ok = True
for th in [0.30, 0.60, 0.90]:
    ok = mystep.stance(c, th, log)
    for l in log: print(l)
    log.clear()
    print("after th", th, mystep.report(), "touch", hand["right"].touch())
    if not ok:
        print("STOP"); break
print("status", body.status())

