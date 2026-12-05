from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
body.start()
body.settle()
st = body.status()
print("status", st)
tilt = max(abs(t) for t in st["tilt_deg"])
if tilt > 3:
    print("tilt too large, abort")
else:
    s = eyes.snap()
    c = eyes.find_cube(s)
    print("cube", c)
    ctr = np.array(c["center"]).copy()
    ctr[2] = c["top_z"] - 0.018
    r = hand["right"].pick(ctr, yaw=0.0, width=0.05, lift=0.12)
    print("pick", r)
    body.settle()
    print("touch", hand["right"].touch())
    print("status", body.status())
    s2 = eyes.snap()
    c2 = eyes.find_cube(s2)
    print("cube after", c2)
    print("right pads", kin.point("right_thumb_tip"), kin.point("right_index_tip"))
    robot.show(s2["rgb"], "after_pick")

