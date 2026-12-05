from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
body.start()
h = hand["right"]
names = [k for k in body.target if k.startswith("right") and any(f in k for f in ["thumb","index","middle"])]
print({k: round(body.target[k],3) for k in names})
print("touch before", h.touch())
r = h.close_until_touch(["thumb","index","middle"], force=5.0)
print("close", r)
body.wait(0.5)
print("touch after", h.touch())
print({k: round(body.target[k],3) for k in names})
eyes.look_at(kin.point("right_hand_c"))
body.wait(0.8)
s = eyes.snap()
print("cube", eyes.find_cube(s))
robot.show(s["rgb"], "hand")

