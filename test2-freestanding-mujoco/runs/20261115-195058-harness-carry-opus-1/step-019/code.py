import sys, os
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
h = hand["right"]
print("touch", h.touch())
p = kin.point("right_hand_c")
print("hand_c", p, "thumb", kin.point("right_thumb_tip"), "index", kin.point("right_index_tip"), "middle", kin.point("right_middle_tip"), "ring", kin.point("right_ring_tip"))
eyes.look_at(p)
body.wait(0.8)
s = eyes.snap()
print("cube", eyes.find_cube(s))
img = s["rgb"]
robot.show(img, "grip")

