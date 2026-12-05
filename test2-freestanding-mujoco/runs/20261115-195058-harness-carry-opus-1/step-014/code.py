from h2 import body, hand, eyes, kin, robot
import numpy as np
body.start()
print("touch", hand["right"].touch())
print("rhand", kin.point("right_hand_c"), "thumb", kin.point("right_thumb_tip"))
eyes.look_at(kin.point("right_hand_c"))
body.wait(0.8)
s = eyes.snap()
print("cube near hand view", eyes.find_cube(s))
robot.show(s["rgb"], "hand_view")
eyes.look(yaw=-0.3, pitch=1.0)
body.wait(0.8)
s2 = eyes.snap()
print("cube floor view", eyes.find_cube(s2))
robot.show(s2["rgb"], "floor_view")

