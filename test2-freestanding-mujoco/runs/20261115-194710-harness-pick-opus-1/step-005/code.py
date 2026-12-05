from h2 import body, hand, eyes, kin, robot
import numpy as np
body.start()
h = hand["right"]
h.tuck(0.5)
r = h.pinch_at(np.array([0.18,-0.22,1.16]), 0.0, 0.074, duration=3.0)
print("pre-pose:", r)
body.settle()
print("status:", body.status())
for p in ["right_hand_c","right_thumb_tip","right_index_tip","right_middle_tip"]:
    print(p, np.round(kin.point(p),3))
print("touch:", h.touch())
eyes.look(yaw=-0.1, pitch=0.75)
body.settle()
s = eyes.snap()
c = eyes.find_cube(s)
print("cube:", c)
robot.show(s["rgb"], "prepose_view")

