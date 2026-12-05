from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
body.start()
h = hand["right"]
od = body.obs["odometry"]; print("odom start", od)
turn = np.pi/2 - od["yaw"]
w = body.walk(turn=turn)
print("turn", w)
body.settle()
print("touch", h.touch())
od = body.obs["odometry"]; print("odom", od)
print("status", body.status())
print("rhand", kin.point("right_hand_c"))

