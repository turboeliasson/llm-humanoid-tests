from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
h = hand["left"]
print("lift", h.pinch_at([0.36, 0.05, 1.16], 0.0, 0.05, 1.5), h.touch())
body.move({"waist_yaw_joint": 0.0}, 2.5)
body.settle()
print("after waist", h.touch(), kin.point("left_hand_c"))
print("carry", h.pinch_at([0.20, 0.24, 1.12], 0.0, 0.05, 2.0), h.touch())
body.settle()
print("close", h.close_until_touch(["thumb", "index", "middle"], force=8.0))
body.wait(0.5)
print("touch", h.touch())
eyes.look(yaw=0.5, pitch=0.9)
body.wait(0.8)
s = eyes.snap()
print("cube", eyes.find_cube(s))
robot.show(s["rgb"], "left_carry")
print("status", body.status())
import sys, os; sys.path.insert(0, os.getcwd()); import mystep
print(mystep.report())

