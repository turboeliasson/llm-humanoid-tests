from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
hl = hand["left"]
print("lift", hl.pinch_at([0.38, 0.05, 1.15], 0.0, 0.05, 1.5), hl.touch())
body.move({"waist_yaw_joint": 0.0}, 2.5)
body.settle()
print("after waist", hl.touch())
print("hover", hl.pinch_at([0.37, 0.39, 1.13], 0.0, 0.05, 2.0), hl.touch())
print("lower", hl.pinch_at([0.37, 0.39, 1.036], 0.0, 0.05, 1.5))
body.settle()
hl.release(); body.wait(0.5)
print("touch after release", hl.touch())
print("up", hl.pinch_at([0.37, 0.39, 1.16], 0.0, 0.08, 1.0))
print("tuck", body.reach("left", [{"point": "left_hand_c", "pos": [0.10, 0.27, 1.05], "w": 1.0}], duration=2.0))
body.settle()
eyes.look(yaw=0.4, pitch=0.75)
body.wait(0.8)
s = eyes.snap()
c = eyes.find_cube(s)
print("cube at corner", c)
robot.show(s["rgb"], "corner")
print("status", body.status())

