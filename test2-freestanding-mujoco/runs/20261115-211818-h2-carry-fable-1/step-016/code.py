from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
h = hand["right"]
print("before:", body.status()["odometry"], h.touch())
# raise the forearm first so the hand leaves the table plane going up, then fold into the carry pose
body.move({"right_elbow_joint": 1.3}, 1.3)
print("after elbow: palm", kin.point("right_palm"), "middle tip", kin.point("right_middle_tip"), h.touch())
rc = h.carry(); print("carry:", rc)
print("carry pose: palm", kin.point("right_palm"), "middle tip", kin.point("right_middle_tip"))
body.settle()
o = body.status()["odometry"]; print("odo", o)
t = body.turn_to(0.0, tol=0.08); print("turn:", t)
body.settle()
print(body.status())
eyes.look(yaw=0.0, pitch=0.75); body.wait(0.4)
s = eyes.snap(); robot.show(s["rgb"], "squared_up")
print("cube:", eyes.find_cube(s))
print("palm", kin.point("right_palm"), "left middle tip", kin.point("left_middle_tip"))
