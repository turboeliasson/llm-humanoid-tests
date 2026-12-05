from h2 import body, hand, eyes, kin, robot, jev
import math
body.start()
r = body.walk_to(-0.55, -0.03, yaw=0.0); print("back", r)
body.settle(); print(body.status()["odometry"])
r = body.walk_to(-0.07, -0.03, yaw=0.0); print("fwd", r)
body.settle()
o = body.status()["odometry"]; print(o)
eyes.look(pitch=0.75); body.wait(0.3)
s = eyes.snap(); robot.show(s["rgb"], "stance")
print(eyes.find_cube(s))

