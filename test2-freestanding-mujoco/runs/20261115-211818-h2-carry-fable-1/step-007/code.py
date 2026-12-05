from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
h = hand["right"]
yaw = 0.22991257905960083
ctr = np.array([0.37222281098365784, -0.1526716947555542, 1.0503963389157078 - 0.024])
perp = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
ctr2 = ctr - 0.007*perp     # shift so index, middle and thumb all sit well inside the cube faces
print("odo", body.status()["odometry"])
h.free()
r = h.pick([float(v) for v in ctr2], yaw=yaw, width=0.06, lift=0.12)
print("pick:", r)
print("touch:", h.touch())
s2 = eyes.snap()
robot.show(s2["rgb"], "after_pick")
print("cube now:", eyes.find_cube(s2))
st = body.status(); print(st)
if r.get("ok"):
    rc = h.carry()
    print("carry:", rc)
    body.settle()
    print("touch:", h.touch())
    eyes.look(pitch=0.75); body.wait(0.3)
    s3 = eyes.snap(); robot.show(s3["rgb"], "carry")
    print("cube in carry:", eyes.find_cube(s3))
    print(body.status())
