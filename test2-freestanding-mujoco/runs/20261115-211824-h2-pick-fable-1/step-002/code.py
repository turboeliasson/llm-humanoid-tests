from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
body.settle()
s = eyes.snap()
c = eyes.find_cube(s)
print("cube:", c)
print("odo:", body.status()["odometry"])
center = [float(c["center"][0]), float(c["center"][1]), float(c["top_z"]) - 0.024]
h = hand["right"]
r = h.pick(center, yaw=0.0, width=0.05, lift=0.16)
print("pick:", r)
st = body.status()
print("status:", st)
print("palm:", kin.point("right_palm"), "thumb:", kin.point("right_thumb_tip"), "index:", kin.point("right_index_tip"))
s2 = eyes.snap()
robot.show(s2["rgb"], "after_pick")
print("cube after:", eyes.find_cube(s2))

