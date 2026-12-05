from h2 import body, hand, eyes, kin, robot, jev
body.start()
body.settle()
print(body.status()["odometry"])
eyes.look(pitch=0.75); body.wait(0.4)
s = eyes.snap()
c = eyes.find_cube(s)
print("cube:", c)
ctr = [float(c["center"][0]), float(c["center"][1]), float(c["top_z"]) - 0.024]
h = hand["right"]
r = h.pick(ctr, yaw=0.0, width=0.05, lift=0.12)
print("pick:", r)
print("touch:", h.touch())
s2 = eyes.snap()
robot.show(s2["rgb"], "after_pick")
print("cube now:", eyes.find_cube(s2))
print(body.status())
