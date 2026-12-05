from h2 import body, hand, eyes, kin, robot, jev
body.start()
print("before:", body.status()["odometry"])
r = body.walk_to(-1.20, -0.15)
print("stage:", r)
body.settle()
print("after settle:", body.status())

