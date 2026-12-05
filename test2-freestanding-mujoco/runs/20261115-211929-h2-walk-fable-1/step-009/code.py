from h2 import body, hand, eyes, kin, robot, jev
body.start()
print("before:", body.status()["odometry"])
r = body.walk(-0.45, 0.0, 0.0)
print("back:", r)
body.settle()
print("after settle:", body.status()["odometry"])

