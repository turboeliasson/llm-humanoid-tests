from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look(yaw=0.0, pitch=0.2)
print("before:", body.status()["odometry"])
r = body.walk_to(-0.15, -0.15, yaw=0.0)
print("approach:", r)
body.settle()
print("after settle:", body.status())

