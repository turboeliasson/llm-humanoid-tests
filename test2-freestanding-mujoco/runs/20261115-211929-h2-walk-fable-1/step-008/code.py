from h2 import body, hand, eyes, kin, robot, jev
body.start()
print("before:", body.status()["odometry"])
r = body.turn_to(-0.45)
print("turn:", r, body.status()["odometry"])
body.settle()
print("after settle:", body.status()["odometry"])

