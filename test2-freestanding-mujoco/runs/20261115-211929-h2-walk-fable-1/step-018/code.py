from h2 import body, hand, eyes, kin, robot, jev
body.start()
t0 = body.obs["time"]
print("before:", body.status()["odometry"])
r = body.turn_to(3.1)
print("turn:", r, body.status()["odometry"], "dt", body.obs["time"] - t0)
body.settle()
print("after settle:", body.status())

