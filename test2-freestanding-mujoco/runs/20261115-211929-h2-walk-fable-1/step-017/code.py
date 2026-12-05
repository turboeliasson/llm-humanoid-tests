from h2 import body, hand, eyes, kin, robot, jev
body.start()
o0 = body.status()["odometry"]
print("before:", o0)
r = body.walk(0.0, 0.20, 0.0)
print("lateral test:", r)
body.settle()
o1 = body.status()["odometry"]
print("after settle:", o1, "dy =", o1["y"] - o0["y"])

