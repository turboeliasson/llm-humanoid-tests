from h2 import body, hand, eyes, kin, robot, jev
body.start()
o = body.status()["odometry"]
print("before:", o)
r = body.walk(0.0, -o["y"], 0.0)
print("sidestep:", r)
body.settle()
print("after:", body.status())

