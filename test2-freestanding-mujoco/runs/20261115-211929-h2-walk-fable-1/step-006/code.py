from h2 import body, hand, eyes, kin, robot, jev
import math
body.start()
print("before:", body.status())
r = body.turn_to(-0.45)
print("turn:", r)
body.settle()
o = body.status()["odometry"]
print("after turn:", o)

