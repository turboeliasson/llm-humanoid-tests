from h2 import body, hand, eyes, kin, robot, jev
import math
body.start()
print("before:", body.status()["odometry"])
r = body.turn_to(0.0)
print("turn:", r, body.status()["odometry"])
body.settle()
o = body.status()["odometry"]
print("after turn:", o)
if body.status()["upright"] and abs(o["yaw"]) < 0.25 and -0.8 < o["x"] < -0.25 and -0.40 < o["y"] < 0.12:
    eyes.look(yaw=0.0, pitch=0.2)
    d = (-0.13 - o["x"]) / 0.85
    print("forward command", d)
    r = body.walk(d, 0.0, 0.0)
    print("forward:", r)
    body.settle()
    print("after forward:", body.status())
else:
    print("pose after turn outside the window; not walking in")

