from h2 import body, hand, eyes, kin, robot, jev
import math
body.start()
print("before:", body.status()["odometry"])
r = body.walk(-0.45, 0.0, 0.0)
print("back:", r)
body.settle()
o = body.status()["odometry"]
print("after back:", o)
if body.status()["upright"] and o["x"] < -0.15 and abs(abs(o["yaw"]) - math.pi) < 0.5:
    # straight ahead (away from the table) until x is about -0.83
    d = (o["x"] + 0.83) / max(0.5, -math.cos(o["yaw"]))
    d = min(max(d, 0.0), 0.8)
    print("forward need", d)
    if d > 0.12:
        r = body.walk(d + 0.12, 0.0, 0.0)
        print("forward:", r)
        body.settle()
    print("after forward:", body.status())

