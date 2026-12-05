from h2 import body, hand, eyes, kin, robot, jev
import math
body.start()
print("before:", body.status()["odometry"])
r = body.walk(0.50, 0.0, 0.0)
print("forward:", r)
body.settle()
o = body.status()["odometry"]
print("after forward:", o)
b, l = 0.35, 0.15
t0 = o["yaw"]
ic = -math.sin(t0); isn = -1 + math.cos(t0)
px, py = o["x"] - b*ic - l*isn, o["y"] - b*isn + l*ic
print("predicted after turn:", px, py)
if o["x"] < -0.5 and o["yaw"] < -2.0 and body.status()["upright"]:
    r = body.turn_to(0.0)
    print("turn:", r, body.status()["odometry"])
    body.settle()
    print("after turn:", body.status())
else:
    print("pose not as expected; not turning")

