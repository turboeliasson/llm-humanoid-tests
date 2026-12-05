from h2 import body, hand, eyes, kin, robot, jev
import math
body.start()
print("before:", body.status()["odometry"])
r = body.walk_to(-0.50, -0.89)
print("walk:", r)
body.settle()
o = body.status()["odometry"]
print("after settle:", body.status())
# predicted outcome of a left turn to yaw 0 (measured drift: 0.35 m/rad backward, 0.15 m/rad left)
b, l = 0.35, 0.15
t0 = o["yaw"]
ic = math.sin(0) - math.sin(t0); isn = -math.cos(0) + math.cos(t0)
print("predicted after turn:", o["x"] - b*ic - l*isn, o["y"] - b*isn + l*ic)

