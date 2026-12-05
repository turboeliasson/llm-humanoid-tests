from h2 import body, hand, eyes, kin, robot
from jev import jev
import math
body.start()
print(body.walk.__doc__)
o = body.obs["odometry"]
print("start odom:", o)
goal_x = 0.0  # 1.0 m forward of the start pose (x=-0.999)
# segment 1: about half way
fwd1 = (goal_x - o["x"]) / 2.0
r1 = body.walk(forward=fwd1)
print("seg1:", r1)
st = body.status()
print("after seg1 status:", st)
if r1.get("ok") and st["upright"]:
    o = body.obs["odometry"]
    # correct heading if drifted noticeably, then go the rest of the way
    fwd2 = (goal_x - o["x"]) * math.cos(o["yaw"])
    r2 = body.walk(forward=fwd2)
    print("seg2:", r2)
else:
    print("stopping after seg1")
body.settle()
st = body.status()
print("final status:", st)
print("final odom:", body.obs["odometry"])

