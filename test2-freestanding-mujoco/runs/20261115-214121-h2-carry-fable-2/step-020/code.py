import sys, os; sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, math
import nav
body.start()
h = hand["right"]
eyes.look(yaw=0.0, pitch=0.3)
gx, gy = 0.0, 0.68
p = nav.pose(); bearing = math.atan2(gy - p[1], gx - p[0]); print("pose", np.round(p,3), "bearing", round(bearing,3))
body.watch("turn", "turning on the spot; the robot stays upright and the right hand keeps holding the cube")
ok = body.turn_to(bearing); body.unwatch(); body.settle()
p = nav.pose(); print("turned", ok, np.round(p,3), "touch", h.touch())
bearing = math.atan2(gy - p[1], gx - p[0])
r = nav.fine_to(gx, gy, bearing, tol=0.07, yaw_tol=0.15); print("walk", r, "touch", h.touch())
r = nav.fine_to(gx, gy, math.pi/2, tol=0.05, yaw_tol=0.10); print("trim", r, "touch", h.touch())
print(body.status())
eyes.look(pitch=0.75); body.wait(0.3)
s = eyes.snap(); robot.show(s["rgb"], "at_bin")

