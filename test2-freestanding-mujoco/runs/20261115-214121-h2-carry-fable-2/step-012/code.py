import sys, os; sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot, jev
import nav
body.start()
r = nav.fine_to(-0.10, -0.01, 0.0, tol=0.04, yaw_tol=0.08, x_max=-0.06); print("fine", r)
p = nav.pose()
if p[0] > -0.05:
    r = nav.fine_to(-0.12, -0.01, 0.0, tol=0.04, yaw_tol=0.08, x_max=-0.06); print("fine2", r)
p = nav.pose(); print("stance", p)
eyes.look(pitch=0.75); body.wait(0.3)
c = eyes.find_cube(); print(c)
if -0.20 < p[0] <= -0.045 and abs(p[2]) < 0.2 and c is not None:
    ctr = [float(c["center"][0]), float(c["center"][1]), float(c["top_z"]) - 0.024]
    r = hand["right"].pick(ctr, yaw=float(p[2]), width=0.05, lift=0.12, surface_z=float(c["surface_z"]))
    print("pick", r)
print(body.status())
s = eyes.snap(); robot.show(s["rgb"], "after_pick")

