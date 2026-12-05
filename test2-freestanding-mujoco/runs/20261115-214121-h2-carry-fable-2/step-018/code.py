import sys, os; sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
import nav
body.start()
h = hand["right"]
print("hold", {k: (v if k!='posture' else '...') for k, v in body.hold.get("right", {}).items()})
for n in ("right_thumb_tip","right_index_tip","right_pinky_tip","right_hand_c"):
    print(n, np.round(kin.point(n),3))
ctr = np.array([0.4028, -0.1643, 1.0262]); surface_z = 1.0002
# raise the hovering hand a little higher while the body steps back in
r = h.reach(ctr + [0, 0, 0.14], 0.0, 0.09, 1.0, spread=1.0); print("raise", r)
r = nav.fine_to(-0.10, 0.0, 0.0, tol=0.04, yaw_tol=0.08, x_max=-0.06); print("fine", r, "hold err", body.hold["right"].get("err"))
ok = False; quiet = 0
for i in range(500):
    body.tick()
    g = body.obs["imu"]["gyro"]
    if body.hold["right"].get("err", 1.0) < 0.005 and body.speed < 0.02 and abs(g[0])+abs(g[1])+abs(g[2]) < 0.12:
        quiet += 1
    else:
        quiet = 0
    if quiet >= 75:
        ok = True; break
p = nav.pose()
print("quiet", ok, "ticks", i, "err", body.hold["right"].get("err"), "speed", body.speed, "pose", np.round(p,3))
for n in ("right_thumb_tip","right_index_tip","right_hand_c"):
    print(n, np.round(kin.point(n),3))
eyes.look_at(ctr); body.wait(0.3)
s = eyes.snap(); robot.show(s["rgb"], "hovering")
print("cube", eyes.find_cube(s))

