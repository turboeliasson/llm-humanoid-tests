import sys, os; sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, math
import nav
body.start()
h = hand["right"]
print("pose", np.round(nav.pose(),3), "touch", h.touch())
eyes.look_at([0.0, 1.3, 0.9])
r = h.place_in_box([0.0, 1.3], half=0.13, top_z=0.90)
print("place", r)
body.wait(1.0)
print("touch after", h.touch(), body.status()["odometry"])
for n in ("right_thumb_tip","right_index_tip","right_hand_c"):
    print(n, np.round(kin.point(n),3))
s = eyes.snap(); robot.show(s["rgb"], "after_drop")
rgb = s["rgb"].astype(int); P = s["points"]
m = (rgb[...,0]>170)&(rgb[...,1]>70)&(rgb[...,1]<190)&(rgb[...,2]<90)
print("orange px", int(m.sum()))
if m.sum():
    pts = P[m]; print("mean", pts.mean(0), "min", pts.min(0), "max", pts.max(0))

