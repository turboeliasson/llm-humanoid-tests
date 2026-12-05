import sys, os; sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, math
import nav
body.start()
h = hand["right"]
p = nav.pose(); pz, _ = kin.pelvis_pose()
c, s_ = math.cos(p[2]), math.sin(p[2])
ready = np.array([pz[0] + c*0.20 - s_*(-0.22), pz[1] + s_*0.20 + c*(-0.22), 1.08])
r = h.reach(ready, float(p[2]), 0.07, 1.8); print("retract", r)
h.free(); body.rest_arms(); body.settle()
print("hand_c", np.round(kin.point("right_hand_c"),3))
eyes.look_at([0.0, 1.25, 0.82]); body.wait(0.5)
s = eyes.snap(); robot.show(s["rgb"], "final")
rgb = s["rgb"].astype(int); P = s["points"]
m = (rgb[...,0]>170)&(rgb[...,1]>70)&(rgb[...,1]<190)&(rgb[...,2]<90)
n = int(m.sum()); print("orange px", n)
st = body.status(); print(st)
facts = {"robot_upright": st["upright"], "tilt_deg": st["tilt_deg"], "pelvis_xy_m": [st["odometry"]["x"], st["odometry"]["y"]],
         "right_hand_touch_N": st["touch"]["right"], "holding": st["holding"],
         "bin_footprint_x_m": [-0.2, 0.2], "bin_footprint_y_m": [1.1, 1.5], "bin_floor_z_m": 0.80, "bin_rim_z_m": 0.90, "cube_side_m": 0.05,
         "orange_pixels_seen_in_fresh_picture": n}
if n:
    pts = P[m]; med = np.median(pts, axis=0)
    print("median", med, "min", pts.min(0), "max", pts.max(0))
    facts.update({"cube_seen_centre_xy_m": [round(float(med[0]),3), round(float(med[1]),3)], "cube_seen_top_z_m": round(float(np.percentile(pts[:,2],90)),3),
                  "cube_seen_min_xyz_m": [round(float(v),3) for v in pts.min(0)], "cube_seen_max_xyz_m": [round(float(v),3) for v in pts.max(0)]})
    inside = (-0.2 < med[0] < 0.2) and (1.1 < med[1] < 1.5) and (0.80 < med[2] < 0.90)
else:
    inside = False
a = jev.ask(facts, {"in_bin": ("noul", "Is the orange cube resting inside the blue bin (within its footprint, on its floor below the rim)?"),
                    "standing": ("noul", "Is the robot standing upright with its right hand empty?")})
print("jev", a, "inside", inside)
if inside and st["upright"] and a["in_bin"] > 0.7 and a["standing"] > 0.7:
    print("TASK_COMPLETE")

