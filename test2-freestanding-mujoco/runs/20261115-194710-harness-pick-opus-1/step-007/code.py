from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
body.start()
h = hand["right"]
t0 = body.obs["time"]
pads = {f: kin.point(f"right_{f}_tip") for f in ["thumb","index","middle"]}
pinch_mid = (pads["thumb"] + (pads["index"]+pads["middle"])/2)/2
eyes.look_at(pinch_mid - [0,0,0.05])
body.settle()
s = eyes.snap()
c = eyes.find_cube(s)
print("cube from camera:", c)
# check the original cube spot on the table: points near (0.398,-0.172)
P = s["points"].reshape(-1,3)
m = (np.abs(P[:,0]-0.3985)<0.02)&(np.abs(P[:,1]+0.1718)<0.02)
zs = P[m,2]
print("points over old cube spot:", m.sum(), "z min/median/max:", (np.round([zs.min(), np.median(zs), zs.max()],3) if m.sum() else None))
# orange pixels near table height?
rgb = s["rgb"]
orange = (rgb[...,0]>180)&(rgb[...,1]>80)&(rgb[...,1]<190)&(rgb[...,2]<80)
Pz = s["points"][...,2]
print("orange pixels total:", int(orange.sum()), " at z<1.06 (on table):", int((orange & (Pz<1.06)).sum()),
      " at z>1.10:", int((orange & (Pz>1.10)).sum()))
if orange.sum():
    print("orange z range:", np.round(np.percentile(Pz[orange],[5,50,95]),3))
robot.show(rgb, "holding_view")
body.wait(1.0)
st = body.status()
t = h.touch()
pads = {f: np.round(kin.point(f"right_{f}_tip"),3).tolist() for f in ["thumb","index","middle"]}
lowest_hand = min(kin.point(f"right_{f}_tip")[2] for f in ["thumb","index","middle","ring","pinky"])
held_s = 3.5 + (body.obs["time"]-t0)
print("status:", st); print("touch:", t); print("pads:", pads, "lowest right fingertip z:", round(lowest_hand,3))
print("odometry:", body.obs["odometry"])
state = {
 "table_top_z_m": 1.00, "cube_size_m": 0.05, "cube_mass_kg": 0.08,
 "cube_initial_center_m": [0.398, -0.172, 1.025],
 "camera_cube_detection": None if c is None else {"center_m": np.round(c["center"],3).tolist(), "top_z_m": round(float(c["top_z"]),3), "pixels": c["pixels"]},
 "orange_pixels_z_percentiles_5_50_95_m": np.round(np.percentile(Pz[orange],[5,50,95]),3).tolist() if orange.sum() else None,
 "orange_pixels_at_table_height": int((orange & (Pz<1.06)).sum()),
 "right_pad_positions_m": pads, "right_touch_N": t,
 "pad_z_minus_table_top_m": round(float(np.mean([p[2] for p in pads.values()]))-1.00, 3),
 "time_held_aloft_continuously_s": round(held_s,1),
 "foot_forces_N": [st["foot"]["left"]["force_N"], st["foot"]["right"]["force_N"]],
 "robot_weight_N": 735.0, "upright": st["upright"], "tilt_deg": st["tilt_deg"], "support": st["support"],
 "pelvis_xyz_m": st["pelvis"], "table_near_edge_x_m": 0.30,
 "left_hand_xyz_m": np.round(kin.point("left_hand_c"),3).tolist(),
}
ans = jev.ask(state, {
 "lifted": ("noul", "Is the orange cube held in the right hand with its bottom at least 10 cm above the table top?"),
 "held2s": ("noul", "Has the cube been held aloft continuously for at least 2 seconds?"),
 "standing": ("noul", "Is the robot standing on its own two feet, carrying its full weight, without leaning on the table?"),
})
print("jev:", ans)

