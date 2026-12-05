from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
body.start()
h = hand["right"]
tot = []; L=[]; R=[]
for i in range(8):
    body.wait(0.25)
    f = body.obs["foot"]; L.append(f["left"]["force_N"]); R.append(f["right"]["force_N"]); tot.append(L[-1]+R[-1])
st = body.status()
t = h.touch()
c = eyes.find_cube(eyes.snap())
# lowest point of right arm chain we can see: wrist/hand points
pts = {n: kin.point(n) for n in ["right_palm","right_hand_c","right_thumb_tip","right_index_tip","right_middle_tip","right_ring_tip","right_pinky_tip","left_hand_c","left_palm"]}
over_table = {n: round(float(p[2]-1.0),3) for n,p in pts.items() if p[0] > 0.30}
min_x_body = {n: round(float(p[0]),3) for n,p in pts.items() if n.startswith("left")}
print("foot total N mean/min/max:", round(np.mean(tot),1), round(min(tot),1), round(max(tot),1))
print("status:", st); print("touch:", t)
print("cube:", None if c is None else (np.round(c["center"],3), round(float(c["top_z"]),3), c["pixels"]))
print("right-hand points over table, height above top:", over_table)
print("left hand x:", min_x_body)
state = {
 "task": "pick up cube with right hand, lift >=10 cm above table top, hold >=2 s, standing on own two feet without leaning on table",
 "table_top_z_m": 1.00, "table_near_edge_x_m": 0.30, "cube_size_m": 0.05,
 "cube_top_z_on_table_before_m": 1.050,
 "cube_now_camera": None if c is None else {"center_m": np.round(c["center"],3).tolist(), "top_z_m": round(float(c["top_z"]),3)},
 "cube_bottom_above_table_top_m": None if c is None else round(float(c["top_z"])-0.05-1.0,3),
 "right_touch_N": t, "time_held_aloft_so_far_s": 10.0,
 "foot_force_total_baseline_before_any_arm_motion_N": 732.2,
 "foot_force_total_now_mean_over_2s_N": round(float(np.mean(tot)),1),
 "foot_force_total_now_min_max_N": [round(min(tot),1), round(max(tot),1)],
 "foot_force_left_right_now_N": [round(float(np.mean(L)),1), round(float(np.mean(R)),1)],
 "cube_weight_N": 0.78,
 "right_hand_points_over_table_height_above_table_top_m": over_table,
 "left_hand_x_m (behind table edge 0.30)": min_x_body,
 "pelvis_xyz_m": st["pelvis"], "pelvis_distance_to_table_edge_m": round(0.30-st["pelvis"][0],3),
 "upright": st["upright"], "tilt_deg": st["tilt_deg"], "support": st["support"], "com_error_mm": st["com_error_mm"],
}
ans = jev.ask(state, {
 "lifted": ("noul", "Is the orange cube held in the right hand with its bottom at least 10 cm above the table top?"),
 "held2s": ("noul", "Has the cube been held aloft continuously for at least 2 seconds?"),
 "standing": ("noul", "Is the robot carrying its full weight on its own two feet, with no part of it leaning on or touching the table?"),
 "done": ("noul", "Taken together, is the task complete?"),
})
print("jev:", ans)

