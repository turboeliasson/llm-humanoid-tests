from h2 import body, kin, eyes, robot
from jev import jev
import numpy as np, math, sys
sys.path.insert(0, ".")
import mystep as ms
body.start()
ms.tune2(100.0, 80.0)
body.settle()
recs = []
t_begin = body.obs["time"]
for i in range(12):
    body.wait(0.5)
    o = body.obs
    st = body.status()
    jv = np.abs([v for k, v in o["joint_vel"].items() if any(s in k for s in ("hip", "knee", "ankle"))]).max()
    touch = sum(sum(h.values()) for h in o["touch"].values())
    recs.append(dict(t=o["time"] - t_begin, fl=o["foot"]["left"]["force_N"], fr=o["foot"]["right"]["force_N"], roll=st["tilt_deg"][0], pitch=st["tilt_deg"][1],
                     x=o["odometry"]["x"], y=o["odometry"]["y"], yaw=o["odometry"]["yaw"], upright=st["upright"], legvel=float(jv), touch=touch,
                     comerr=st["com_error_mm"]))
for r in recs:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
dur = recs[-1]["t"] - recs[0]["t"] + 0.5
tot = [r["fl"] + r["fr"] for r in recs]
xs = [r["x"] for r in recs]; ys = [r["y"] for r in recs]
facts = {
    "standing_observation_duration_s": round(dur, 1),
    "upright_flag_all_samples": all(r["upright"] for r in recs),
    "total_foot_force_N_min_max": [round(min(tot), 0), round(max(tot), 0)],
    "robot_weight_N": round(kin.mass * 9.81, 0),
    "left_foot_force_N_min": round(min(r["fl"] for r in recs), 0),
    "right_foot_force_N_min": round(min(r["fr"] for r in recs), 0),
    "max_abs_roll_deg": max(abs(r["roll"]) for r in recs), "max_abs_pitch_deg": max(abs(r["pitch"]) for r in recs),
    "pelvis_drift_during_stand_mm": round(1000 * math.hypot(max(xs) - min(xs), max(ys) - min(ys)), 1),
    "max_leg_joint_speed_rad_s": round(max(r["legvel"] for r in recs), 3),
    "hand_touch_total_N_max": round(max(r["touch"] for r in recs), 2),
}
print("facts so far:", facts)
# camera check of the table
eyes.look(yaw=0.0, pitch=0.6)
body.wait(0.5)
s = eyes.snap()
robot.show(s["rgb"], "view_at_goal")
P = s["points"].reshape(-1, 3)
ok = np.isfinite(P).all(1)
P = P[ok]
top = P[(np.abs(P[:, 2] - 1.0) < 0.012) & (np.abs(P[:, 1]) < 0.3)]
o = body.obs["odometry"]
if len(top) > 50:
    edge_x = float(np.percentile(top[:, 0], 1))
    print("table top pixels", len(top), "near-edge x (1st pct)", round(edge_x, 3))
else:
    edge_x = None
    print("table top not found in view", len(top))
cube = eyes.find_cube(s)
print("cube:", None if cube is None else np.round(cube["center"], 3).tolist())
lf, rf = kin.point("left_sole"), kin.point("right_sole")
facts.update({
    "start_pelvis_x_m (reset pose)": -0.989, "final_pelvis_odometry_xyyaw": [round(o["x"], 3), round(o["y"], 3), round(o["yaw"], 3)],
    "forward_distance_walked_m": round(o["x"] - (-0.989), 3),
    "table_near_edge_x_m_known": 0.30, "table_near_edge_x_m_measured_by_camera": None if edge_x is None else round(edge_x, 3),
    "pelvis_to_table_edge_m": round(0.30 - o["x"], 3), "table_centre_y_m": 0.0, "table_width_m": 0.9,
    "feet_side_by_side_x_offset_m": round(abs(lf[0] - rf[0]), 3),
})
print("FACTS:", facts)
ans = jev.ask(facts, {
    "arrived": ("noul", "Did the robot walk forward about 1.0 m (within 5 cm) and now stand directly in front of the table, centred on it and facing it, without touching it?"),
    "stood": ("noul", "Did the robot stand still on its own feet (upright, full weight on its feet, no hand support, negligible motion) for at least 3 seconds?"),
})
print("JEV:", ans)
body.settle()
print("final status:", body.status(), body.obs["odometry"])

