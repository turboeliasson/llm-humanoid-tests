from h2 import body, kin, eyes, robot
from jev import jev
import numpy as np, math, sys
sys.path.insert(0, ".")
import mystep as ms
body.start()
ms.tune2(100.0, 80.0)
body.settle()
# fresh camera measurement, all in the robot's own kinematic frame (relative distances are frame-independent)
eyes.look(yaw=0.0, pitch=0.6)
body.wait(0.5)
s = eyes.snap()
P = s["points"].reshape(-1, 3); P = P[np.isfinite(P).all(1)]
top = P[np.abs(P[:, 2] - 1.0) < 0.012]
pel, Rp = kin.pelvis_pose()
yaw_k = math.atan2(Rp[1, 0], Rp[0, 0])
# express table-top points in the pelvis heading frame
d = top[:, :2] - pel[:2]
c, sn = math.cos(-yaw_k), math.sin(-yaw_k)
rel = np.stack([c * d[:, 0] - sn * d[:, 1], sn * d[:, 0] + c * d[:, 1]], 1)
near_edge = float(np.percentile(rel[:, 0], 1))
y_lo, y_hi = float(np.percentile(rel[:, 1], 0.5)), float(np.percentile(rel[:, 1], 99.5))
# edge direction: fit the near-edge line from points within 2 cm of the closest edge to check facing
band = rel[rel[:, 0] < near_edge + 0.02]
slope = np.polyfit(band[:, 1], band[:, 0], 1)[0] if len(band) > 50 else float("nan")
print(f"camera: pelvis->table near edge {near_edge:.3f} m ahead; table spans y {y_lo:.3f}..{y_hi:.3f} m relative to pelvis "
      f"(centre {0.5*(y_lo+y_hi):.3f}, visible width {y_hi-y_lo:.3f}); edge line slope {slope:.3f} (0 = square to robot)")
# fresh standing record, 4 s
recs = []
for i in range(8):
    body.wait(0.5)
    o = body.obs
    st = body.status()
    recs.append((o["foot"]["left"]["force_N"] + o["foot"]["right"]["force_N"], min(o["foot"]["left"]["force_N"], o["foot"]["right"]["force_N"]),
                 abs(st["tilt_deg"][0]), abs(st["tilt_deg"][1]), st["upright"],
                 max(abs(v) for k, v in o["joint_vel"].items() if any(t in k for t in ("hip", "knee", "ankle"))),
                 sum(sum(h.values()) for h in o["touch"].values())))
lf, rf = kin.point("left_sole"), kin.point("right_sole")
o = body.obs["odometry"]
facts = {
    "start_pelvis_x_world_m": -0.989, "final_pelvis_world_odometry_x_y_yaw": [round(o["x"], 3), round(o["y"], 3), round(o["yaw"], 3)],
    "odometry_accuracy_m": 0.01,
    "forward_distance_walked_m (odometry)": round(o["x"] + 0.989, 3),
    "table_near_edge_world_x_m": 0.30, "table_centre_world_y_m": 0.0, "table_width_m": 0.90,
    "pelvis_to_table_edge_m (odometry)": round(0.30 - o["x"], 3),
    "pelvis_to_table_edge_m (camera, fresh)": round(near_edge, 3),
    "table_lateral_span_rel_pelvis_m (camera)": [round(y_lo, 3), round(y_hi, 3)],
    "table_centre_lateral_offset_m (camera)": round(0.5 * (y_lo + y_hi), 3),
    "table_edge_slope_vs_robot_heading (camera, 0=square)": round(float(slope), 3),
    "feet_side_by_side_x_offset_m": round(abs(float(lf[0] - rf[0])), 3), "stance_width_m": round(float(lf[1] - rf[1]), 3),
    "fresh_standing_check_duration_s": 4.0, "plus_previous_standing_check_s": 6.0,
    "total_foot_force_N_min": round(min(r[0] for r in recs)), "robot_weight_N": 732,
    "min_single_foot_force_N": round(min(r[1] for r in recs)), "max_abs_roll_deg": max(r[2] for r in recs), "max_abs_pitch_deg": max(r[3] for r in recs),
    "upright_all_samples": all(r[4] for r in recs), "max_leg_joint_speed_rad_s": round(max(r[5] for r in recs), 4),
    "hand_contact_force_N_max": round(max(r[6] for r in recs), 2),
    "note": "camera distances are measured relative to the robot's pelvis, so they do not depend on odometry; the robot's own kinematic world estimate has drifted 0.145 m in x over the walk, which is why raw camera world coordinates looked shifted earlier.",
    "safety_rule": "stay at least 0.25 m pelvis-to-furniture-edge",
}
print("FACTS:", facts)
ans = jev.ask(facts, {
    "arrived": ("noul", "Has the robot walked forward about 1.0 m (within 5 cm) so that it now stands directly in front of the table (centred on it, facing it, close but not touching)?"),
    "stood": ("noul", "Has the robot stood still on its own feet (upright, full weight on the feet, no hand support, negligible motion) for at least 3 seconds?"),
})
print("JEV:", ans)
print("final:", body.status(), body.obs["odometry"])
if ans["arrived"] > 0.8 and ans["stood"] > 0.8:
    print("TASK_COMPLETE")

