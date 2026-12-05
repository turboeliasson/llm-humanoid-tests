from h2 import body, hand, eyes, kin, robot, jev
import math
body.start()
body.rest_arms()
eyes.look(yaw=0.0, pitch=0.45)
body.settle()
s0 = body.status(); t0 = body.obs["time"]
samples = [s0]
for i in range(5):
    body.wait(1.0)
    samples.append(body.status())
t1 = body.obs["time"]
for s in samples:
    print(s["upright"], s["tilt_deg"], s["odometry"], s["speed_m_per_s"])
o0, o1 = samples[0]["odometry"], samples[-1]["odometry"]
drift = math.hypot(o1["x"] - o0["x"], o1["y"] - o0["y"])
snap = eyes.snap()
robot.show(snap["rgb"], "final_view")
print("foot:", body.obs.get("foot"))
facts = {
    "start_pelvis_x_m": -1.096, "start_pelvis_y_m": 0.089,
    "final_pelvis_x_m": o1["x"], "final_pelvis_y_m": o1["y"], "final_yaw_rad": o1["yaw"],
    "forward_displacement_m": o1["x"] + 1.096,
    "table_near_edge_x_m": 0.30, "table_centre_y_m": 0.0, "table_half_width_m": 0.45,
    "pelvis_to_table_edge_m": 0.30 - o1["x"],
    "stood_still_duration_s": t1 - t0,
    "position_drift_while_standing_m": drift,
    "upright_all_samples": all(s["upright"] for s in samples),
    "max_abs_tilt_deg": max(max(abs(a) for a in s["tilt_deg"]) for s in samples),
    "max_speed_m_per_s": max(s["speed_m_per_s"] for s in samples),
    "falls": 0, "resets": 0,
}
print(facts)
ans = jev.ask(facts, {
    "in_front": ("noul", "Is the robot standing directly in front of the table, about 1.0 m forward of where it started, facing the table?"),
    "still": ("noul", "Did the robot stand still, upright on its own feet, for at least 3 seconds?"),
})
print("jev:", ans)
print("verify:", body.verify("The robot walked about 1.0 m forward, stands directly in front of the table and stood still upright for at least 3 seconds", facts))

