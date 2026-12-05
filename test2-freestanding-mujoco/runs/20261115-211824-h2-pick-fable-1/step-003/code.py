from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
h = hand["right"]
samples = []
t0 = body.obs["time"]
for i in range(7):
    s = eyes.snap()
    c = eyes.find_cube(s)
    st = body.status()
    bottom = (float(c["top_z"]) - 0.05) if c else None
    samples.append({"t_s": round(body.obs["time"] - t0, 2), "cube_bottom_z_m": None if bottom is None else round(bottom, 3),
                    "right_touch_N": {k: round(v, 2) for k, v in st["touch"]["right"].items()},
                    "left_touch_N_sum": round(sum(st["touch"]["left"].values()), 2),
                    "upright": st["upright"], "tilt_deg": st["tilt_deg"], "holding": st["holding"]})
    print(samples[-1])
    body.wait(0.5)
s = eyes.snap()
robot.show(s["rgb"], "held")
c = eyes.find_cube(s)
st = body.status()
print("final cube:", c, "odo:", st["odometry"], "foot:", body.obs.get("foot"))
bottoms = [x["cube_bottom_z_m"] for x in samples if x["cube_bottom_z_m"] is not None]
facts = {"table_top_z_m": 1.00, "cube_bottom_z_min_over_hold_m": min(bottoms), "samples_with_cube_seen": len(bottoms),
         "hold_duration_s": samples[-1]["t_s"], "right_hand_holding": st["holding"].get("right", False),
         "right_touch_N": st["touch"]["right"], "left_hand_touch_N_sum": sum(st["touch"]["left"].values()),
         "upright": st["upright"], "tilt_deg": st["tilt_deg"], "pelvis_x_m": st["odometry"]["x"], "table_near_edge_x_m": 0.30,
         "foot": str(body.obs.get("foot"))}
print(facts)
p = body.verify("The orange cube is held in the right hand at least 10 cm above the table top for at least 2 seconds while the robot stands upright on its own feet without leaning on the table", facts)
print("jev:", p)
ok = len(bottoms) == len(samples) and min(bottoms) >= 1.10 and samples[-1]["t_s"] >= 2.0 and st["upright"] and st["holding"].get("right") and p > 0.6
print("TASK_COMPLETE" if ok else "NOT_YET")

