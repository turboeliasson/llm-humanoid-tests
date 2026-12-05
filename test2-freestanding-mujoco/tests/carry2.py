import numpy as np, time
from h2 import body, hand, eyes, kin, robot
t0 = time.time()
body.start(fresh=True)
eyes.look(pitch=0.75)
c = eyes.find_cube()
h = hand["right"]
ctr = np.array([c["center"][0], c["center"][1], c["top_z"] - 0.024])
r = h.pick(ctr, yaw=0.0, width=0.05)
print("pick:", {k: r[k] for k in r if k not in ("facts", "touch_when_closed_N")})
print("carry:", h.carry())
print("hand rel pelvis", (kin.point("right_hand_c") - kin.pelvis_pose()[0]).round(3))
eyes.look(yaw=0.0, pitch=0.2)
log = []
def cb():
    t = body.obs["touch"]["right"]; return {}
def cb(b):
    if b.tickn % 60 == 0:
        o = b.obs; tt = o["touch"]["right"]
        print("  ", round(o["time"], 1), "pos", kin.xy.round(2).tolist(), "yaw", round(o["odometry"]["yaw"], 2), "cmd", [round(v, 2) for v in b.vel], "grip", round(sum(tt.values()), 1), "gyro", [round(x, 1) for x in o["imu"]["gyro"]], "tilt", round(o["imu"]["roll"], 2), round(o["imu"]["pitch"], 2))
body.on_tick.append(cb)
w = body.walk_to(0.0, 0.84, yaw=1.5708)
body.on_tick.clear()
print("walk:", {k: (v if k != "facts" else {q: v.get(q) for q in ("right_hand_touch_N", "walk_command", "seconds_in_phase")}) for k, v in w.items()}, "t", body.obs["time"])
print("touch", h.touch())
pl = h.place_in_box((0.0, 1.30), half=0.13, top_z=0.90)
if not pl["ok"] and "pelvis_to_box_m" in pl:
    print("retry walk", pl); body.walk_to(0.0, 0.84, yaw=1.5708); pl = h.place_in_box((0.0, 1.30), half=0.13, top_z=0.90)
print("place:", {k: pl[k] for k in pl if k != "facts"})
body.rest_arms()
body.wait(1.0)
print("status", body.status()["upright"], body.status()["odometry"], "jev checks", len(body.jev_log), "max p", max([j["p_stop"] for j in body.jev_log] or [0]), "robot time", body.obs["time"], "wall", round(time.time() - t0, 1))
