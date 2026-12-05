import numpy as np, time
from h2 import body, hand, eyes, kin, robot, arm_joints
body.jev_on = False
body.start(fresh=True)
eyes.look(pitch=0.75)
c = eyes.find_cube()
h = hand["right"]
ctr = np.array([c["center"][0], c["center"][1], c["top_z"] - 0.018])
r = h.pick(ctr, yaw=0.0, width=0.05)
print("pick:", r["ok"], r["touch_N"])
print("carry:", h.carry()["touch_N"])
def seg(tag, v, secs):
    body.vel = v
    for k in range(int(secs / 0.2)):
        body.tick(10)
        o = body.obs; t = o["touch"]["right"]
        rel = (kin.point("right_hand_c") - kin.pelvis_pose()[0])
        print(tag, round(o["time"], 1), "touch", [t[f] for f in ("thumb", "index", "middle", "ring")], "hand rel", rel.round(3).tolist(), "tilt", round(o["imu"]["roll"], 2), round(o["imu"]["pitch"], 2),
              "gyro", [round(x, 1) for x in o["imu"]["gyro"]], "wrist err", [round(body.target[n] - o["joint_pos"][n], 2) for n in arm_joints("right")[4:]],
              "thumb err", round(body.target["rh_right_thumb_CMC_FE"] - o["joint_pos"]["rh_right_thumb_CMC_FE"], 2))
        if sum(t.values()) < 0.3:
            print("LOST"); return False
    return True
ok = seg("stand", (0, 0, 0), 2) and seg("back", (-0.25, 0, 0), 3) and seg("stand", (0, 0, 0), 2) and seg("turnL", (0, 0, 0.6), 2.6) and seg("fwd", (0.4, 0, 0), 3) and seg("stand", (0, 0, 0), 2)
print("survived", ok)
