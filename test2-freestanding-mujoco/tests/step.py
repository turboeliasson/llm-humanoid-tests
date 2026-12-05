import numpy as np
from h2 import body, hand, eyes, kin, robot, leg_joints
def line(tag):
    s = body.status(); o = body.obs
    print(tag, "err", s["com_error_mm"], "tilt", s["tilt_deg"], "pelvis", s["pelvis"], "shareL", s["left_load_share"], "copL", s["foot"]["left"]["cop_xy_in_sole"], "copR", s["foot"]["right"]["cop_xy_in_sole"],
          "knee/ankR err", [round(body.target[n]-o["joint_pos"][n],3) for n in leg_joints("left")[3:]])
body.start(fresh=True)
body.wait(3.0); line("stand")
body.move({"right_shoulder_pitch_joint": -1.2, "right_elbow_joint": 0.3}, 2.0, settle=1.5); line("arm fwd")
body.move({"right_shoulder_pitch_joint": 0.35, "right_elbow_joint": 0.87}, 2.0, settle=1.0); line("arm back")
for sup in ("right", "both", "left", "both"):
    body.shift(sup, duration=3.0, settle=1.0); line("shift " + sup)
    if not body.status()["upright"]: break
for side in ("left", "right", "left", "right"):
    r = body.step(side, dx=0.08)
    print("step", side, {k: v for k, v in r.items() if k != "status"}); line("  after")
    if not r["ok"]: break
print("odo", body.obs["odometry"])
