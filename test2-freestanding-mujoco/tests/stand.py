import time, numpy as np
from h2 import body, hand, eyes, kin, robot
t0 = time.time()
body.start(fresh=True)
print("start", body.status())
for i in range(5):
    body.wait(1.0)
    s = body.status()
    print(i, "com_err", s["com_error_mm"], "share", s["left_load_share"], "tilt", s["tilt_deg"], "pelvis", s["pelvis"], "cop", s["foot"]["left"]["cop_xy_in_sole"])
print("wall per sim s", round((time.time() - t0) / 5, 2))
# raise the right arm forward
body.move({"right_shoulder_pitch_joint": -1.2, "right_elbow_joint": 0.3}, 2.0, settle=1.0)
s = body.status(); print("arm fwd", s["com_error_mm"], s["tilt_deg"], s["pelvis"], s["upright"])
body.move({"right_shoulder_pitch_joint": 0.35, "right_elbow_joint": 0.87}, 2.0, settle=1.0)
s = body.status(); print("arm back", s["com_error_mm"], s["tilt_deg"], s["pelvis"], s["upright"])
print("odo", body.obs["odometry"], "est pelvis", kin.pelvis_pose()[0].round(3))
