from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
st = body.status(); print(st)
jp = body.obs["joint_pos"]
print({k: round(v,3) for k,v in jp.items() if ("waist" in k or "right_shoulder" in k or "right_elbow" in k or "right_wrist" in k or "head" in k)})
print({k: round(v,3) for k,v in jp.items() if "rh_right_pinky" in k or "rh_right_ring" in k})
print("targets:", {k: round(body.target[k],3) for k in body.target if "waist" in k})
print("palm", kin.point("right_palm"), "pinky tip", kin.point("right_pinky_tip"), "pelvis", kin.pelvis_pose()[0])
print("imu", body.obs["imu"])
eyes.look(yaw=0.0, pitch=0.75); body.wait(0.4)
s = eyes.snap(); robot.show(s["rgb"], "now")
print("cube:", eyes.find_cube(s))
eyes.look(yaw=-0.5, pitch=1.0); body.wait(0.4)
s = eyes.snap(); robot.show(s["rgb"], "right_side")
eyes.look(yaw=0.0, pitch=0.75)
print(body.status())
