from h2 import body, hand, eyes, kin, robot
import numpy as np, math
robot.reset()
body.start(fresh=True)
body.settle()
body.wait(1.0)
st = body.status()
print("status:", st, body.obs["odometry"])
jp = body.obs["joint_pos"]
for sd in ("left", "right"):
    print(sd, {j: round(jp[f"{sd}_{j}_joint"], 3) for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")})
    print("  knee limits", kin.limits(f"{sd}_knee_joint"), "hip_pitch limits", kin.limits(f"{sd}_hip_pitch_joint"), "ankle_pitch limits", kin.limits(f"{sd}_ankle_pitch_joint"))
print("waist:", {w: round(jp[w], 3) for w in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")})
print("arms:", {k: round(v, 3) for k, v in jp.items() if "shoulder" in k or "elbow" in k})
# leg geometry from the model: hip joint anchor to ankle anchor
d = kin.d
for sd in ("left", "right"):
    hip = d.xanchor[kin.jid[f"{sd}_hip_pitch_joint"]]; knee = d.xanchor[kin.jid[f"{sd}_knee_joint"]]; ank = d.xanchor[kin.jid[f"{sd}_ankle_pitch_joint"]]
    print(sd, "hip z", round(hip[2], 3), "knee z", round(knee[2], 3), "ankle z", round(ank[2], 3),
          "thigh", round(np.linalg.norm(knee - hip), 3), "shank", round(np.linalg.norm(ank - knee), 3), "hip-ankle", round(np.linalg.norm(ank - hip), 3))
print("set_height doc:", body.set_height.__doc__)
print("feet:", body.feet)

