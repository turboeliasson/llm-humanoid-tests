from h2 import body, hand, eyes, kin, robot
import numpy as np, math, cv2
body.start()
s = eyes.snap()
c = eyes.find_cube(s)
print("cube", c)
rgb = s["rgb"].astype(int); P = s["points"]
mask = (rgb[..., 0] > 180) & (rgb[..., 1] > 80) & (rgb[..., 1] < 200) & (rgb[..., 2] < 80)
ok = mask & np.isfinite(P).all(-1)
pts = P[ok]
top = pts[np.abs(pts[:, 2] - c["top_z"]) < 0.004]
print("top pts", len(top))
rect = cv2.minAreaRect(top[:, :2].astype(np.float32))
print("rect", rect)
ang = math.radians(rect[2])
ang = (ang + math.pi/4) % (math.pi/2) - math.pi/4
print("cube yaw mod 90 (rad)", round(ang, 3))
np.save("cube_yaw.npy", np.array([ang, c["center"][0], c["center"][1], c["top_z"]]))
# IK checks for left pinch at corner with various yaws, using thumb/index tips approx
arm_l = ['left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint']

