from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
print("odom", body.obs["odometry"], "pelvis kin", kin.pelvis_pose()[0])
eyes.look(yaw=1.0, pitch=0.6)
body.wait(0.8)
s = eyes.snap()
rgb = s["rgb"].astype(int); P = s["points"]
mask = (rgb[..., 2] > 150) & (rgb[..., 0] < 90) & (rgb[..., 1] < 160)
print("blue px", int(mask.sum()))
pts = P[mask]
pts = pts[np.isfinite(pts).all(1)]
print("blue min", np.round(pts.min(0), 3), "max", np.round(pts.max(0), 3), "mean", np.round(pts.mean(0), 3))
rim = pts[pts[:, 2] > 0.88]
print("rim pts", len(rim), "min", np.round(rim.min(0), 3) if len(rim) else None, "max", np.round(rim.max(0), 3) if len(rim) else None)
fc = eyes.find_color((0, 0, 150), (90, 160, 255))
print("find_color", {k: (np.round(v, 3) if isinstance(v, np.ndarray) else v) for k, v in fc.items()} if isinstance(fc, dict) else fc)
print("cam", kin.camera_pose()[0])
robot.show(s["rgb"], "bin")

