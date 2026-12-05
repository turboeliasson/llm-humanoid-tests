from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
s = eyes.snap()
rgb = s["rgb"].astype(int); P = s["points"]
mask = (rgb[..., 2] > 150) & (rgb[..., 0] < 90) & (rgb[..., 1] < 160)
ok = mask & np.isfinite(P).all(-1)
pts = P[ok]
for lo, hi in [(0.78, 0.82), (0.82, 0.88), (0.88, 0.92), (0.92, 2.0)]:
    q = pts[(pts[:, 2] >= lo) & (pts[:, 2] < hi)]
    if len(q):
        print(f"z[{lo},{hi}) n={len(q)} x[{q[:,0].min():.3f},{q[:,0].max():.3f}] y[{q[:,1].min():.3f},{q[:,1].max():.3f}] y pcts {np.round(np.percentile(q[:,1],[2,50,98]),3)} x pcts {np.round(np.percentile(q[:,0],[2,50,98]),3)}")
ys, xs = np.nonzero(mask)
print("pixel bbox", xs.min(), xs.max(), ys.min(), ys.max())
print("cam pose", kin.camera_pose()[0], "odom", body.obs["odometry"])
robot.show(s["rgb"], "bin2")

