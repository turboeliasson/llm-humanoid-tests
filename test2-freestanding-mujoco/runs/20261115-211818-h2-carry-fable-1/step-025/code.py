from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
body.settle()
print(body.status())
def blue(sn):
    rgb = np.asarray(sn["rgb"]).astype(int); P = np.asarray(sn["points"])
    m = (rgb[...,2] > 150) & (rgb[...,0] < 90) & (rgb[...,1] < 170) & (rgb[...,2] > rgb[...,1] + 40)
    if m.sum() < 50: return None
    pts = P[m]; pts = pts[np.isfinite(pts).all(axis=1)]
    return {"px": int(m.sum()), "min": np.round(pts.min(0), 3), "max": np.round(pts.max(0), 3), "median": np.round(np.median(pts, 0), 3),
            "p5": np.round(np.percentile(pts, 5, axis=0), 3), "p95": np.round(np.percentile(pts, 95, axis=0), 3)}
views = [(-1.2, 0.45), (-0.6, 0.45), (-1.2, 0.2)]
for i, (y, p) in enumerate(views):
    eyes.look(yaw=y, pitch=p); body.wait(0.6)
    sn = eyes.snap(); robot.show(sn["rgb"], "view_yaw%.1f_pitch%.2f" % (y, p))
    print("view", y, p, "head joints", round(body.obs["joint_pos"]["head_yaw_joint"], 2), round(body.obs["joint_pos"]["head_pitch_joint"], 2))
    print("  blue:", blue(sn)); print("  cube:", eyes.find_cube(sn))
eyes.look(yaw=0.0, pitch=0.3)
