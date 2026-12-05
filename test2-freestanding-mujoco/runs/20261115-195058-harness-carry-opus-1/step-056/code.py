import sys, os, json, math
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np
body.start()
hl = hand["left"]
body.settle(max_s=6.0)
st = body.status(); print("after settle", st, "touch", hl.touch())
go = st["upright"] and max(abs(t) for t in st["tilt_deg"]) < 3
released = False
if go:
    eyes.look(yaw=1.2, pitch=0.7); body.wait(0.8)
    sn = eyes.snap()
    rgb = sn["rgb"].astype(int); P = sn["points"]
    m = (rgb[..., 2] > 150) & (rgb[..., 0] < 90) & (rgb[..., 1] < 160) & np.isfinite(P).all(-1)
    pts = P[m]; rim = pts[(pts[:, 2] > 0.88) & (pts[:, 2] < 0.92)]
    print("rim n", len(rim))
    if len(rim) > 50:
        xlo, xhi = np.percentile(rim[:, 0], [1, 99]); ylo, yhi = np.percentile(rim[:, 1], [1, 99])
        print("rim x", round(xlo, 3), round(xhi, 3), "y", round(ylo, 3), round(yhi, 3))
        bx = 0.5 * (xlo + xhi); near = yhi - 0.40
        hc = np.array([bx, near + 0.12, 1.14])
        rr = body.reach("left", [{"point": "left_hand_c", "pos": hc.tolist(), "w": 1.0}], duration=3.0, with_waist=True)
        body.settle()
        st = body.status()
        cube_est = 0.5 * (kin.point("left_thumb_tip") + kin.point("left_index_tip"))
        print("reach", rr, "pinch est", cube_est, "touch", hl.touch(), "status", st)
        inside = (xlo + 0.04 < cube_est[0] < xhi - 0.04) and (near + 0.045 < cube_est[1] < yhi - 0.045) and cube_est[2] > 0.95
        print("inside", inside)
        if inside and st["upright"]:
            hl.release(); body.wait(1.5); released = True
            sn2 = eyes.snap(); c = eyes.find_cube(sn2)
            print("cube after release", c)
            robot.show(sn2["rgb"], "after_release")
print("released", released)
print("final status", body.status())

