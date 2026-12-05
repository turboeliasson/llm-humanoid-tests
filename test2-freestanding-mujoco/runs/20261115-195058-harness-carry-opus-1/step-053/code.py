import sys, os
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math, json
import mystep
body.start()
hl = hand["left"]
eyes.look(yaw=0.0, pitch=0.3)
print("before", mystep.report(), "touch", hl.touch())
r = body.step("left", dx=0.03, dy=0.25, dyaw=0.0, lift=0.04, swing_s=2.5)
print("step", {k: r[k] for k in r if k != "status"}, r["status"])
body.settle()
st = body.status(); print("after step", st, mystep.report(), "touch", hl.touch())
go = st["upright"] and max(abs(t) for t in st["tilt_deg"]) < 2
if go:
    s = body.shift("left")
    body.settle()
    st = body.status(); print("after shift", st, "pelvis kin", kin.pelvis_pose()[0])
    go = st["upright"] and max(abs(t) for t in st["tilt_deg"]) < 2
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
        json.dump({"bx": bx, "near": near, "far": yhi, "xlo": xlo, "xhi": xhi}, open("bin.json", "w"))
        robot.show(sn["rgb"], "bin_view")
        tgt_cube = np.array([bx, near + 0.09, 1.04])
        hc = tgt_cube + np.array([0.0, 0.03, 0.10])
        rr = body.reach("left", [{"point": "left_hand_c", "pos": hc.tolist(), "w": 1.0}], duration=3.0, with_waist=True)
        print("reach", rr, "hand_c", kin.point("left_hand_c"), "touch", hl.touch())
        body.settle()
        st = body.status(); print("status at reach", st)
        thumb = kin.point("left_thumb_tip"); idx = kin.point("left_index_tip")
        cube_est = 0.5 * (thumb + idx)
        print("pinch centre est", cube_est)
        inside = (xlo + 0.04 < cube_est[0] < xhi - 0.04) and (near + 0.045 < cube_est[1] < yhi - 0.045) and cube_est[2] > 0.95
        print("inside", inside)
        if inside and st["upright"]:
            hl.release(); body.wait(1.5)
            print("released, touch", hl.touch())
        else:
            print("NOT releasing")
print("final status", body.status())

