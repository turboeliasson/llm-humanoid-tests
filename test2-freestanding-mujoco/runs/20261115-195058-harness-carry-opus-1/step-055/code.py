import sys, os, json, math
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np
mod = sys.modules[type(body).__module__]
DT, smooth, yaw_R, SIDES, K = mod.DT, mod.smooth, mod.yaw_R, mod.SIDES, mod.kin
body.start()
hl = hand["left"]
def my_step(self, side, dx, dy, lift=0.04, swing_s=2.5):
    other = "right" if side == "left" else "left"
    self.shift(other)
    for _ in range(150):
        e = self.com_target - K.com()[:2]
        if np.linalg.norm(e) < 0.004 and np.linalg.norm(self.com_v) < 0.01: break
        self.tick()
    load = self.obs["foot"][side]["force_N"]
    if load > 0.25 * K.mass * 9.81:
        self.shift("both"); return {"ok": False, "why": "unload"}
    K.anchor, K.anchor_pos = other, self.feet[other][0].copy()
    self.swing = side
    p0, y0 = self.feet[side]
    yaw_keep = self.pelvis_yaw
    d = yaw_R(self.pelvis_yaw) @ np.array([dx, dy, 0.0])
    n = int(swing_s / DT)
    for i in range(1, n + 1):
        s = i / n
        z = lift * math.sin(math.pi * min(1.0, s / 0.85)) if s < 0.85 else 0.0
        a = smooth(min(1.0, s / 0.8))
        self.feet[side] = (np.array([p0[0] + a * d[0], p0[1] + a * d[1], max(z, 0.0)]), y0)
        self.tick()
        if s > 0.5 and self.obs["foot"][side]["force_N"] > 40: break
    self.swing = None
    for sd in SIDES:
        q, Rf = K.point(f"{sd}_sole"), K.frame(f"{sd}_sole")
        self.feet[sd] = (np.array([q[0], q[1], 0.0]), math.atan2(Rf[1, 0], Rf[0, 0]))
    K.anchor_pos = self.feet[other][0].copy()
    self.ik.qpos[:] = K.d.qpos
    p, _ = K.pelvis_pose()
    self.pelvis_des[:2] = p[:2]
    self.pelvis_yaw = yaw_keep
    print("landed feet", {k: (np.round(v[0], 3).tolist(), round(v[1], 3)) for k, v in self.feet.items()}, "foot", self.obs["foot"])
    return {"ok": True, "moved": np.round(self.feet[side][0][:2] - p0[:2], 3).tolist()}
t0 = body.obs["time"]
eyes.look(yaw=0.0, pitch=0.3)
r = my_step(body, "left", 0.0, 0.24)
print("step", r)
st = body.shift("left", duration=4.0)
body.settle()
st = body.status(); print("after shift left", st, "pelvis", kin.pelvis_pose()[0], "touch", hl.touch())
go = st["upright"] and max(abs(t) for t in st["tilt_deg"]) < 2.5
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
        json.dump({"bx": float(bx), "near": float(near), "far": float(yhi), "xlo": float(xlo), "xhi": float(xhi)}, open("bin.json", "w"))
        hc = np.array([bx, near + 0.12, 1.14])
        rr = body.reach("left", [{"point": "left_hand_c", "pos": hc.tolist(), "w": 1.0}], duration=3.0, with_waist=True)
        body.settle()
        st = body.status()
        cube_est = 0.5 * (kin.point("left_thumb_tip") + kin.point("left_index_tip"))
        print("reach", rr, "hand_c", kin.point("left_hand_c"), "pinch est", cube_est, "touch", hl.touch(), "status", st)
        inside = (xlo + 0.04 < cube_est[0] < xhi - 0.04) and (near + 0.045 < cube_est[1] < yhi - 0.045) and cube_est[2] > 0.95
        print("inside", inside)
        if inside and st["upright"]:
            hl.release(); body.wait(1.5); released = True
            print("released, touch", hl.touch())
            sn2 = eyes.snap(); c = eyes.find_cube(sn2)
            print("cube after release", c)
            robot.show(sn2["rgb"], "after_release")
            hcp = kin.point("left_hand_c")
            body.reach("left", [{"point": "left_hand_c", "pos": [hcp[0], hcp[1], hcp[2] + 0.06], "w": 1.0}], duration=1.5, with_waist=True)
        else:
            print("NOT releasing")
print("released", released, "t", round(body.obs["time"] - t0, 1))
print("final status", body.status())

