import sys, os
sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
import mystep
body.start()
eyes.look(yaw=0.0, pitch=0.3)
W = 0.21; k = 0.03; x_t = -0.02
t0 = body.obs["time"]
def ready():
    for _ in range(4):
        body.settle()
        st = body.status()
        if st["upright"] and max(abs(e) for e in st["com_error_mm"]) < 10 and max(abs(t) for t in st["tilt_deg"]) < 1.5:
            return True, st
        body.wait(1.0)
    return False, st
ok_all = True
for cyc in range(1, 6):
    od = body.obs["odometry"]
    if od["y"] >= 0.40: break
    f = mystep.feet(); cc = 0.5 * (f["left"][0] + f["right"][0])
    dlt = 0.11
    for sd in ["left", "right"]:
        rd, st = ready()
        if not rd:
            print("not ready", st); ok_all = False; break
        f = mystep.feet()
        tgt = np.array([x_t, cc[1] + dlt + (W/2 if sd == "left" else -W/2)])
        d = tgt - f[sd][0] - np.array([k, 0.0])
        tyaw = 0.12 if sd == "left" else -0.12
        dyaw = float(np.clip(tyaw - f[sd][1], -0.1, 0.1))
        r = body.step(sd, dyaw=dyaw, world=[float(d[0]), float(d[1])], lift=0.07)
        f2 = mystep.feet()
        st = r["status"]
        print(cyc, sd, "cmd", np.round(d, 3).tolist(), "moved", r.get("moved"), "ok", r["ok"], "com", st["com_error_mm"], "tilt", st["tilt_deg"])
        if not r["ok"] or not st["upright"]:
            ok_all = False; break
    if not ok_all: break
    print("cycle", cyc, mystep.report(), "t", round(body.obs["time"] - t0, 1))
body.settle()
print("ok_all", ok_all, "status", body.status())
print("odom", body.obs["odometry"], "pelvis kin", kin.pelvis_pose()[0])

