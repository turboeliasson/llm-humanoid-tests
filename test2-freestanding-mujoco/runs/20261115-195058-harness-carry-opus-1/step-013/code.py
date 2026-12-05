from h2 import body, hand, eyes, kin, robot
import numpy as np, math, json
body.start()
W = 0.20
def feet():
    out = {}
    for sd in ["left","right"]:
        q = kin.point(f"{sd}_sole"); R = kin.frame(f"{sd}_sole")
        out[sd] = (np.array(q[:2]), math.atan2(R[1,0], R[0,0]))
    return out
def stance_to(c, th, order=("left","right")):
    for sd in order:
        f = feet()
        lv = np.array([-math.sin(th), math.cos(th)])
        tgt = c + (W/2 if sd=="left" else -W/2) * lv
        d = tgt - f[sd][0]
        dyaw = (th - f[sd][1] + math.pi) % (2*math.pi) - math.pi
        r = body.step(sd, dyaw=float(dyaw), world=[float(d[0]), float(d[1])])
        st = r["status"]
        print(sd, "d", np.round(d,3).tolist(), "dyaw", round(dyaw,3), "ok", r["ok"], "moved", r.get("moved"), "com_err", st["com_error_mm"], "tilt", st["tilt_deg"])
        if not r["ok"]:
            return False
        body.settle()
    f = feet()
    print("feet now", {k: (np.round(v[0],3).tolist(), round(v[1],3)) for k, v in f.items()})
    return True
f = feet()
c = 0.5*(f["left"][0] + f["right"][0])
th = body.pelvis_yaw
print("center", c, "th", th)
ok = stance_to(c, th)
body.wait(1.0)
print("status", body.status())
print("odom", body.obs["odometry"], "touch", hand["right"].touch())

