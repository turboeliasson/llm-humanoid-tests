code = r'''
import numpy as np, math, json, os
from h2 import body, hand, kin
W = 0.20
TOE = 0.12
STATE = "mystep_state.json"
def load_k():
    try:
        return json.load(open(STATE))["k"]
    except Exception:
        return 0.05
def save_k(k):
    json.dump({"k": k}, open(STATE, "w"))
def feet():
    out = {}
    for sd in ["left", "right"]:
        q = kin.point(f"{sd}_sole"); R = kin.frame(f"{sd}_sole")
        out[sd] = (np.array(q[:2], float), math.atan2(R[1, 0], R[0, 0]))
    return out
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
def grip_ok(log):
    h = hand["right"]
    t = h.touch()
    if t["thumb"] < 0.5 and t["index"] < 0.5 and t["middle"] < 0.5:
        log.append(("DROPPED", t)); return False
    if t["thumb"] < 14:
        r = h.close_until_touch(["thumb", "index", "middle"], force=8.0)
        log.append(("regrip", t, {k: v["touch_N"] for k, v in r.items()}))
    return True
def stable(st):
    return st["upright"] and max(abs(e) for e in st["com_error_mm"]) < 25 and max(abs(t) for t in st["tilt_deg"]) < 3.0
def place(side, tgt, tyaw, log, carry=True, max_tries=3):
    k = load_k()
    for attempt in range(max_tries):
        f = feet()
        cur, cyaw = f[side]
        err0 = tgt - cur
        if np.linalg.norm(err0) < 0.025 and abs(wrap(tyaw - cyaw)) < 0.06 and attempt > 0:
            break
        hdg = np.array([math.cos(body.pelvis_yaw), math.sin(body.pelvis_yaw)])
        d = err0 - k * hdg
        n = np.linalg.norm(d)
        if n > 0.18:
            d = d * 0.18 / n
        dyaw = float(np.clip(wrap(tyaw - cyaw), -0.35, 0.35))
        r = body.step(side, dyaw=dyaw, world=[float(d[0]), float(d[1])])
        f2 = feet()
        m = f2[side][0] - cur
        c_act = float((m - d) @ hdg)
        k = float(np.clip(0.5 * k + 0.5 * c_act, -0.02, 0.10))
        save_k(k)
        res = tgt - f2[side][0]
        st = r["status"]
        log.append((side, "cmd", np.round(d, 3).tolist(), "moved", np.round(m, 3).tolist(), "resid", np.round(res, 3).tolist(),
                    "yawerr", round(wrap(tyaw - f2[side][1]), 3), "k", round(k, 3), "com", st["com_error_mm"], "tilt", st["tilt_deg"]))
        if not r["ok"] or not stable(st):
            body.settle()
            st = body.status()
            if not stable(st):
                log.append(("UNSTABLE", st)); return False
        if carry and not grip_ok(log):
            return False
        if np.linalg.norm(res) < 0.03:
            break
    return True
def stance(c, th, log, order=("left", "right"), carry=True):
    c = np.asarray(c, float)
    lv = np.array([-math.sin(th), math.cos(th)])
    for sd in order:
        tgt = c + (W / 2 if sd == "left" else -W / 2) * lv
        tyaw = th + (TOE if sd == "left" else -TOE)
        if not place(sd, tgt, tyaw, log, carry=carry):
            return False
        body.settle()
    return True
def report():
    f = feet()
    c = 0.5 * (f["left"][0] + f["right"][0])
    dv = f["left"][0] - f["right"][0]
    th = body.pelvis_yaw
    hd = np.array([math.cos(th), math.sin(th)]); lv = np.array([-math.sin(th), math.cos(th)])
    return {"center": np.round(c, 3).tolist(), "pelvis_yaw": round(th, 3), "width": round(float(dv @ lv), 3), "stagger": round(float(dv @ hd), 3),
            "yaws": [round(f["left"][1], 3), round(f["right"][1], 3)], "odom": body.obs["odometry"]}
'''
open("mystep.py", "w").write(code)
from h2 import body, hand, eyes, kin, robot
import numpy as np, math
import mystep
body.start()
print("before", mystep.report())
log = []
c = np.array([-0.15, 0.02])
th = body.pelvis_yaw
ok = True
targets = [0.30, 0.60, 0.90, 1.20, 1.45, math.pi/2]
for th in targets[:3]:
    ok = mystep.stance(c, th, log)
    for l in log: print(l)
    log.clear()
    print("after th", th, mystep.report(), "touch", hand["right"].touch())
    if not ok:
        print("STOP"); break
print("status", body.status())

