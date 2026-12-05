from h2 import body, hand, eyes, kin, robot
import numpy as np, pickle, math, json
body.start()
def soles():
    out = {}
    for sd in ("left", "right"):
        p = kin.point(f"{sd}_sole"); R = kin.frame(f"{sd}_sole")
        out[sd] = (round(float(p[0]),3), round(float(p[1]),3), round(math.atan2(R[1,0], R[0,0]),3))
    return out
print("start:", soles(), body.obs["odometry"], body.status()["upright"])
LOG = []
def logger(b):
    o = b.obs
    yl = kin.frame("left_sole"); yr = kin.frame("right_sole")
    LOG.append(dict(t=o["time"], swing=b.swing, support=b.support, roll=o["imu"]["roll"], pitch=o["imu"]["pitch"],
                    fl=o["foot"]["left"]["force_N"], fr=o["foot"]["right"]["force_N"],
                    yawL=math.atan2(yl[1,0], yl[0,0]), yawR=math.atan2(yr[1,0], yr[0,0]),
                    pL=kin.point("left_sole")[:2].copy(), pR=kin.point("right_sole")[:2].copy(),
                    odo=dict(o["odometry"])))
body.on_tick.append(logger)
NOM_Y = {"left": 0.104, "right": -0.104}
bias = {"right": np.array([0.03, 0.010]), "left": np.array([0.015, -0.008])}
# plan: left comes beside right (fix width/yaw), then right +0.10, then left beside
plan = [("left", 0.0), ("right", 0.10), ("left", 0.0)]
results = []
try:
    for side, ahead in plan:
        other = "right" if side == "left" else "left"
        p0, y0 = body.feet[side]
        po, yo = body.feet[other]
        desired = np.array([po[0] + ahead, NOM_Y[side]])
        delta = desired - p0[:2]
        cmd = delta - bias[side]
        dyaw = float(np.clip(-y0, -0.2, 0.2))
        before = soles(); i0 = len(LOG)
        r = body.step(side, dyaw=dyaw, world=cmd)
        after = soles()
        seg = LOG[i0:]
        actual = np.array(after[side][:2]) - np.array(before[side][:2])
        bias[side] = 0.5 * bias[side] + 0.5 * (actual - cmd)
        sw = [x for x in seg if x["swing"]]
        info = dict(side=side, cmd=np.round(cmd,3).tolist(), dyaw=round(dyaw,3), desired=np.round(desired,3).tolist(),
                    ok=r["ok"], moved=r.get("moved"), before=before, after=after,
                    roll_range=[round(math.degrees(min(x["roll"] for x in seg)),1), round(math.degrees(max(x["roll"] for x in seg)),1)],
                    pitch_range=[round(math.degrees(min(x["pitch"] for x in seg)),1), round(math.degrees(max(x["pitch"] for x in seg)),1)],
                    stance_yaw_change_during_swing=round((sw[-1]["yaw"+other[0].upper()] - sw[0]["yaw"+other[0].upper()]) if sw else 0, 3),
                    stance_pos_change_during_swing=(np.round((sw[-1]["p"+other[0].upper()] - sw[0]["p"+other[0].upper()])*1000,1).tolist() if sw else None),
                    odo=body.obs["odometry"])
        print(json.dumps(info))
        st = body.status()
        if not r["ok"] or not st["upright"] or abs(st["tilt_deg"][0]) > 3:
            print("ABORT", st); break
finally:
    with open("steplog2.pkl", "wb") as f:
        pickle.dump(LOG, f)
body.settle()
print("final:", body.status(), body.obs["odometry"])
print("bias:", {k: v.round(3).tolist() for k, v in bias.items()})
with open("bias.json", "w") as f:
    json.dump({k: v.tolist() for k, v in bias.items()}, f)

