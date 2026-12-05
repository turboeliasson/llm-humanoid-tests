from h2 import body, hand, eyes, kin, robot
import numpy as np, pickle, math, json
body.start()
t_start = body.obs["time"]
def soles():
    out = {}
    for sd in ("left", "right"):
        p = kin.point(f"{sd}_sole"); R = kin.frame(f"{sd}_sole")
        out[sd] = (round(float(p[0]),3), round(float(p[1]),3), round(math.atan2(R[1,0], R[0,0]),3))
    return out
LOG = []
def logger(b):
    o = b.obs
    LOG.append((o["time"], o["imu"]["roll"], o["imu"]["pitch"], o["foot"]["left"]["force_N"], o["foot"]["right"]["force_N"]))
body.on_tick.append(logger)
NOM_Y = {"left": 0.104, "right": -0.104}
bias = {k: np.array(v) for k, v in json.load(open("bias.json")).items()}
GOAL_ODO_X = 0.0
o = body.obs["odometry"]
fm = 0.5 * (body.feet["left"][0][:2] + body.feet["right"][0][:2])
offset = fm[0] - o["x"]          # feet-midpoint (kin) minus pelvis odometry x
X_FEET_FINAL = GOAL_ODO_X + offset
print("start odo", o, "feet", soles(), "offset", round(offset, 3), "final feet x", round(X_FEET_FINAL, 3))
seq = ["right", "left"] * 8
aborted = False
try:
    for n, side in enumerate(seq):
        if body.obs["time"] - t_start > 240:
            print("time limit"); break
        other = "right" if side == "left" else "left"
        p0, y0 = body.feet[side]
        po, yo = body.feet[other]
        if side == "right":
            # lead step: up to 10 cm ahead of the left foot, but not past the final feet line
            x_des = min(po[0] + 0.10, X_FEET_FINAL)
            x_des = min(x_des, p0[0] + 0.12)
        else:
            x_des = po[0]      # trail foot comes beside the lead foot
        desired = np.array([x_des, NOM_Y[side]])
        delta = desired - p0[:2]
        if np.linalg.norm(delta) < 0.015 and abs(y0) < 0.05:
            print(f"step {n} {side}: already in place, skip"); continue
        cmd = delta - bias[side]
        cmd[0] = float(np.clip(cmd[0], -0.05, 0.12)); cmd[1] = float(np.clip(cmd[1], -0.04, 0.04))
        dyaw = float(np.clip(-y0, -0.2, 0.2))
        before = soles(); i0 = len(LOG)
        r = body.step(side, dyaw=dyaw, world=cmd)
        after = soles()
        actual = np.array(after[side][:2]) - np.array(before[side][:2])
        bias[side] = np.clip(0.5 * bias[side] + 0.5 * (actual - cmd), [-0.01, -0.025], [0.07, 0.025])
        seg = np.array(LOG[i0:])
        rr = np.degrees([seg[:,1].min(), seg[:,1].max()]); pr = np.degrees([seg[:,2].min(), seg[:,2].max()])
        st = body.status()
        print(f"step {n} {side}: des={np.round(desired,3).tolist()} cmd={np.round(cmd,3).tolist()} dyaw={dyaw:.3f} ok={r['ok']} "
              f"moved={r.get('moved')} after={after} roll=[{rr[0]:.1f},{rr[1]:.1f}] pitch=[{pr[0]:.1f},{pr[1]:.1f}] "
              f"odo={body.obs['odometry']} comerr={st['com_error_mm']} t={body.obs['time']-t_start:.0f}s")
        if not r["ok"] or not st["upright"] or max(abs(rr)) > 4 or max(abs(pr)) > 5:
            print("ABORT", st); aborted = True; break
        if side == "left" and body.obs["odometry"]["x"] > GOAL_ODO_X - 0.04 and abs(after["left"][0] - after["right"][0]) < 0.03:
            print("reached goal region"); break
finally:
    with open("bias.json", "w") as f:
        json.dump({k: v.tolist() for k, v in bias.items()}, f)
body.settle()
print("final:", body.status(), body.obs["odometry"], soles())

