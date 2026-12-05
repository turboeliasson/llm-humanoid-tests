from h2 import body, kin, robot
import numpy as np, math, json, sys
sys.path.insert(0, ".")
import mystep as ms
body.start()
ms.tune2(100.0, 80.0)
ms.install_logger(); ms.install_guard()
t0 = body.obs["time"]
bias = ms.load_bias()
ybias = json.load(open("ybias.json"))
GOAL_X = 0.0
print("start", ms.soles(), body.obs["odometry"], "bias", {k: np.round(v, 3).tolist() for k, v in bias.items()}, "ybias", ybias)
seq = ["right", "left"] * 6
try:
    for n, side in enumerate(seq):
        if body.obs["time"] - t0 > 230:
            print("time cap"); break
        other = "right" if side == "left" else "left"
        o = body.obs["odometry"]
        mid = 0.5 * (body.feet["left"][0][0] + body.feet["right"][0][0])
        x_final = GOAL_X + (mid - o["x"])
        x_des = min(body.feet["left"][0][0] + 0.10, x_final) if side == "right" else body.feet["right"][0][0]
        tgt, cmd, dyaw = ms.plan(side, x_des, bias)
        dyaw = float(np.clip(dyaw - ybias[side], -0.2, 0.2))
        p0 = body.feet[side][0]
        if side == "right" and x_des - p0[0] < 0.015 and abs(tgt[1] - p0[1]) < 0.015:
            print(f"step {n} right: already there"); continue
        before = ms.soles(); i0 = len(ms.LOG); ev0 = ms.GUARD["events"]
        r = ms.step(side, cmd, dyaw, hold=0.3)
        after = ms.soles()
        actual = ms.update_bias(bias, side, before, after, cmd)
        yact = after[side][2] - before[side][2]
        ybias[side] = float(np.clip(0.5 * ybias[side] + 0.5 * (yact - dyaw), -0.08, 0.08))
        m = ms.seg_metrics(ms.LOG[i0:], side)
        width = after["left"][1] - after["right"][1]
        print(f"step {n} {side}: x_final={x_final:.3f} cmd={np.round(cmd,3).tolist()} dyaw={dyaw:.3f} ok={r['ok']} actual={np.round(actual,3).tolist()} "
              f"after={after} width={width:.3f} odo={body.obs['odometry']} roll={m['roll']} pitch={m['pitch']} yawpp={m['swing_yaw_pp']} "
              f"guard={ms.GUARD['events']-ev0} t={body.obs['time']-t0:.0f}s")
        ms.save_log("steplog6.pkl"); ms.save_bias(bias); json.dump(ybias, open("ybias.json", "w"))
        yaw_err = max(abs(after["left"][2] - 0.124), abs(after["right"][2] + 0.124))
        if (not r["ok"]) or max(abs(np.array(m["roll"]))) > 4 or yaw_err > 0.15 or not (0.17 < width < 0.26):
            print("STOP", r["status"]); break
        if side == "left" and body.obs["odometry"]["x"] > GOAL_X - 0.04 and abs(after["left"][0] - after["right"][0]) < 0.04:
            print("GOAL REGION REACHED"); break
finally:
    ms.save_log("steplog6.pkl"); ms.save_bias(bias); json.dump(ybias, open("ybias.json", "w"))
body.settle()
print("final:", body.status(), body.obs["odometry"], ms.soles(), "t", round(body.obs["time"] - t0))

