from h2 import body, kin, robot
import numpy as np, math, json, sys
sys.path.insert(0, ".")
import mystep as ms
body.start()
ms.tune(40.0)
ms.install_logger()
t0 = body.obs["time"]
bias = ms.load_bias()
try:
    ybias = json.load(open("ybias.json"))
except Exception:
    ybias = {"right": 0.04, "left": 0.0}
GOAL_X = 0.0
print("start", ms.soles(), body.obs["odometry"], "bias", {k: np.round(v, 3).tolist() for k, v in bias.items()}, "ybias", ybias)
seq = ["right", "left"] * 6
done = False
try:
    for n, side in enumerate(seq):
        if body.obs["time"] - t0 > 220:
            print("time cap"); break
        other = "right" if side == "left" else "left"
        o = body.obs["odometry"]
        mid = 0.5 * (body.feet["left"][0][0] + body.feet["right"][0][0])
        x_final = GOAL_X + (mid - o["x"])          # final feet line in the kin frame
        if side == "right":
            x_des = min(body.feet["left"][0][0] + 0.10, x_final)
        else:
            x_des = body.feet["right"][0][0]
        tgt, cmd, dyaw = ms.plan(side, x_des, bias)
        dyaw = float(np.clip(dyaw - ybias[side], -0.2, 0.2))
        p0 = body.feet[side][0]
        if side == "right" and x_des - p0[0] < 0.015 and abs(tgt[1] - p0[1]) < 0.015:
            print(f"step {n} right: no need to move (x_des {x_des:.3f}, foot {p0[0]:.3f})")
            continue
        before = ms.soles(); i0 = len(ms.LOG)
        r = ms.step(side, cmd, dyaw)
        after = ms.soles()
        actual = ms.update_bias(bias, side, before, after, cmd)
        yact = after[side][2] - before[side][2]
        ybias[side] = float(np.clip(0.5 * ybias[side] + 0.5 * (yact - dyaw), -0.08, 0.08))
        m = ms.seg_metrics(ms.LOG[i0:], side)
        width = after["left"][1] - after["right"][1]
        print(f"step {n} {side}: x_final={x_final:.3f} tgt={np.round(tgt,3).tolist()} cmd={np.round(cmd,3).tolist()} dyaw={dyaw:.3f} ok={r['ok']} "
              f"actual={np.round(actual,3).tolist()} after={after} width={width:.3f} odo={body.obs['odometry']} t={body.obs['time']-t0:.0f}s")
        print("    metrics:", {k: m[k] for k in ('roll', 'pitch', 'swing_yaw_pp', 'stance_yaw_change', 'post_jitter_mm')}, "comerr", r["status"]["com_error_mm"])
        ms.save_log("steplog4.pkl"); ms.save_bias(bias); json.dump(ybias, open("ybias.json", "w"))
        yaw_err = max(abs(after["left"][2] - 0.124), abs(after["right"][2] + 0.124))
        if (not r["ok"]) or max(abs(np.array(m["roll"]))) > 4 or max(abs(np.array(m["pitch"]))) > 5 or yaw_err > 0.15 or not (0.17 < width < 0.26):
            print("STOP: criteria", r["status"]); break
        if side == "left" and body.obs["odometry"]["x"] > GOAL_X - 0.04 and abs(after["left"][0] - after["right"][0]) < 0.04:
            print("GOAL REGION REACHED"); done = True; break
finally:
    ms.save_log("steplog4.pkl"); ms.save_bias(bias); json.dump(ybias, open("ybias.json", "w"))
body.settle()
print("final:", body.status(), body.obs["odometry"], ms.soles())

