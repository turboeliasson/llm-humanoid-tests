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
print("bias", {k: np.round(v, 3).tolist() for k, v in bias.items()}, "ybias", ybias)
seq = [("right", 0.08), ("left", 0.0), ("right", 0.10), ("left", 0.0)]
try:
    for n, (side, ahead) in enumerate(seq):
        other = "right" if side == "left" else "left"
        x_des = body.feet[other][0][0] + ahead
        tgt, cmd, dyaw = ms.plan(side, x_des, bias)
        dyaw = float(np.clip(dyaw - ybias[side], -0.2, 0.2))
        before = ms.soles(); i0 = len(ms.LOG); ev0 = ms.GUARD["events"]
        r = ms.step(side, cmd, dyaw, hold=0.3)
        after = ms.soles()
        actual = ms.update_bias(bias, side, before, after, cmd)
        yact = after[side][2] - before[side][2]
        ybias[side] = float(np.clip(0.5 * ybias[side] + 0.5 * (yact - dyaw), -0.08, 0.08))
        seg = ms.LOG[i0:]
        m = ms.seg_metrics(seg, side)
        # oscillation in single support before swing and during swing
        ss = [x for x in seg if x["support"] == other]
        oy = [x["odo"]["yaw"] for x in ss]
        pk = "p" + side[0].upper()
        pre = [x for x in ss if not x["swing"]]
        pp = np.array([x[pk] for x in pre[-60:]]) if pre else np.zeros((1, 2))
        width = after["left"][1] - after["right"][1]
        print(f"step {n} {side}: cmd={np.round(cmd,3).tolist()} dyaw={dyaw:.3f} ok={r['ok']} touched={r.get('touched')} actual={np.round(actual,3).tolist()} "
              f"after={after} width={width:.3f} odo={body.obs['odometry']}")
        print(f"    roll={m['roll']} pitch={m['pitch']} single-support yaw p-p={max(oy)-min(oy):.3f} swing yaw p-p={m['swing_yaw_pp']} "
              f"free-foot jitter pre-swing(mm)={np.round((pp.max(0)-pp.min(0))*1000,1).tolist()} post-landing jitter={m['post_jitter_mm']} "
              f"post_load={m['post_load']} guard_events={ms.GUARD['events']-ev0} max_push={ms.GUARD['max_push']:.3f}")
        ms.save_log("steplog5.pkl"); ms.save_bias(bias); json.dump(ybias, open("ybias.json", "w"))
        yaw_err = max(abs(after["left"][2] - 0.124), abs(after["right"][2] + 0.124))
        if (not r["ok"]) or max(abs(np.array(m["roll"]))) > 4 or yaw_err > 0.15 or not (0.17 < width < 0.26):
            print("STOP", r["status"]); break
finally:
    ms.save_log("steplog5.pkl"); ms.save_bias(bias); json.dump(ybias, open("ybias.json", "w"))
body.settle()
print("final:", body.status(), body.obs["odometry"], ms.soles(), "t", round(body.obs["time"] - t0))

