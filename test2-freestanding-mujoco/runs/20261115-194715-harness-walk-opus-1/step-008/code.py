from h2 import body, hand, eyes, kin, robot
import numpy as np, pickle, math
robot.reset()
body.start(fresh=True)
body.settle()
body.wait(1.0)
print("after reset:", body.status(), body.obs["odometry"])
LOG = []
def logger(b):
    o = b.obs
    com = kin.com()
    d = b.dbg or {}
    LOG.append(dict(t=o["time"], support=b.support, swing=b.swing, com=com[:2].copy(), comt=b.com_target.copy(),
                    comv=b.com_v.copy(), pstar=np.array(d.get("pstar", [np.nan, np.nan])),
                    fl=o["foot"]["left"]["force_N"], fr=o["foot"]["right"]["force_N"],
                    copl=o["foot"]["left"]["cop_xy_in_sole"], copr=o["foot"]["right"]["cop_xy_in_sole"],
                    roll=o["imu"]["roll"], pitch=o["imu"]["pitch"],
                    feetL=b.feet["left"][0].copy(), feetR=b.feet["right"][0].copy()))
body.on_tick.append(logger)
def summarize(seg, name):
    roll = np.degrees([r["roll"] for r in seg]); pitch = np.degrees([r["pitch"] for r in seg])
    err = np.array([r["comt"] - r["com"] for r in seg]) * 1000
    print(f"  {name}: n={len(seg)} roll[{roll.min():.1f},{roll.max():.1f}] pitch[{pitch.min():.1f},{pitch.max():.1f}] "
          f"comerr_x[{err[:,0].min():.0f},{err[:,0].max():.0f}] comerr_y[{err[:,1].min():.0f},{err[:,1].max():.0f}] mm "
          f"fl[{min(r['fl'] for r in seg):.0f},{max(r['fl'] for r in seg):.0f}] fr[{min(r['fr'] for r in seg):.0f},{max(r['fr'] for r in seg):.0f}]")
try:
    for side in ["right", "left"]:
        i0 = len(LOG)
        r = body.step(side, dx=0.05)
        seg = LOG[i0:]
        print(side, "step:", {k: v for k, v in r.items() if k != "status"}, "upright:", r["status"]["upright"])
        # split by phase
        for ph in ["pre", "swing", "post"]:
            if ph == "pre":
                s = [x for j, x in enumerate(seg) if x["swing"] is None and j < next((k for k, y in enumerate(seg) if y["swing"]), len(seg))]
            elif ph == "swing":
                s = [x for x in seg if x["swing"]]
            else:
                last = max([k for k, y in enumerate(seg) if y["swing"]], default=-1)
                s = seg[last + 1:]
            if s:
                summarize(s, ph)
        if not r["ok"]:
            break
finally:
    with open("steplog1.pkl", "wb") as f:
        pickle.dump(LOG, f)
print("final:", body.status(), body.obs["odometry"])
print("feet:", body.feet)

