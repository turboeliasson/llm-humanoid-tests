import sys, os; sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot, jev
import h2
import numpy as np
import nav
body.start()
side = "right"; h = hand[side]
FING = ["thumb", "index", "middle", "ring", "pinky"]
width, squeeze, clearance, yaw, surface_z = 0.05, 0.014, 0.018, 0.0, 1.0003
eyes.look_at([0.40, -0.17, 1.03]); body.wait(0.3)
cb = eyes.find_cube(); print("cube", cb)
c = np.array([float(cb["center"][0]), float(cb["center"][1]), float(cb["top_z"]) - 0.024])
open_w = width + 2 * clearance
raised = 0.0
for _ in range(3):
    goal, err = h.grasp_ik(c, yaw, open_w, h.LAT)
    low = min(h.lowest_point({**goal, **h.grasp_shape(open_w)}),
              h.lowest_point({**goal, **h.grasp_shape(max(width - 2 * squeeze, 0.004))}))
    need = surface_z + 0.008 - low
    if need <= 0.0005: break
    c = c + [0, 0, need]; raised += need
print("grasp centre", np.round(c, 4), "raised mm", round(raised*1000, 1), "ik err", err, "pose", np.round(nav.pose(), 3))
body.stay_here(True)
result = {"ok": False}
try:
    body.watch("reach", "the open hand is above the object and comes slowly down around it; no fingertip presses on anything yet")
    r = h.reach(c + [0, 0, 0.10], yaw, open_w, 1.2); print("hover", r)
    hold = body.hold[side]
    base = dict(body.obs["touch"][side])
    z, t0, touched, maxerr, log = 0.10, body.obs["time"], False, 0.0, []
    while z > 0 and body.obs["time"] < t0 + 14.0:
        e = hold.get("err", 1.0)
        if e < 0.004 and body.speed < 0.09:
            z -= 0.00125
        elif e > 0.012 and z < 0.06:
            z = min(0.10, z + 0.004)
        hold["center"] = c + [0, 0, max(z, 0.0)]
        body.tick()
        maxerr = max(maxerr, hold.get("err", 0.0)); log.append((round(z,3), round(hold.get("err",0)*1000,1), round(body.speed,3)))
        if z < 0.06 and any(v > base[f] + 0.6 for f, v in body.obs["touch"][side].items()):
            touched = True; break
    body.unwatch()
    print("descent: z_left", round(z, 4), "touched", touched, "max err mm", round(maxerr*1000, 1), "t", round(body.obs["time"]-t0, 1), "pose", np.round(nav.pose(), 3))
    print("log sample", log[::40])
    if z > 0.002 and not touched:
        h.reach(c + [0, 0, 0.14], yaw, 0.09, 1.2)
        result = {"ok": False, "stage": "descend"}
    else:
        if touched:
            c = hold["center"].copy() + [0, 0, 0.004]
            h.reach(c, yaw, open_w, 0.3)
        h.reach(c, yaw, width + 0.002, 0.5)
        print("touch at size", h.touch())
        tight = {n: v for n, v in h.grasp_shape(max(width - 2 * squeeze, 0.004)).items() if any(f in n for f in ("thumb", "index", "middle"))}
        body.move(tight, 0.5, settle=0.2)
        h.close_until_touch(("ring", "pinky"), joints=("MCP_FE", "PIP", "DIP"), rate=0.8, force=0.3, squeeze=0.06, max_s=1.2)
        tc = h.touch(); print("touch closed", tc)
        w_close = max(width - 2 * squeeze, 0.004)
        if tc["thumb"] > 0.2 and sum(v > 0.2 for v in tc.values()) >= 2:
            body.holding[side] = {"force_N": round(sum(tc.values()), 1), "w": w_close, "w0": w_close + 0.004, "w_min": max(w_close - 0.02, 0.004)}
            body.watch("lift", "the hand lifts the object straight up; the thumb and the fingers keep feeling it")
            h.reach(c + [0, 0, 0.12], yaw, width, 1.6, fingers=False)
            body.unwatch(); body.wait(0.4)
            t = h.touch(); touching = [f for f in FING if t[f] > 0.2]
            ok = t["thumb"] > 0.2 and len(touching) >= 2
            if not ok: body.holding.pop(side, None)
            result = {"ok": bool(ok), "touching": touching, "touch_N": t}
        else:
            h.reach(c + [0, 0, 0.14], yaw, 0.09, 1.5, spread=1.0)
            result = {"ok": False, "stage": "close", "touch": tc}
except h2.Stopped as s:
    result = {"ok": False, "stopped_by": "jev", "p": s.p, "facts": s.facts}
print("RESULT", result)
if result.get("ok"):
    r = h.carry(); print("carry", {k: v for k, v in r.items()})
print(body.status())
eyes.look(pitch=0.75); body.wait(0.3)
s = eyes.snap(); robot.show(s["rgb"], "after_grasp")
print("cube on table?", eyes.find_cube(s))

