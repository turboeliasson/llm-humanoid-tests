import time, sys
from h2 import body, kin, robot
body.start(fresh=True)
body.wait(2.0)
mode = open("/srv/ai/share/mode.txt").read().strip() if False else "side"
if mode == "fwd":
    r = body.walk(forward=1.0)
    print({k: v for k, v in r.items() if k != "status"}, r["status"]["pelvis"], r["status"]["tilt_deg"], r["status"]["upright"], "t", body.obs["time"])
else:
    for name, kw in (("side L", dict(dy=0.05)), ("side L follow", dict(dy=0.05)), ("turn L", dict(dyaw=0.15)), ("turn L follow", dict(dyaw=0.15))):
        side = "right" if "follow" in name else "left"
        r = body.step(side, **kw)
        s = r["status"]
        print(name, r["ok"], r.get("moved"), r.get("why"), "feetL", body.feet["left"][0].round(3).tolist()[:2], round(body.feet["left"][1],3), "feetR", body.feet["right"][0].round(3).tolist()[:2], round(body.feet["right"][1],3), "err", s["com_error_mm"], "tilt", s["tilt_deg"], "odo", body.obs["odometry"])
        if not r["ok"]: break
