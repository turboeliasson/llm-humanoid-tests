import numpy as np
from h2 import body, kin, robot
body.start(fresh=True)
body.wait(2.0)
for i in range(11):
    for side in ("right", "left"):
        r = body.step(side, 0.10)
        s = r["status"]
        print(i, side, r["ok"], "moved", r.get("moved"), "feetL", body.feet["left"][0].round(3).tolist()[:2], round(body.feet["left"][1],3), "feetR", body.feet["right"][0].round(3).tolist()[:2], round(body.feet["right"][1],3),
              "err", s["com_error_mm"], "tilt", s["tilt_deg"], "odo", body.obs["odometry"]["x"], body.obs["odometry"]["y"], body.obs["odometry"]["yaw"], "t", body.obs["time"])
        if not r["ok"]: raise SystemExit
