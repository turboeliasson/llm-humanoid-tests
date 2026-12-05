from h2 import body, hand, eyes, kin, robot
import numpy as np, json
body.start()
h = hand["right"]
center = np.array([0.3985, -0.1718, 1.0503-0.018])
r = h.pick(center, yaw=0.0, width=0.05, lift=0.15)
print("pick:", r)
log = []
if r.get("ok"):
    t_start = body.obs["time"]
    for i in range(7):
        body.wait(0.5)
        st = body.status()
        t = h.touch()
        pads = {f: np.round(kin.point(f"right_{f}_tip"),3).tolist() for f in ["thumb","index","middle"]}
        log.append({"t": round(body.obs["time"]-t_start,2), "touch": t, "pads": pads,
                    "feet_N": [st["foot"]["left"]["force_N"], st["foot"]["right"]["force_N"]],
                    "upright": st["upright"], "tilt": st["tilt_deg"], "com_err": st["com_error_mm"]})
    for e in log: print(e)
    json.dump(log, open("hold_log.json","w"))
else:
    print("status:", body.status())
    print("touch:", h.touch())
    for f in ["thumb","index","middle"]:
        print(f, np.round(kin.point(f"right_{f}_tip"),3))

