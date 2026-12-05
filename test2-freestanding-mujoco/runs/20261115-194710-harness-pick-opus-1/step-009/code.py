from h2 import body, hand, kin
import numpy as np
body.start()
h = hand["right"]
body.wait(0.5)
t = h.touch(); st = body.status()
print("touch:", t, "| feet N:", st["foot"]["left"]["force_N"]+st["foot"]["right"]["force_N"], "| upright:", st["upright"])
print("pad z:", [round(float(kin.point(f"right_{f}_tip")[2]),3) for f in ["thumb","index","middle"]])
if t["thumb"] > 0.2 and (t["index"] > 0.2 or t["middle"] > 0.2) and st["upright"]:
    print("TASK_COMPLETE")

