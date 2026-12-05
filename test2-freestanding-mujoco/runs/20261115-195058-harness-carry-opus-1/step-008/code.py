from h2 import body, hand, eyes, kin, robot
from jev import jev
import numpy as np
body.start()
h = hand["right"]
eyes.look(yaw=0.0, pitch=0.3)
w = body.walk(forward=-0.2)
print("back", {k: w[k] for k in w if k != "status"})
body.settle(); body.wait(1.0)
st = body.status(); print("status", st)
print("odom", body.obs["odometry"], "touch", h.touch())
for i in range(2):
    st = body.status()
    if (not st["upright"]) or max(abs(e) for e in st["com_error_mm"]) > 15 or max(abs(t) for t in st["tilt_deg"]) > 2.5:
        print("unstable, stop"); break
    w = body.walk(turn=0.3)
    print("turn", i, {k: w[k] for k in w if k != "status"})
    body.settle(); body.wait(1.5)
    print("status", body.status())
    print("odom", body.obs["odometry"], "touch", h.touch())
    if not w["ok"]: break

