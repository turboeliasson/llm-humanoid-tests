from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
h = hand["right"]
s = eyes.snap()
c = eyes.find_cube(s)
ctr = np.array(c["center"]).copy(); ctr[2] = c["top_z"] - 0.018
r = h.pick(ctr, yaw=0.0, width=0.05, lift=0.12)
print("pick", r)
body.settle()
if r["ok"]:
    print(h.pinch_at([0.30, -0.21, 1.15], 0.0, 0.05, 1.5))
    print(h.pinch_at([0.22, -0.22, 1.12], 0.0, 0.05, 1.5))
    body.settle()
    print("close", h.close_until_touch(["thumb","index","middle"], force=8.0))
    body.wait(0.5)
    print("touch", h.touch())
    eyes.look(yaw=0.0, pitch=0.3)
    w = body.walk(forward=-0.2)
    print("back", {k: w[k] for k in w if k != "status"})
    body.settle()
    print("touch", h.touch())
    print("status", body.status())
    for sd in ["left","right"]:
        q = kin.point(f"{sd}_sole"); R = kin.frame(f"{sd}_sole")
        print(sd, np.round(q,3), round(math.atan2(R[1,0],R[0,0]),3))
    print("pelvis_yaw", body.pelvis_yaw, "odom", body.obs["odometry"])

