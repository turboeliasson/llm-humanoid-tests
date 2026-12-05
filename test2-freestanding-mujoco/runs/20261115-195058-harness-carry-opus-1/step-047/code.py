from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
eyes.look(yaw=0.0, pitch=0.3)
od0 = body.obs["odometry"]; print("odom start", od0)
t0 = body.obs["time"]
w = body.walk(left=0.80 - od0["y"], max_steps=18)
print("walk", {k: w[k] for k in w if k != "status"})
body.settle()
print("t", round(body.obs["time"] - t0, 1))
print("status", body.status())
print("odom", body.obs["odometry"], "pelvis kin", kin.pelvis_pose()[0])
for sd in ["left", "right"]:
    q = kin.point(f"{sd}_sole"); R = kin.frame(f"{sd}_sole")
    print(sd, np.round(q, 3), round(math.atan2(R[1, 0], R[0, 0]), 3))

