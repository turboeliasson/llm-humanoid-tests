import numpy as np, time
from h2 import body, hand, eyes, kin, robot
t0 = time.time()
body.start(fresh=True)
print("status", body.status()["tilt_deg"], body.status()["odometry"])
eyes.look(pitch=0.75)
snap = eyes.snap()
c = eyes.find_cube(snap)
print("cube seen:", None if c is None else (c["center"].round(3), round(c["top_z"], 3), c["pixels"]))
h = hand["right"]
ctr = np.array([c["center"][0], c["center"][1], c["top_z"] - 0.024])
for yaw in (0.0, 0.4, -0.4):
    g, e = h.grasp_ik(ctr, yaw, 0.074, h.LAT)
    print("ik yaw", yaw, "err mm", round(e * 1000, 1), {k.replace("right_", "").replace("_joint", ""): round(v, 2) for k, v in g.items()})
r = h.pick(ctr, yaw=0.0, width=0.05, surface_z=c["top_z"] - 0.05)
print("pick:", r)
body.wait(3.0)
print("touch after hold", h.touch(), "jev log", body.jev_log[-6:], "robot time", body.obs["time"], "wall", round(time.time() - t0, 1))
robot.show(eyes.snap()["rgb"], "after")
