import numpy as np, time
from h2 import body, hand, eyes, kin, robot
t0 = time.time()
body.start(fresh=True)
body.wait(2.0)
eyes.look(pitch=0.75)
snap = eyes.snap()
c = eyes.find_cube(snap)
print("cube seen:", None if c is None else (c["center"].round(3), round(c["top_z"], 3), c["pixels"], c["extent_min"].round(3), c["extent_max"].round(3)))
h = hand["right"]
ctr = np.array([c["center"][0], c["center"][1], c["top_z"] - 0.018])
for z in (0.10, 0.06, 0.0):
    for yaw in (0.0, 0.5, -0.5):
        g, e = h.pinch_ik(ctr + [0, 0, z], yaw, 0.074)
        print("ik z", z, "yaw", yaw, "err mm", round(e * 1000, 1), {k.replace("right_", "").replace("_joint", ""): round(v, 2) for k, v in g.items()})
r = h.pick(ctr, yaw=0.0, width=0.05)
print("pick:", r)
print(body.status()["com_error_mm"], body.status()["upright"])
body.wait(3.0)
print("touch after hold", h.touch(), "robot time", body.obs["time"], "wall", round(time.time() - t0, 1))
robot.show(eyes.snap()["rgb"], "after")
