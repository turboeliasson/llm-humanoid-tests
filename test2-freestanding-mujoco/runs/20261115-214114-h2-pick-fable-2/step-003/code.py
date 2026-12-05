from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
eyes.look(pitch=0.75); body.wait(0.3)
c = eyes.find_cube()
print("cube", c)
h = hand["right"]
r = h.pick(c["center"], yaw=0.0, width=0.05, lift=0.15, surface_z=1.00)
print("pick", r)
print(body.status())
if r.get("ok"):
    t0 = body.obs["time"]
    for i in range(6):
        body.wait(0.5)
        print(round(body.obs["time"]-t0,2), h.touch(), kin.point("right_hand_c"), body.status()["tilt_deg"])
s = eyes.snap()
robot.show(s["rgb"], "after_pick")
print("cube now", eyes.find_cube(s))

