from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
h = hand["left"]
s = eyes.snap()
c = eyes.find_cube(s)
print("cube", c)
ctr = np.array(c["center"]).copy(); ctr[2] = c["top_z"] - 0.018
r = h.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
print("pick", r)
body.settle()
if r["ok"]:
    print("carry1", h.pinch_at([0.32, 0.12, 1.15], 0.0, 0.05, 1.5))
    print("carry2", h.pinch_at([0.20, 0.24, 1.12], 0.0, 0.05, 1.5))
    body.settle()
    print("close", h.close_until_touch(["thumb", "index", "middle"], force=8.0))
    body.wait(0.5)
    print("touch", h.touch())
    eyes.look_at(kin.point("left_hand_c"))
    body.wait(0.8)
    s = eyes.snap()
    print("cube in hand", eyes.find_cube(s))
    robot.show(s["rgb"], "left_carry")
print("status", body.status())

