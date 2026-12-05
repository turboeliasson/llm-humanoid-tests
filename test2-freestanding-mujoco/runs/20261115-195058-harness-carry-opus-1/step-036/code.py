from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
hr = hand["right"]; hl = hand["left"]
s = eyes.snap()
c = eyes.find_cube(s)
ctr = np.array(c["center"]).copy(); ctr[2] = c["top_z"] - 0.018
r = hr.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
print("pick R", r)
body.settle()
if r["ok"]:
    print("carry", hr.pinch_at([0.40, 0.0, 1.13], 0.0, 0.05, 2.0), hr.touch())
    print("lower", hr.pinch_at([0.40, 0.0, 1.036], 0.0, 0.05, 1.5))
    body.settle()
    hr.release(); body.wait(0.5)
    print("up", hr.pinch_at([0.40, 0.0, 1.16], 0.0, 0.08, 1.0))
    print("tuck", body.reach("right", [{"point": "right_hand_c", "pos": [0.10, -0.27, 1.05], "w": 1.0}], duration=2.0))
    body.settle()
    s = eyes.snap()
    c2 = eyes.find_cube(s)
    print("cube relayed", c2)
    if c2 is not None:
        body.move({"waist_yaw_joint": -0.30}, 2.0)
        body.settle()
        ctr = np.array(c2["center"]).copy(); ctr[2] = c2["top_z"] - 0.018
        r2 = hl.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
        print("pick L", r2)
        body.settle()
        print("touch L", hl.touch())
print("status", body.status())

