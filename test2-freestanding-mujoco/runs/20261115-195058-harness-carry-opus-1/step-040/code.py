from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
hl = hand["left"]
yaw_c, cx, cy, tz = np.load("cube_yaw.npy")
r = hl.pick([cx, cy, tz - 0.018], yaw=float(yaw_c), width=0.05, lift=0.10)
print("pick L", r)
body.settle()
placed = False
if r["ok"]:
    done = False
    for tgt in [[0.37, 0.38], [0.36, 0.36], [0.35, 0.33]]:
        for yw in [yaw_c, yaw_c + 0.35, yaw_c + 0.6, yaw_c - 0.3]:
            rr = hl.pinch_at([tgt[0], tgt[1], 1.13], float(yw), 0.05, 2.0)
            print("hover", tgt, round(float(yw), 3), rr)
            if rr["ok"]:
                rl = hl.pinch_at([tgt[0], tgt[1], 1.037], float(yw), 0.05, 1.5)
                print("lower", rl)
                if rl["ok"] or rl.get("error_mm", 99) < 12:
                    body.settle()
                    hl.release(); body.wait(0.5)
                    print("released, touch", hl.touch())
                    print("up", hl.pinch_at([tgt[0], tgt[1], 1.16], float(yw), 0.08, 1.0))
                    placed = True
                done = True
                break
        if done:
            break
    print("placed", placed)
    print("tuck", body.reach("left", [{"point": "left_hand_c", "pos": [0.10, 0.27, 1.05], "w": 1.0}], duration=2.0))
    body.settle()
eyes.look(yaw=0.4, pitch=0.75)
body.wait(0.8)
s = eyes.snap()
print("cube", eyes.find_cube(s))
robot.show(s["rgb"], "corner2")
print("status", body.status())

