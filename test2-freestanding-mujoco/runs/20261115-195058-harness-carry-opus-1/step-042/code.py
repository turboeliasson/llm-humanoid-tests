from h2 import body, hand, eyes, kin, robot
import numpy as np, math, json, cv2
robot.reset()
body.start(fresh=True)
body.settle()
rest = {k: float(v) for k, v in body.target.items() if ("shoulder" in k or "elbow" in k or "wrist" in k)}
json.dump(rest, open("rest_arms.json", "w"))
print("status", body.status())
hr = hand["right"]; hl = hand["left"]
eyes.look(yaw=0.0, pitch=0.75); body.wait(1.0)
c = eyes.find_cube(eyes.snap())
print("cube", c)
ctr = np.array(c["center"]).copy(); ctr[2] = c["top_z"] - 0.018
r = hr.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
print("pick R", r)
body.settle()
stage = "R"
if r["ok"]:
    a = hr.pinch_at([0.40, 0.0, 1.13], 0.0, 0.05, 2.0); b = hr.pinch_at([0.40, 0.0, 1.036], 0.0, 0.05, 1.5)
    print("R carry/lower", a, b)
    if a["ok"] and b["ok"]:
        body.settle(); hr.release(); body.wait(0.5)
        hr.pinch_at([0.40, 0.0, 1.16], 0.0, 0.08, 1.0)
        body.move({k: v for k, v in rest.items() if k.startswith("right")}, 2.0); body.settle()
        c2 = eyes.find_cube(eyes.snap())
        print("cube relayed", c2)
        stage = "center"
        body.move({"waist_yaw_joint": -0.30}, 2.0); body.settle()
        ctr = np.array(c2["center"]).copy(); ctr[2] = c2["top_z"] - 0.018
        for attempt in range(3):
            r2 = hl.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
            print("pick L", attempt, r2)
            if r2["ok"]: break
        body.settle()
        if r2["ok"]:
            stage = "L holding"
            print("lift", hl.pinch_at([0.38, 0.05, 1.15], 0.0, 0.05, 1.5))
            body.move({"waist_yaw_joint": 0.0}, 2.5); body.settle()
            done = False
            for tgt in [[0.37, 0.38], [0.36, 0.36]]:
                for yw in [0.3, 0.0, 0.5, -0.2]:
                    rr = hl.pinch_at([tgt[0], tgt[1], 1.13], yw, 0.05, 2.0)
                    print("hover", tgt, yw, rr)
                    if rr["ok"]:
                        rl = hl.pinch_at([tgt[0], tgt[1], 1.037], yw, 0.05, 1.5)
                        print("lower", rl)
                        if rl["ok"] or rl.get("error_mm", 99) < 12:
                            body.settle(); hl.release(); body.wait(0.5)
                            hl.pinch_at([tgt[0], tgt[1], 1.16], yw, 0.08, 1.0)
                            stage = "corner"
                        done = True; break
                if done: break
            body.move({k: v for k, v in rest.items() if k.startswith("left")}, 2.0); body.settle()
print("stage", stage)
eyes.look(yaw=0.4, pitch=0.75); body.wait(0.8)
s = eyes.snap(); c3 = eyes.find_cube(s)
print("cube final", c3)
robot.show(s["rgb"], "corner")
print("status", body.status())

