from h2 import body, hand, eyes, kin, robot
import numpy as np, math, json, cv2
robot.reset()
body.start(fresh=True)
body.settle()
rest = json.load(open("rest_arms.json"))
hr = hand["right"]; hl = hand["left"]
eyes.look(yaw=0.0, pitch=0.75); body.wait(1.0)
c = eyes.find_cube(eyes.snap())
print("cube", c)
ctr = np.array(c["center"]).copy(); ctr[2] = c["top_z"] - 0.018
stage = "start"
r = hr.pick(ctr, yaw=0.0, width=0.05, lift=0.10); print("pick R", r); body.settle()
if r["ok"]:
    a = hr.pinch_at([0.40, 0.0, 1.13], 0.0, 0.05, 2.0)
    b = hr.pinch_at([0.40, 0.0, 1.036], 0.0, 0.05, 1.5) if a["ok"] else {"ok": False}
    print("R carry/lower", a, b)
    if a["ok"] and b["ok"]:
        body.settle(); hr.release(); body.wait(0.5)
        hr.pinch_at([0.40, 0.0, 1.16], 0.0, 0.08, 1.0); hr.pinch_at([0.16, -0.25, 1.14], 0.0, 0.08, 2.0); body.settle()
        body.move({k: v for k, v in rest.items() if k.startswith("right")}, 2.0); body.settle()
        c2 = eyes.find_cube(eyes.snap()); print("cube relayed", c2)
        stage = "center"
        if c2 is not None and abs(c2["top_z"] - 1.05) < 0.01:
            body.move({"waist_yaw_joint": -0.30}, 2.0); body.settle()
            ctr = np.array(c2["center"]).copy(); ctr[2] = c2["top_z"] - 0.018
            for attempt in range(3):
                r2 = hl.pick(ctr, yaw=0.0, width=0.05, lift=0.10); print("pick L", attempt, r2)
                if r2["ok"] or r2.get("error_mm", 0) > 100: break
            body.settle()
            if r2["ok"]:
                stage = "L holding"
                hl.pinch_at([0.38, 0.05, 1.15], 0.0, 0.05, 1.5)
                body.move({"waist_yaw_joint": 0.0}, 2.5); body.settle()
                done = False
                for tgt in [[0.37, 0.38], [0.36, 0.36]]:
                    for yw in [0.3, 0.4, 0.2, 0.0]:
                        rr = hl.pinch_at([tgt[0], tgt[1], 1.13], yw, 0.05, 2.0)
                        print("hover", tgt, yw, rr)
                        if rr["ok"]:
                            rl = hl.pinch_at([tgt[0], tgt[1], 1.037], yw, 0.05, 1.5); print("lower", rl)
                            if rl["ok"] or rl.get("error_mm", 99) < 12:
                                body.settle(); hl.release(); body.wait(0.5)
                                hl.pinch_at([tgt[0], tgt[1], 1.16], yw, 0.08, 1.0)
                                stage = "corner"
                            done = True; break
                    if done: break
                hl.pinch_at([0.16, 0.25, 1.14], 0.0, 0.08, 2.0); body.settle()
                body.move({k: v for k, v in rest.items() if k.startswith("left")}, 2.0); body.settle()
print("stage", stage)
eyes.look(yaw=0.4, pitch=0.75); body.wait(0.8)
s = eyes.snap(); c3 = eyes.find_cube(s); print("cube", c3)
if c3 is not None:
    rgb = s["rgb"].astype(int); P = s["points"]
    mask = (rgb[..., 0] > 180) & (rgb[..., 1] > 80) & (rgb[..., 1] < 200) & (rgb[..., 2] < 80) & np.isfinite(P).all(-1)
    pts = P[mask]; top = pts[np.abs(pts[:, 2] - c3["top_z"]) < 0.004]
    rect = cv2.minAreaRect(top[:, :2].astype(np.float32))
    print("yaw", round((math.radians(rect[2]) + math.pi/4) % (math.pi/2) - math.pi/4, 3))
print("status", body.status())

