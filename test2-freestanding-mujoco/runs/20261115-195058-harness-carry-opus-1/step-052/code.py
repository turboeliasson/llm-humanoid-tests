from h2 import body, hand, eyes, kin, robot
import numpy as np, math, json
robot.reset()
body.start(fresh=True)
body.settle()
t0 = body.obs["time"]
body.wait(170.0)
print("waited", round(body.obs["time"] - t0, 1), "status", body.status())
rest = json.load(open("rest_arms.json"))
hr = hand["right"]; hl = hand["left"]
eyes.look(yaw=0.0, pitch=0.75); body.wait(1.0)
c = eyes.find_cube(eyes.snap()); print("cube", c)
ctr = np.array(c["center"]).copy(); ctr[2] = c["top_z"] - 0.018
stage = "start"
r = hr.pick(ctr, yaw=0.0, width=0.05, lift=0.10); print("pick R", r); body.settle()
if r["ok"]:
    a = hr.pinch_at([0.40, 0.0, 1.13], 0.0, 0.05, 2.0)
    b = hr.pinch_at([0.40, 0.0, 1.036], 0.0, 0.05, 1.5) if a["ok"] else {"ok": False}
    if a["ok"] and b["ok"]:
        body.settle(); hr.release(); body.wait(0.5)
        hr.pinch_at([0.40, 0.0, 1.16], 0.0, 0.08, 1.0); hr.pinch_at([0.16, -0.25, 1.14], 0.0, 0.08, 2.0); body.settle()
        body.move({k: v for k, v in rest.items() if k.startswith("right")}, 2.0); body.settle()
        c2 = eyes.find_cube(eyes.snap()); print("cube relayed", c2)
        if c2 is not None and abs(c2["top_z"] - 1.05) < 0.01:
            body.move({"waist_yaw_joint": -0.30}, 2.0); body.settle()
            ctr = np.array(c2["center"]).copy(); ctr[2] = c2["top_z"] - 0.018
            for attempt in range(3):
                r2 = hl.pick(ctr, yaw=0.0, width=0.05, lift=0.10); print("pick L", attempt, r2)
                if r2["ok"] or r2.get("error_mm", 0) > 100: break
            body.settle()
            if r2["ok"]:
                hl.pinch_at([0.36, 0.08, 1.16], 0.0, 0.05, 1.5)
                body.move({"waist_yaw_joint": 0.0}, 2.5); body.settle()
                print("carry", hl.pinch_at([0.20, 0.24, 1.12], 0.0, 0.05, 2.0))
                body.settle()
                print("close", hl.close_until_touch(["thumb", "index", "middle"], force=8.0))
                body.wait(0.5)
                stage = "L holding"
print("stage", stage, "touch L", hl.touch())
print("status", body.status(), "time", body.obs["time"])

