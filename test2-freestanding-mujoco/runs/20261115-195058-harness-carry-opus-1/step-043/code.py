from h2 import body, hand, eyes, kin, robot
import numpy as np, math, json
robot.reset()
body.start(fresh=True)
body.settle()
rest = json.load(open("rest_arms.json"))
print("status", body.status())
hr = hand["right"]; hl = hand["left"]
eyes.look(yaw=0.0, pitch=0.75); body.wait(1.0)
c = eyes.find_cube(eyes.snap())
print("cube", c)
ctr = np.array(c["center"]).copy(); ctr[2] = c["top_z"] - 0.018
r = hr.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
print("pick R", r)
body.settle()
stage = "start"
if r["ok"]:
    a = hr.pinch_at([0.40, 0.0, 1.13], 0.0, 0.05, 2.0)
    b = hr.pinch_at([0.40, 0.0, 1.036], 0.0, 0.05, 1.5) if a["ok"] else {"ok": False}
    print("R carry/lower", a, b)
    if a["ok"] and b["ok"]:
        body.settle(); hr.release(); body.wait(0.5)
        print("R up", hr.pinch_at([0.40, 0.0, 1.16], 0.0, 0.08, 1.0))
        print("R back", hr.pinch_at([0.16, -0.25, 1.14], 0.0, 0.08, 2.0))
        body.settle()
        print("R hand", kin.point("right_hand_c"))
        body.move({k: v for k, v in rest.items() if k.startswith("right")}, 2.0); body.settle()
        print("status after R rest", body.status()["tilt_deg"], body.status()["com_error_mm"])
        c2 = eyes.find_cube(eyes.snap())
        print("cube relayed", c2)
        stage = "center"
        if c2 is not None and abs(c2["top_z"] - 1.05) < 0.01:
            np.save("cube_center_relay.npy", np.array([*c2["center"], c2["top_z"]]))
            body.move({"waist_yaw_joint": -0.30}, 2.0); body.settle()
            ctr = np.array(c2["center"]).copy(); ctr[2] = c2["top_z"] - 0.018
            for attempt in range(3):
                r2 = hl.pick(ctr, yaw=0.0, width=0.05, lift=0.10)
                print("pick L", attempt, r2)
                if r2["ok"] or r2.get("error_mm", 0) > 100: break
            body.settle()
            if r2["ok"]:
                stage = "L holding"
print("stage", stage, "touch L", hl.touch())
print("status", body.status())

