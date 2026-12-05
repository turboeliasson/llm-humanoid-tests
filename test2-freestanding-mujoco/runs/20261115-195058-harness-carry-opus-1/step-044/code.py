from h2 import body, hand, eyes, kin, robot
import numpy as np, math, json, cv2
body.start()
rest = json.load(open("rest_arms.json"))
hl = hand["left"]
print("lift", hl.pinch_at([0.38, 0.05, 1.15], 0.0, 0.05, 1.5))
body.move({"waist_yaw_joint": 0.0}, 2.5); body.settle()
print("touch", hl.touch())
stage = "holding"
done = False
for tgt in [[0.37, 0.38], [0.36, 0.36]]:
    for yw in [0.3, 0.4, 0.2, 0.0]:
        rr = hl.pinch_at([tgt[0], tgt[1], 1.13], yw, 0.05, 2.0)
        print("hover", tgt, yw, rr)
        if rr["ok"]:
            rl = hl.pinch_at([tgt[0], tgt[1], 1.037], yw, 0.05, 1.5)
            print("lower", rl)
            if rl["ok"] or rl.get("error_mm", 99) < 12:
                body.settle(); hl.release(); body.wait(0.5)
                print("up", hl.pinch_at([tgt[0], tgt[1], 1.16], yw, 0.08, 1.0))
                stage = "corner"
            done = True; break
    if done: break
print("back", hl.pinch_at([0.16, 0.25, 1.14], 0.0, 0.08, 2.0))
body.settle()
body.move({k: v for k, v in rest.items() if k.startswith("left")}, 2.0); body.settle()
print("stage", stage)
eyes.look(yaw=0.4, pitch=0.75); body.wait(0.8)
s = eyes.snap(); c = eyes.find_cube(s)
print("cube", c)
if c is not None:
    rgb = s["rgb"].astype(int); P = s["points"]
    mask = (rgb[..., 0] > 180) & (rgb[..., 1] > 80) & (rgb[..., 1] < 200) & (rgb[..., 2] < 80) & np.isfinite(P).all(-1)
    pts = P[mask]; top = pts[np.abs(pts[:, 2] - c["top_z"]) < 0.004]
    rect = cv2.minAreaRect(top[:, :2].astype(np.float32))
    ang = (math.radians(rect[2]) + math.pi/4) % (math.pi/2) - math.pi/4
    print("rect", rect, "yaw", round(ang, 3))
robot.show(s["rgb"], "corner")
print("status", body.status())

