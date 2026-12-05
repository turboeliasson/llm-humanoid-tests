from h2 import body, hand, eyes, kin, robot
import numpy as np
body.start()
h = hand["right"]
cube = np.array([0.3984, -0.1718, 1.0503-0.018])
cands = {
 "pre (0.18,-0.22,1.16)": np.array([0.18,-0.22,1.16]),
 "hover": cube + [0,0,0.10],
 "grasp": cube,
 "lift12": cube + [0,0,0.12],
 "lift15": cube + [0,0,0.15],
}
for yaw in [0.0, 0.3, -0.3, 0.6]:
    out = []
    for k, p in cands.items():
        g, err = h.pinch_ik(p, yaw, 0.074)
        out.append(f"{k}: {err*1000:.1f}mm")
    print(f"yaw {yaw:+.1f}:", " | ".join(out))
g, err = h.pinch_ik(cube, 0.0, 0.074)
print({k: round(v,3) for k,v in g.items() if "shoulder" in k or "elbow" in k or "wrist" in k})
print("limits elbow:", kin.limits("right_elbow_joint"))

