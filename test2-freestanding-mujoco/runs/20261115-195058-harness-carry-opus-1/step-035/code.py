from h2 import body, hand, eyes, kin, robot
import numpy as np, math
robot.reset()
body.start(fresh=True)
body.settle()
print("status", body.status())
eyes.look(yaw=0.0, pitch=0.75)
body.wait(1.0)
s = eyes.snap()
print("cube", eyes.find_cube(s))
arm_r = ['right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']
arm_l = [k.replace("right", "left") for k in arm_r]
tests = [
 ("left place corner", arm_l, "left_hand_c", [0.37, 0.39, 1.13]),
 ("left place corner low", arm_l, "left_hand_c", [0.37, 0.39, 1.05]),
 ("right pick corner rel", arm_r, "right_hand_c", [0.37, -0.42, 1.13]),
 ("right pick corner rel low", arm_r, "right_hand_c", [0.37, -0.42, 1.05]),
]
for name, arm, pt, p in tests:
    g, e = kin.ik(arm, [{"point": pt, "pos": p, "w": 1.0}], body.target)
    print(name, p, "err", round(float(e), 4))
for wy in [1.0, 1.3, 1.57]:
    for p in [[0.05, 0.36, 1.10], [0.0, 0.42, 1.10], [0.10, 0.34, 1.10]]:
        tgt = dict(body.target); tgt["waist_yaw_joint"] = wy
        g, e = kin.ik(arm_r, [{"point": "right_hand_c", "pos": p, "w": 1.0}], tgt)
        g2, e2 = kin.ik(arm_r + ["waist_yaw_joint"], [{"point": "right_hand_c", "pos": p, "w": 1.0}], tgt)
        print("drop waist", wy, p, "err fixed waist", round(float(e), 4), "err free waist", round(float(e2), 4), "waist sol", round(float(g2.get("waist_yaw_joint", float('nan'))), 3))

