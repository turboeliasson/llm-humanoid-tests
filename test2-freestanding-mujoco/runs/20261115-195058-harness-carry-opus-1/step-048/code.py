from h2 import body, hand, eyes, kin, robot
import numpy as np, math, json, cv2
robot.reset()
body.start(fresh=True)
body.settle()
arm_l = ['left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint']
print("waist roll lim", kin.limits("waist_roll_joint"), "pitch lim", kin.limits("waist_pitch_joint"))
for yrel in [0.62, 0.68, 0.74, 0.80]:
    for z in [1.10, 1.15]:
        g, e = kin.ik(arm_l, [{"point": "left_hand_c", "pos": [0.03, yrel, z], "w": 1.0}], body.target)
        g2, e2 = kin.ik(arm_l + ["waist_roll_joint", "waist_yaw_joint"], [{"point": "left_hand_c", "pos": [0.03, yrel, z], "w": 1.0}], body.target)
        print("yrel", yrel, "z", z, "arm only err", round(float(e), 3), "with waist err", round(float(e2), 3), "roll", round(float(g2["waist_roll_joint"]), 3), "yaw", round(float(g2["waist_yaw_joint"]), 3))
print("shoulder?", kin.point("left_palm"), kin.point("left_hand_c"))

