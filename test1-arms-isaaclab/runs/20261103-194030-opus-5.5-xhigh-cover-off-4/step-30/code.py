from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
jp = obs["joint_pos"]
names = set()
for side in ["left","right"]:
    for c in kin.chain(f"{side}_ankle_roll_link") if True else []:
        names.add(c["child"])
print(sorted(names))
for n in sorted(names):
    try: print(n, np.round(kin.position(jp, n),3))
    except Exception as e: print(n, e)
print({k: round(jp[k],3) for k in jp if "hip" in k or "knee" in k or "ankle" in k})
lm = obs["perceived_objects"]["bedding_landmarks"]
for k in ["cover_corner_foot_xpos","duvet_corner_foot_xpos","cover_corner_foot_xneg","duvet_corner_foot_xneg"]:
    print(k, np.round(lm[k],3))

