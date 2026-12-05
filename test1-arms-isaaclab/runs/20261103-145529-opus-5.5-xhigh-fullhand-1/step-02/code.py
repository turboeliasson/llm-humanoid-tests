from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
print([a for a in dir(kin) if not a.startswith("_")])
T = kin.fk(q, "right_hand_C_MC")
R = T[:3,:3]; p = T[:3,3]
print("hand base pos", np.round(p,4))
pf = palm_frame(obs)
for k in ["normal","fingers","across"]:
    print(k, "in hand frame", np.round(R.T @ np.array(pf[k]),3))
print("palm center in hand frame", np.round(R.T @ (np.array(pf["center"])-p),4))
fp = finger_pads(obs)
for f in fp:
    print(f, "pad in hand", np.round(R.T @ (np.array(fp[f])-p),4), "normal(hand)", np.round(R.T@np.array(pad_normal(obs,f)),3))
# try palm_frame with a fake obs
try:
    pf2 = palm_frame({"joint_pos": q})
    print("palm_frame on fake obs works", np.round(pf2["center"],3))
except Exception as e:
    print("fake obs fail", e)
try:
    fp2 = finger_pads({"joint_pos": q})
    print("finger_pads fake works", np.round(fp2["index"],3))
except Exception as e:
    print("fake pads fail", e)
# link names
try:
    print("links", kin.links if hasattr(kin,"links") else None)
except Exception as e: print(e)
for ln in ["right_shoulder_pitch_link","right_shoulder_roll_link","right_shoulder_yaw_link","right_elbow_link","right_wrist_roll_link","right_wrist_pitch_link","right_wrist_yaw_link"]:
    try:
        print(ln, np.round(kin.position(q, ln, (0,0,0)),3))
    except Exception as e:
        print(ln, "err", e)

