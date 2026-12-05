from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = obs["joint_pos"]
names = list(q.keys()) if isinstance(q, dict) else None
print(type(q), len(q))
if isinstance(q, dict):
    for n,v in q.items():
        lim = kin.limits.get(n)
        print(n, round(v,3), lim)
pf = palm_frame(obs)
print("palm_frame", {k: np.round(v,3) for k,v in pf.items()})
print("pads", {k: np.round(v,3) for k,v in finger_pads(obs).items()})
for f in FINGERS:
    print("pad_normal", f, np.round(pad_normal(obs,f),3))
print(np.round(kin.fk(q, "right_hand_C_MC"),3))
print(np.round(kin.fk(q, "left_hand_C_MC"),3))
print("left palm point", np.round(kin.position(q,"left_hand_C_MC",PALM_POINT["left"]),3))
print("right palm point", np.round(kin.position(q,"right_hand_C_MC",PALM_POINT["right"]),3))

