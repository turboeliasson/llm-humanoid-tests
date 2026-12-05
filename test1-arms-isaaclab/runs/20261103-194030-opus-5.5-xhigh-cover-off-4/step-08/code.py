from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
print("t", obs["sim_time"])
for k,v in obs["perceived_objects"]["bedding_landmarks"].items():
    print(k, np.round(v,3))
print(obs["perceived_objects"]["bedding_extent"])
jp = obs["joint_pos"]
for s in ["left","right"]:
    print(s, {n.split('_',1)[1]: round(jp[n],3) for n in ARM_JOINTS[s]})
    for f,js in HAND_JOINTS[s].items():
        print("  ", f, [round(jp[j],2) for j in js])

