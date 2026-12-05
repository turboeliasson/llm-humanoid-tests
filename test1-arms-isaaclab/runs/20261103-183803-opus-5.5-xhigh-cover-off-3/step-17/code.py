from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

o = robot.walk_to(0.23, 1.42, yaw=-np.pi/2, duration=3.0)
print("base", np.round(o["base_pose_xyzw"],3), "sim_time", o["sim_time"])
for s in ["left","right"]:
    print(s, "pinch", np.round(hand_point(o, s),3), "hand", np.round(o["bodies"][f"{s}_hand_C_MC"],3))
L = o["perceived_objects"]["bedding_landmarks"]
for k in ["cover_corner_head_xneg","cover_corner_head_xpos","duvet_corner_head_xneg","duvet_corner_head_xpos"]:
    print(k, np.round(L[k],3))
print("extent", o["perceived_objects"]["bedding_extent"])

