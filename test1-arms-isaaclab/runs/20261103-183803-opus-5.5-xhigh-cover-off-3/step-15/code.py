from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
print("sim_time", obs["sim_time"], "base", np.round(obs["base_pose_xyzw"],3))
for s in ["left","right"]:
    print(s, "hand", np.round(obs["bodies"][f"{s}_hand_C_MC"],3), "pinch", np.round(hand_point(obs, s),3))
print({j: round(obs["joint_pos"][j],3) for s in ["left","right"] for j in ARM_JOINTS[s]})
L = obs["perceived_objects"]["bedding_landmarks"]
for k in ["cover_corner_head_xneg","cover_corner_head_xpos","duvet_corner_head_xneg","duvet_corner_head_xpos","cover_corner_foot_xneg","cover_corner_foot_xpos","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_opening_top_2","cover_opening_bottom_2"]:
    print(k, np.round(L[k],3))
print("extent", obs["perceived_objects"]["bedding_extent"])

