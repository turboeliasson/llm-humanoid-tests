from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
print("t", obs["sim_time"], "base", obs["base_pose_xyzw"])
jp = obs["joint_pos"]
for s in ["left","right"]:
    T = kin.fk(jp, f"{s}_hand_C_MC"); print(s, "hand", np.round(T[:3,:3] @ np.array(PALM_POINT[s]) + T[:3,3],3))
print("knees", [np.round(kin.position(jp, f"{s}_knee_link"),3) for s in ["left","right"]])
lm = obs["perceived_objects"]["bedding_landmarks"]
for k in ["cover_corner_foot_xneg","cover_corner_foot_xpos","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_3"]:
    print(k, np.round(lm[k],3))
print(obs["perceived_objects"]["bedding_extent"])

