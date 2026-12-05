from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

r = robot.walk_to(0.23, -1.42, yaw=np.pi/2, duration=1.5)
print("base", r["base_pose_xyzw"], "t", r["sim_time"])
jp = r["joint_pos"]
print("knees", [np.round(kin.position(jp, f"{s}_knee_link"),3) for s in ["left","right"]])
lm = r["perceived_objects"]["bedding_landmarks"]
for k in ["cover_corner_foot_xneg","cover_corner_foot_xpos","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_3"]:
    print(k, np.round(lm[k],3))

