from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
lm0 = obs["perceived_objects"]["bedding_landmarks"]
r = robot.walk_to(0.50, -1.52, yaw=np.pi/2, duration=1.5)
print("base", r["base_pose_xyzw"])
r = robot.walk_to(0.62, -1.52, yaw=np.pi/2, duration=1.5)
print("base", r["base_pose_xyzw"])
jp = r["joint_pos"]
print("knees", [np.round(kin.position(jp, f"{s}_knee_link"),3) for s in ["left","right"]])
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
for k in ["cover_corner_foot_xpos","duvet_corner_foot_xpos","cover_opening_top_4","cover_opening_bottom_4"]:
    print(k, np.round(lm1[k],3))
for s in ["left","right"]:
    T = kin.fk(jp, f"{s}_hand_C_MC"); print(s, "hand", np.round(T[:3,:3] @ np.array(PALM_POINT[s]) + T[:3,3],3))

