from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

np.set_printoptions(precision=3, suppress=True)
obs = robot.observe()
t0=obs["sim_time"]; lm0=obs["perceived_objects"]["bedding_landmarks"]
print("sim_time", t0, obs["perceived_objects"]["bedding_extent"])
q=obs["joint_pos"]
hold={j:q[j] for j in ARM_JOINTS["left"]+ARM_JOINTS["right"]}
keys=["cover_corner_head_xneg","cover_corner_head_xpos","duvet_corner_head_xneg","duvet_corner_head_xpos","cover_corner_foot_xneg","cover_corner_foot_xpos","cover_opening_top_2","cover_opening_bottom_2"]
prev=lm0
for i in range(3):
    o = robot.move_joints(hold, 0.5, intent="hold still and watch the bedding settle", expect="robot does not move", watch=False)
    lm=o["perceived_objects"]["bedding_landmarks"]
    print("t", round(o["sim_time"],2), {k[:18]: np.round(np.array(lm[k])-np.array(prev[k]),3) for k in keys[:4]})
    prev=lm
for k in keys: print(k, np.round(lm[k],3))
print(o["perceived_objects"]["bedding_extent"])
print("lag", o["right_finger_lag_rad"])

