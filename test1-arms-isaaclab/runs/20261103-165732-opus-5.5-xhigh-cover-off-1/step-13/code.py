from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

np.set_printoptions(precision=3, suppress=True)
obs = robot.observe()
t0=obs["sim_time"]; lm0=obs["perceived_objects"]["bedding_landmarks"]
q=obs["joint_pos"]
hold={j:q[j] for j in ARM_JOINTS["left"]+ARM_JOINTS["right"]}
o = robot.move_joints(hold, 1.0, intent="hold both hands still to see whether the bedding slides by itself", expect="nothing moves; the hands stay still", watch=False)
lm1=o["perceived_objects"]["bedding_landmarks"]
print("dt", o["sim_time"]-t0)
for k in ["cover_corner_head_xneg","cover_corner_head_xpos","duvet_corner_head_xneg","duvet_corner_head_xpos","cover_opening_top_3","cover_opening_bottom_2","duvet_corner_foot_xneg"]:
    print(k, np.round(lm1[k],3), "d", np.round(np.array(lm1[k])-np.array(lm0[k]),3))
print("lag", o["right_finger_lag_rad"])
ans = jev.ask(o, {"touch": ("choice","Which parts of the robot touch the bedding right now?",{"none":"no contact","fingers_front":"the fingertips touch the hanging front of the bedding","fingers_inside":"fingers are inside the cover opening","other":"something else"})})
print(ans)

