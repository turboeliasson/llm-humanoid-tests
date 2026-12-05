from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

np.set_printoptions(precision=3, suppress=True)
obs = robot.observe()
q=obs["joint_pos"]
for l in ["left_hip_pitch_link","left_knee_link","left_ankle_pitch_link","right_knee_link","right_ankle_roll_link","left_ankle_roll_link","torso_link"]:
    try: print(l, kin.position(q,l,(0,0,0)))
    except Exception as e: print(l,"err",e)
lm=obs["perceived_objects"]["bedding_landmarks"]
for k in ["duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_corner_foot_xneg","cover_corner_foot_xpos"]:
    print(k, np.round(lm[k],3))
qs = {
 "dneg_out": ("noul","Is the duvet's foot corner on the -x side (robot's left) sticking out of the cover's open end, so it can be touched without touching the cover?"),
 "dpos_out": ("noul","Is the duvet's foot corner on the +x side (robot's right) sticking out of the cover's open end, so it can be touched without touching the cover?"),
 "legs": ("noul","Is the hanging foot end of the bedding resting against the robot's legs or knees?"),
 "hands_hold_top": ("noul","Is the cover's top layer at the open end resting on top of the robot's fingers?"),
 "duvet_edge_vis": ("noul","Is the duvet's foot edge visible between the cover's top and bottom layers at the open end?")}
print(jev.ask(obs, qs))

