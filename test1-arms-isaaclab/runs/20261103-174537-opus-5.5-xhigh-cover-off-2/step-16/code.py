from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
def lm(o): return {k:np.array(v) for k,v in o["perceived_objects"]["bedding_landmarks"].items()}
def show(o,tag):
    b=o["bodies"]; Lc=lm(o)
    print("==",tag,"t",o["sim_time"])
    for k in ["left_elbow_link","left_wrist_yaw_link","left_hand_C_MC","left_index_DP","left_pinky_DP","left_thumb_DP","right_elbow_link","right_wrist_yaw_link","right_hand_C_MC","right_index_DP","right_pinky_DP","right_thumb_DP"]:
        print("  ",k,np.round(b[k],3))
    for k in ["cover_opening_top_0","cover_opening_top_1","cover_opening_top_2","cover_opening_top_3","cover_opening_top_4","cover_opening_bottom_2","duvet_corner_foot_xneg","duvet_corner_foot_xpos"]:
        print("  ",k,np.round(Lc[k],3))
    print("  lag",o["right_finger_lag_rad"])
show(obs,"now")
q=obs["joint_pos"]
print({j:round(q[j],3) for j in ARM_JOINTS["left"]+ARM_JOINTS["right"]})
ans=jev.ask(obs,{"caught":("choice","Where is the duvet cover's fabric in contact with the robot?",{"none":"cloth is not touching the robot","fingers":"cloth is caught on or between the fingers/thumbs","forearms":"cloth is draped over the forearms or wrists","body":"cloth is pressed against the robot's legs or torso"})})
print(ans)

