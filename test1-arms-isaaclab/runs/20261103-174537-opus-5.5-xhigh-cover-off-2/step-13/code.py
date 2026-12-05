from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = obs["joint_pos"]
for k,v in obs["bodies"].items(): print(k,np.round(v,3))
for s in ["left","right"]:
    print(s,"thumb joints",[round(q[j],3) for j in HAND_JOINTS[s]["thumb"]])
    for f in FINGERS:
        print("  ",s,f,"pad",np.round(kin.position(q,f"{s}_{f}_DP",PAD_POINT[f]),3))
print("lag",obs["right_finger_lag_rad"])
L=obs["perceived_objects"]["bedding_landmarks"]
for k in ["cover_opening_top_1","cover_opening_top_2","cover_opening_top_3","cover_opening_bottom_2","duvet_corner_foot_xneg","duvet_corner_foot_xpos"]:
    print(k,np.round(L[k],3))
ans=jev.ask(obs,{
 "hooked_left":("noul","Is the duvet cover fabric hanging over or hooked on the robot's LEFT hand?"),
 "hooked_right":("noul","Is the duvet cover fabric hanging over or hooked on the robot's RIGHT hand?"),
 "mouth_open":("noul","Is the duvet cover's foot-end opening held open, with the top layer lifted well above the duvet?"),
})
print(ans)

