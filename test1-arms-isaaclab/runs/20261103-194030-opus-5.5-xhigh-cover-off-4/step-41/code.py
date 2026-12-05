from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
q0 = dict(obs["joint_pos"])
start_arm = {"left": [-0.082,-0.147,0.321,0.054,-1.254,0.28,0.895], "right": [-0.045,-0.136,0.071,0.084,1.53,-0.042,-0.902]}
start_hand = {"left": {"thumb":[1.727,0.115,-0.404,0.06,0.123],"index":[1.116,0.259,0.619,0.178],"middle":[1.414,0.302,1.001,1.2],"ring":[1.411,0.294,1.0,1.2],"pinky":[0.112,1.412,0.293,1.001,1.2]},
              "right":{"thumb":[1.748,0.108,-0.406,0.057,0.123],"index":[1.108,0.252,0.622,0.18],"middle":[1.41,0.302,1.0,1.2],"ring":[1.411,0.295,1.0,1.2],"pinky":[0.104,1.412,0.297,1.0,1.2]}}
qs = dict(q0); qs["waist_pitch_joint"] = 0.486; qs["waist_yaw_joint"]=0.001; qs["waist_roll_joint"]=0.001
for s in ["left","right"]:
    for j,v in zip(ARM_JOINTS[s], start_arm[s]): qs[j]=v
    for f,vals in start_hand[s].items():
        for j,v in zip(HAND_JOINTS[s][f], vals): qs[j]=v
TIP = (0.02, 0.0, 0.0)
for s in ["left","right"]:
    t = np.array(kin.position(qs, f"{s}_thumb_DP", TIP)); i = np.array(kin.position(qs, f"{s}_index_DP", TIP))
    R = kin.fk(qs, f"{s}_hand_C_MC")[:3,:3]
    print(s, "START thumb tip", np.round(t,3), "index tip", np.round(i,3), "fingers", np.round(R[:,2],3), "palm", np.round(R[:,0],3))
    # left pad offsets check
    for off in [(0.02,0.0078,0),(0.02,-0.0078,0)]:
        tp = np.array(kin.position(qs, f"{s}_thumb_DP", off)); ip = np.array(kin.position(qs, f"{s}_index_DP", (0.017, off[1]*0.0069/0.0078, 0)))
        print("   pad off", off, "thumb pad", np.round(tp,3), "index pad", np.round(ip,3), "dist", round(float(np.linalg.norm(tp-ip)),3))
print("bodies at first obs were: R thumb DP (0.458,-1.018,0.621) index DP (0.46,-1.034,0.599); L thumb DP (-0.003,-1.021,0.621) index DP (-0.001,-1.036,0.6)")
for s in ["left","right"]:
    print(s, "DP origins now-model", np.round(kin.position(qs, f"{s}_thumb_DP"),3), np.round(kin.position(qs, f"{s}_index_DP"),3))

