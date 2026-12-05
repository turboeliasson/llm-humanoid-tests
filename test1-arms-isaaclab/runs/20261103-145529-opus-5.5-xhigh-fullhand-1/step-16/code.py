from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"]); AJ = ARM_JOINTS["right"]
def rotvec(Rm):
    c=np.clip((np.trace(Rm)-1)/2,-1,1); a=np.arccos(c)
    if a<1e-6: return np.zeros(3)
    w=np.array([Rm[2,1]-Rm[1,2],Rm[0,2]-Rm[2,0],Rm[1,0]-Rm[0,1]])/(2*np.sin(a)); return w*a
T=kin.fk(q0,"right_hand_C_MC")
print("R hand\n", np.round(T[:3,:3],3))
for j in AJ:
    qq=dict(q0); qq[j]+=0.01; T2=kin.fk(qq,"right_hand_C_MC")
    print(j, "dpos", np.round((T2[:3,3]-T[:3,3])/0.01,3), "drot", np.round(rotvec(T2[:3,:3]@T[:3,:3].T)/0.01,3))
# check fk of wrist links vs roll
for j in ["right_wrist_roll_joint","right_wrist_pitch_joint","right_wrist_yaw_joint"]:
    qq=dict(q0); qq[j]+=0.5
    print(j, "+0.5 -> hand R col0", np.round(kin.fk(qq,"right_hand_C_MC")[:3,0],3), "orig", np.round(T[:3,0],3))
print(kin.chain_joints("right_hand_C_MC"))

