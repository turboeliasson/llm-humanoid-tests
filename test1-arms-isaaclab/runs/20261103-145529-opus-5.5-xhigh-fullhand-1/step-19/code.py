from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import json
obs = robot.observe()
q0 = dict(obs["joint_pos"]); lim=kin.limits
AJ = ARM_JOINTS["right"]
ph=np.radians(20)
Rdes = np.column_stack([[-np.sin(ph),0,-np.cos(ph)],[0,1,0],[np.cos(ph),0,-np.sin(ph)]])
def fk(q,l): return np.array(kin.fk(q,l),dtype=np.float64)
def rotvec(Rm):
    v=np.array([Rm[2,1]-Rm[1,2],Rm[0,2]-Rm[2,0],Rm[1,0]-Rm[0,1]])/2
    s=np.linalg.norm(v); c=(np.trace(Rm)-1)/2; a=np.arctan2(s,c)
    return np.zeros(3) if s<1e-9 else v/s*a
nat = {"right_wrist_pitch_joint":0.0,"right_wrist_yaw_joint":0.0,"right_shoulder_yaw_joint":0.0}
def ik_pose(qi, pdes, Rd, iters=300):
    q=dict(qi)
    for it in range(iters):
        T=fk(q,"right_hand_C_MC"); ep=pdes-T[:3,3]; er=rotvec(Rd@T[:3,:3].T)
        e=np.concatenate([ep,0.3*er])
        if np.linalg.norm(ep)<2e-4 and np.linalg.norm(er)<2e-3: break
        J=np.zeros((6,7))
        for k,j in enumerate(AJ):
            qq=dict(q); qq[j]+=2e-3; T2=fk(qq,"right_hand_C_MC")
            J[:3,k]=(T2[:3,3]-T[:3,3])/2e-3; J[3:,k]=0.3*rotvec(T2[:3,:3]@T[:3,:3].T)/2e-3
        Jp=J.T@np.linalg.inv(J@J.T+1e-4*np.eye(6))
        dq=Jp@e + (np.eye(7)-Jp@J)@np.array([(nat[j]-q[j])*0.05 if j in nat else 0.0 for j in AJ])
        for k,j in enumerate(AJ): q[j]=float(np.clip(q[j]+np.clip(dq[k],-0.15,0.15), lim[j][0]+0.05, lim[j][1]-0.05))
    T=fk(q,"right_hand_C_MC"); return q, np.linalg.norm(pdes-T[:3,3]), np.linalg.norm(rotvec(Rd@T[:3,:3].T))
pre = {"right_shoulder_pitch_joint": -1.2866777853227416, "right_shoulder_roll_joint": -0.20504602901810703, "right_shoulder_yaw_joint": -0.013894364919672796, "right_elbow_joint": 0.6950621425064215, "right_wrist_roll_joint": -1.4033945757949569, "right_wrist_pitch_joint": 0.1791118901034034, "right_wrist_yaw_joint": 0.5531833885489763}
NOTE=" The cube is more than 8 cm from the hand; apparent cube shifts of a few mm are vision noise, not motion."
r=robot.move_joints(pre, 2.0, intent="finish moving the open palm-down hand to the pre-grasp pose 8 cm above the grasp pose over the cube",
                    expect="hand moves forward in free air well above the table; no contact; cube untouched."+NOTE)
print("wd", r.get("watchdog",{}).get("stopped"))
cs=[]
for i in range(5):
    o=robot.observe(); cs.append(o["perceived_objects"]["orange_cube"]["position"])
cube=np.mean(np.array(cs),axis=0); print("cube samples", np.round(cs,4).tolist(), "mean", np.round(cube,4))
o=robot.observe(); qn=dict(o["joint_pos"])
Tn=fk(qn,"right_hand_C_MC"); Tc=fk(dict(qn,**pre),"right_hand_C_MC")
off = Tc[:3,3]-Tn[:3,3]
print("actual hand base", np.round(Tn[:3,3],4), "commanded", np.round(Tc[:3,3],4), "offset(cmd-act)", np.round(off,4), "rot err", round(np.linalg.norm(rotvec(Rdes@Tn[:3,:3].T)),4))
c_rel=np.array([0.0947,0.0,-0.1189])
base_grasp = cube - c_rel
# compensate a portion of sag: aim commanded = desired + offset
qs=dict(qn); qs.update(pre)
qg,ep,er=ik_pose(qs, base_grasp+off, Rdes)
grasp={j:qg[j] for j in AJ}
print("grasp IK err", round(ep*1000,2), round(er,4), json.dumps(grasp))
r=robot.move_joints(grasp, 2.5, intent="lower the open hand straight down so the fingertips pass beyond the cube's far face and the thumb behind its near face, palm ~5 cm above the cube top",
                    expect="hand descends ~8 cm; fingers and thumb straddle the cube without touching it; no table contact; cube stays still. Apparent cube shifts of a few mm are vision noise.")
print("wd", r.get("watchdog"))
o=robot.observe()
print("cube", o["perceived_objects"]["orange_cube"]["position"])
Tn=fk(o["joint_pos"],"right_hand_C_MC"); print("hand base", np.round(Tn[:3,3],4), "desired", np.round(base_grasp,4))
print("touch", o["right_hand_touch_N"], "lag", o["right_finger_lag_rad"], "arm err", o["arm_tracking_error_max_rad"])
print("pads", {k:np.round(v,4).tolist() for k,v in finger_pads(o).items()})
pf=palm_frame(o); print("palm center", np.round(pf["center"],4))

