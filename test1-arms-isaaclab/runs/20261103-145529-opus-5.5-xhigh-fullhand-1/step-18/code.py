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
        if np.linalg.norm(ep)<3e-4 and np.linalg.norm(er)<3e-3: break
        J=np.zeros((6,7))
        for k,j in enumerate(AJ):
            qq=dict(q); qq[j]+=2e-3; T2=fk(qq,"right_hand_C_MC")
            J[:3,k]=(T2[:3,3]-T[:3,3])/2e-3; J[3:,k]=0.3*rotvec(T2[:3,:3]@T[:3,:3].T)/2e-3
        Jp=J.T@np.linalg.inv(J@J.T+1e-4*np.eye(6))
        dq=Jp@e + (np.eye(7)-Jp@J)@np.array([(nat[j]-q[j])*0.05 if j in nat else 0.0 for j in AJ])
        for k,j in enumerate(AJ): q[j]=float(np.clip(q[j]+np.clip(dq[k],-0.15,0.15), lim[j][0]+0.05, lim[j][1]-0.05))
    T=fk(q,"right_hand_C_MC"); return q, np.linalg.norm(pdes-T[:3,3]), np.linalg.norm(rotvec(Rd@T[:3,:3].T))
pre = {"right_shoulder_pitch_joint": -1.2866777853227416, "right_shoulder_roll_joint": -0.20504602901810703, "right_shoulder_yaw_joint": -0.013894364919672796, "right_elbow_joint": 0.6950621425064215, "right_wrist_roll_joint": -1.4033945757949569, "right_wrist_pitch_joint": 0.1791118901034034, "right_wrist_yaw_joint": 0.5531833885489763}
qs=dict(q0); qs.update(pre)
qm,ep,er=ik_pose(qs, np.array([-0.32,-0.19,1.30]), Rdes)
mid={j:qm[j] for j in AJ}
print("mid err", round(ep*1000,2), round(er,4), {j.replace("right_","")[:12]:round(qm[j],3) for j in AJ})
fin_open={"right_index_MCP_FE":0.0,"right_index_MCP_AA":0.1,"right_index_PIP":0.3,"right_index_DIP":0.15,"right_middle_MCP_FE":0.0,"right_middle_MCP_AA":0.03,"right_middle_PIP":0.3,"right_middle_DIP":0.15,"right_ring_MCP_FE":0.0,"right_ring_MCP_AA":-0.03,"right_ring_PIP":0.3,"right_ring_DIP":0.15,"right_pinky_CMC":0.1,"right_pinky_MCP_FE":0.0,"right_pinky_MCP_AA":-0.1,"right_pinky_PIP":0.3,"right_pinky_DIP":0.15}
thumb_open={'right_thumb_CMC_FE': 1.629, 'right_thumb_CMC_AA': -0.199, 'right_thumb_MCP_FE': -0.119, 'right_thumb_MCP_AA': -0.199, 'right_thumb_IP': 1.23}
hand_open={**fin_open,**thumb_open}
def hand_points(qfull):
    pts=[]
    for f in FINGERS:
        pts.append(kin.position(qfull,f"right_{f}_DP",PAD_POINT[f])); pts.append(kin.position(qfull,f"right_{f}_DP",(0.024,0,0)))
        pts.append(kin.position(qfull,f"right_{f}_PP",(0,0,0)))
    pts.append(kin.position(qfull,"right_hand_C_MC",PALM_CENTER)); pts.append(kin.position(qfull,"right_hand_C_MC",(0,0,0)))
    pts.append(kin.position(qfull,"right_wrist_yaw_link",(0,0,0))); pts.append(kin.position(qfull,"right_elbow_link",(0,0,0)))
    return np.array(pts)
def seg_check(qa_arm, qb_arm, ha, hb, n=15):
    worst=9
    for s in np.linspace(0,1,n):
        qq=dict(q0)
        for j in AJ: qq[j]=qa_arm[j]+(qb_arm[j]-qa_arm[j])*s
        for j in hb: qq[j]=ha[j]+(hb[j]-ha[j])*s
        P=hand_points(qq); over=P[(P[:,0]>-0.23)&(np.abs(P[:,1])<0.44)]
        if len(over): worst=min(worst, float(over[:,2].min()))
    return worst
cur_arm={j:q0[j] for j in AJ}; cur_hand={j:q0[j] for j in hand_open}
w1=seg_check(cur_arm, mid, cur_hand, hand_open); w2=seg_check(mid, pre, hand_open, hand_open)
print("seg1 min z over table", round(w1,3), "seg2", round(w2,3))
if w1>1.10 and w2>1.10 and ep<0.003:
    tg=dict(mid); tg.update(hand_open)
    r=robot.move_joints(tg, 3.0, intent="raise the right arm and roll the forearm so the palm faces down, opening the fingers and swinging the thumb into opposition, at a waypoint behind the table",
                        expect="hand rotates palm-down in free air behind the table edge; no contact with table or cube; cube does not move")
    print("wd1", r.get("watchdog"))
    tg=dict(pre); tg.update(hand_open)
    r=robot.move_joints(tg, 2.5, intent="move the open palm-down hand forward to the pre-grasp pose 8 cm above the grasp pose over the orange cube",
                        expect="hand travels forward high above the table; nothing touches the cube or table; cube stays still")
    print("wd2", r.get("watchdog"))
    o=robot.observe()
    print("cube now", o["perceived_objects"]["orange_cube"]["position"])
    T=kin.fk(o["joint_pos"],"right_hand_C_MC"); print("hand base", np.round(T[:3,3],4))
    print("touch", o["right_hand_touch_N"], "arm err", o["arm_tracking_error_max_rad"], "lag", o["right_finger_lag_rad"])
    print("pads", {k:np.round(v,3).tolist() for k,v in finger_pads(o).items()})
    pf=palm_frame(o); print("palm", {k:np.round(v,3).tolist() for k,v in pf.items()})
else:
    print("checks failed, no motion")

