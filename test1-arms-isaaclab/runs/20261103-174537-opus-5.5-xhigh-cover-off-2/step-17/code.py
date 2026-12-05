from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
def clipm(n,v):
    lo,hi = kin.limits[n]; lo2,hi2 = lo+0.15, hi-0.15
    if lo2>hi2: return (lo+hi)/2
    return float(np.clip(v,lo2,hi2))
def hand_posture(side, thumb, idx=[0.95,0.19,0.55,0.15]):
    H = HAND_JOINTS[side]; t={}
    t.update(dict(zip(H["index"],idx)))
    t.update(dict(zip(H["middle"],[0.45,0.19,1.38,1.24])))
    t.update(dict(zip(H["ring"],[0.1,0.19,1.59,1.24])))
    t.update(dict(zip(H["pinky"],[0.13,0.1,0.19,1.59,1.24])))
    t.update(dict(zip(H["thumb"],thumb)))
    return {k:clipm(k,v) for k,v in t.items()}
OPEN=[1.77,-0.19,-0.37,0.19,0.16]
def pose(q, side):
    T = kin.fk(q, f"{side}_index_DP"); p = T[:3,:3]@np.array(PAD_POINT["index"])+T[:3,3]
    return p, kin.fk(q, f"{side}_hand_C_MC")[:3,:3]
def ik(q, side, target, Rd, wr=0.25, iters=200, joints=None):
    q=dict(q); J=joints or ARM_JOINTS[side]
    for it in range(iters):
        p,R = pose(q,side)
        er = 0.5*sum(np.cross(R[:,i],Rd[:,i]) for i in range(3))
        e = np.concatenate([target-p, wr*er])
        if np.linalg.norm(target-p)<0.002 and np.linalg.norm(er)<0.03: break
        Jm=np.zeros((6,len(J)))
        for k,j in enumerate(J):
            q2=dict(q); q2[j]+=1e-4
            p2,R2=pose(q2,side)
            dr = 0.5*sum(np.cross(R[:,i],R2[:,i]) for i in range(3))
            Jm[:3,k]=(p2-p)/1e-4; Jm[3:,k]=wr*dr/1e-4
        dq = Jm.T@np.linalg.solve(Jm@Jm.T+1e-4*np.eye(6), e)
        for k,j in enumerate(J): q[j]=clipm(j,q[j]+float(np.clip(dq[k],-0.2,0.2)))
    p,R=pose(q,side)
    er = 0.5*sum(np.cross(R[:,i],Rd[:,i]) for i in range(3))
    return q, float(np.linalg.norm(target-p)), float(np.linalg.norm(er))
L=obs["perceived_objects"]["bedding_landmarks"]
for k,v in L.items(): print(k,np.round(v,3))
print(obs["perceived_objects"]["bedding_extent"])
qh=dict(q0); qh.update(hand_posture("right",OPEN))
T=kin.fk(qh,"right_hand_C_MC"); R=T[:3,:3]; p=T[:3,3]
ipd=kin.position(qh,"right_index_DP",PAD_POINT["index"]); tpd=kin.position(qh,"right_thumb_DP",PAD_POINT["thumb"])
print("OPEN hand-frame index",np.round(R.T@(ipd-p),3),"thumb",np.round(R.T@(tpd-p),3))
cands={"A_y":np.array([[0,-1,0],[0,0,1],[-1,0,0]]).T, "B_-x":np.array([[0,0,-1],[0,-1,0],[-1,0,0]]).T,
       "C_+x":np.array([[0,0,-1],[0,1,0],[1,0,0]]).T, "D_-y":np.array([[0,0,-1],[1,0,0],[0,-1,0]]).T}
# columns: x_hand, y_hand, z_hand
cands={"A_y":np.column_stack([[0,0,-1],[-1,0,0],[0,1,0]]),"B_-x":np.column_stack([[0,0,-1],[0,-1,0],[-1,0,0]]),
       "C_+x":np.column_stack([[0,0,-1],[0,1,0],[1,0,0]]),"D_-y":np.column_stack([[0,0,-1],[1,0,0],[0,-1,0]])}
tgt=np.array([0.36,-1.20,0.70])
for name,Rd in cands.items():
    for wj in [ARM_JOINTS["right"], ARM_JOINTS["right"]+["waist_yaw_joint","waist_pitch_joint"]]:
        qs,ep,er=ik(qh,"right",tgt,Rd,wr=0.3,joints=wj)
        print(name,len(wj),"pos err %.3f rot err %.3f"%(ep,er), {j:round(qs[j],2) for j in wj})

