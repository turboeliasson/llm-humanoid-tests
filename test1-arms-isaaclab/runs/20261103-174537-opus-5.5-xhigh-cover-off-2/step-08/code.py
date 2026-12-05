from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
L = obs["perceived_objects"]["bedding_landmarks"]
def clipm(n,v):
    lo,hi = kin.limits[n]; lo2,hi2 = lo+0.15, hi-0.15
    if lo2>hi2: return (lo+hi)/2
    return float(np.clip(v,lo2,hi2))
def pose(q, side):
    T = kin.fk(q, f"{side}_index_DP"); p = T[:3,:3]@np.array(PAD_POINT["index"])+T[:3,3]
    return p, kin.fk(q, f"{side}_hand_C_MC")[:3,:3]
def ik(q, side, target, Rd, wr=0.25, iters=150):
    q=dict(q); J=ARM_JOINTS[side]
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
qb=dict(q0); qb["waist_pitch_joint"]=0.37
for n in WAIST_JOINTS: qb[n]=clipm(n,qb[n])
R0={s: kin.fk(q0,f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
pts={"left":np.array(L["cover_opening_top_1"]),"right":np.array(L["cover_opening_top_3"])}
print("edge pts",pts)
wps={}
for s in ["left","right"]:
    e=pts[s]; x,y,z=e
    wps[s]={"W0":np.array([x,-1.18,0.75]),"W1":np.array([x,-1.18,z-0.012]),"W2":np.array([x,y+0.035,z-0.012]),
            "W3":np.array([x,-1.02,0.90]),"W4":np.array([x,-0.82,0.86]),"W5":np.array([x,-0.78,0.74])}
sol={}
for s in ["left","right"]:
    qc=dict(qb); sol[s]={}
    for name,t in wps[s].items():
        qc,ep,er=ik(qc,s,t,R0[s])
        sol[s][name]={j:round(qc[j],4) for j in ARM_JOINTS[s]}
        print(s,name,np.round(t,3),"pos err %.4f rot err %.3f"%(ep,er))
print("SOL=",sol)

