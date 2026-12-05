from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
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
    return q, float(np.linalg.norm(target-p))
def lm(o): return {k:np.array(v) for k,v in o["perceived_objects"]["bedding_landmarks"].items()}
R0={s: kin.fk(q0,f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
P0={s: pose(q0,s)[0] for s in ["left","right"]}
qc=dict(q0); t={}
for s in ["left","right"]:
    qc,err=ik(qc,s,np.array([P0[s][0],-0.80,0.98]),R0[s],wr=0.05); print(s,"up err",round(err,3)); t.update({j:qc[j] for j in ARM_JOINTS[s]})
o=robot.move_joints(t,1.0,intent="raise hands straight up away from the cloth",expect="no cloth contact; cloth stays")
qc=dict(o["joint_pos"]); t={}
for s in ["left","right"]:
    qc,err=ik(qc,s,np.array([P0[s][0],-1.20,0.90]),R0[s],wr=0.05); print(s,"back err",round(err,3)); t.update({j:qc[j] for j in ARM_JOINTS[s]})
o=robot.move_joints(t,1.5,intent="bring hands back toward the robot above the bedding",expect="no cloth contact; cloth stays")
Lc=lm(o)
for k,v in Lc.items(): print(k,np.round(v,3))
print("extent",o["perceived_objects"]["bedding_extent"])
for s in ["left","right"]: print(s,"index pad",np.round(pose(o["joint_pos"],s)[0],3))
ans=jev.ask(o,{
 "duvet_visible_foot":("noul","Looking at the foot end of the bed: is the white duvet itself (not the flag-printed cover) visible on top, between the foot edge of the mattress and the folded-back cover fabric?"),
 "duvet_folded_with_cover":("noul","Has the duvet's foot end been lifted or folded back together with the cover's top layer, so the duvet's foot edge is no longer hanging over the foot of the mattress?"),
 "cover_ridge":("noul","Is the cover's top layer standing up in a tall ridge or loop near the foot end rather than lying flat?"),
 "duvet_edge_hanging":("noul","Is the duvet's foot edge still hanging down over the foot end of the mattress, inside the cover's opening?"),
})
print(ans)

