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
def report(o, tag):
    Lc=lm(o); print("==",tag,"t=",o["sim_time"])
    for k,v in Lc.items(): print("  ",k,np.round(v,3))
    for s in ["left","right"]:
        print("  ",s,"index pad",np.round(pose(o["joint_pos"],s)[0],3),"thumb pad",np.round(kin.position(o["joint_pos"],f"{s}_thumb_DP",PAD_POINT["thumb"]),3))
    print("  lag",o["right_finger_lag_rad"])
    print("  extent",o["perceived_objects"]["bedding_extent"])
report(obs,"now")
R0={s: kin.fk(q0,f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
P0={s: pose(q0,s)[0] for s in ["left","right"]}
# wider thumb open (lateral + up)
WIDE=[1.2,-0.19,-0.37,0.19,0.16]
t={}
for s in ["left","right"]: t.update(dict(zip(HAND_JOINTS[s]["thumb"],WIDE)))
o=robot.move_joints(t,0.8,intent="swing thumbs wide open, away from the cloth",expect="cloth not held anymore; bedding still")
# slide forward off the edge and down slightly
qc=dict(o["joint_pos"]); t={}
for s in ["left","right"]:
    qc,err=ik(qc,s,P0[s]+np.array([0,0.07,-0.03]),R0[s]); t.update({j:qc[j] for j in ARM_JOINTS[s]})
o=robot.move_joints(t,1.0,intent="slide index fingers forward off the folded top-layer edge",expect="folded top layer settles onto the cover; duvet stays")
qc=dict(o["joint_pos"]); t={}
for s in ["left","right"]:
    qc,err=ik(qc,s,P0[s]+np.array([0,0.07,0.10]),R0[s],wr=0.1); t.update({j:qc[j] for j in ARM_JOINTS[s]})
o=robot.move_joints(t,1.0,intent="lift hands up clear of the cloth",expect="hands clear; cloth stays where it is")
report(o,"cleared")
ans=jev.ask(o,{"exposed":("noul","Is the white duvet's foot edge exposed (no cover fabric on top of it) at the foot end of the bed?"),
               "on_hands":("noul","Is any cloth still draped over or caught on the robot's hands?"),
               "folded":("noul","Is the duvet cover's top layer folded back on itself near the foot end, lying on top of the cover?")})
print(ans)

