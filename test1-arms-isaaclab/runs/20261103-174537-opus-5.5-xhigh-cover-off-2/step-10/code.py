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
L0=lm(obs)
def report(o, tag):
    Lc=lm(o); print("==",tag,"t=",o["sim_time"])
    for k in ["cover_opening_top_0","cover_opening_top_1","cover_opening_top_2","cover_opening_top_3","cover_opening_top_4","cover_opening_bottom_2","duvet_corner_foot_xneg","duvet_corner_foot_xpos"]:
        print("  ",k,np.round(Lc[k],3),"d",np.round(Lc[k]-L0[k],3))
    for s in ["left","right"]:
        print("  ",s,"index pad",np.round(pose(o["joint_pos"],s)[0],3))
    print("  lag",o["right_finger_lag_rad"])
R0={s: kin.fk(q0,f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
P0={s: pose(q0,s)[0] for s in ["left","right"]}
def arm_targets(qc, offsets_or_abs, wr=0.25, absolute=False):
    t={}; qn=dict(qc)
    for s in ["left","right"]:
        tg = offsets_or_abs[s] if absolute else P0[s]+offsets_or_abs[s]
        qn,err=ik(qn,s,np.array(tg),R0[s],wr=wr)
        print("   ik",s,np.round(tg,3),"err %.3f"%err)
        t.update({j:qn[j] for j in ARM_JOINTS[s]})
    return t,qn
t,qc = arm_targets(q0,{"left":np.array([0,0,0.08]),"right":np.array([0,0,0.08])})
o=robot.move_joints(t,1.2,intent="lift the pinched top-layer edge 8 cm",expect="cover's top layer foot edge rises with the hands; duvet and bottom layer stay")
report(o,"lift")
Lc=lm(o)
dz=[Lc["cover_opening_top_1"][2]-L0["cover_opening_top_1"][2], Lc["cover_opening_top_3"][2]-L0["cover_opening_top_3"][2]]
print("dz top1/top3", np.round(dz,3))
if min(dz)>0.04:
    xs={s:P0[s][0] for s in ["left","right"]}
    seq=[("W3",{s:[xs[s],-1.03,0.84] for s in xs},0.05,1.5,"carry the top-layer edge up and over toward the head end","top layer foot part lifts and starts folding back over itself; duvet stays"),
         ("W4",{s:[xs[s],-0.86,0.84] for s in xs},0.05,1.5,"carry the top-layer edge forward over the bed","top layer folds back toward the head end; duvet's foot end becomes uncovered; duvet stays"),
         ("W5",{s:[xs[s],-0.79,0.73] for s in xs},0.25,1.2,"lay the folded top-layer edge down on top of the cover","folded top layer edge lies on the cover at about y=-0.8; duvet stays")]
    for name,tg,wr,du,it,ex in seq:
        t,qc=arm_targets(qc,tg,wr=wr,absolute=True)
        o=robot.move_joints(t,du,intent=it,expect=ex); report(o,name)
    H=HAND_JOINTS
    topen={}
    for s in ["left","right"]: topen.update(dict(zip(H[s]["thumb"],[1.77,-0.19,-0.37,0.19,0.16])))
    o=robot.move_joints(topen,0.8,intent="open thumbs to release the folded top layer",expect="top layer released and stays folded back")
    report(o,"released")
    ans=jev.ask(o,{"exposed":("noul","Is the duvet's foot end now uncovered by the cover's top layer, i.e. the top layer folded back so the duvet's foot edge is exposed?"),
                   "folded":("noul","Is the duvet cover's top layer folded back on itself near the foot end of the bed?")})
    print(ans)

