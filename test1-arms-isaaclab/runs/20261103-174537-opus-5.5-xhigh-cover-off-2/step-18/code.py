from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
def clipm(n,v):
    lo,hi = kin.limits[n]; lo2,hi2 = lo+0.15, hi-0.15
    if lo2>hi2: return (lo+hi)/2
    return float(np.clip(v,lo2,hi2))
def hand_posture(side, thumb):
    H = HAND_JOINTS[side]; t={}
    t.update(dict(zip(H["index"],[0.95,0.19,0.55,0.15])))
    t.update(dict(zip(H["middle"],[0.45,0.19,1.38,1.24])))
    t.update(dict(zip(H["ring"],[0.1,0.19,1.59,1.24])))
    t.update(dict(zip(H["pinky"],[0.13,0.1,0.19,1.59,1.24])))
    t.update(dict(zip(H["thumb"],thumb)))
    return {k:clipm(k,v) for k,v in t.items()}
OPEN=[1.77,-0.19,-0.37,0.19,0.16]; CLOSED=[1.471,0.0,-0.104,-0.066,0.632]
def pose(q, side):
    T = kin.fk(q, f"{side}_index_DP"); p = T[:3,:3]@np.array(PAD_POINT["index"])+T[:3,3]
    return p, kin.fk(q, f"{side}_hand_C_MC")[:3,:3]
def ik(q, side, target, Rd, wr=0.25, iters=200):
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
# reference pinch orientation from the first (successful) approach
W2={'left_shoulder_pitch_joint': 0.1992, 'left_shoulder_roll_joint': -0.2354, 'left_shoulder_yaw_joint': 0.4281, 'left_elbow_joint': 0.0985, 'left_wrist_roll_joint': -1.1016, 'left_wrist_pitch_joint': 0.2741, 'left_wrist_yaw_joint': 0.1355,
    'right_shoulder_pitch_joint': 0.2404, 'right_shoulder_roll_joint': -0.1323, 'right_shoulder_yaw_joint': -0.0216, 'right_elbow_joint': 0.1817, 'right_wrist_roll_joint': 1.4762, 'right_wrist_pitch_joint': -0.0233, 'right_wrist_yaw_joint': -0.1791}
qr=dict(q0); qr.update(W2); qr["waist_pitch_joint"]=0.37
Rref={s: kin.fk(qr,f"{s}_hand_C_MC")[:3,:3] for s in ["left","right"]}
def lm(o): return {k:np.array(v) for k,v in o["perceived_objects"]["bedding_landmarks"].items()}
L0=lm(obs)
def interp(a,b,x): 
    a=np.array(L0[a]); b=np.array(L0[b]); return a+(b-a)*x
xs={"left":-0.03,"right":0.50}
bot={"left":interp("cover_opening_bottom_1","cover_opening_bottom_2",(-0.03+0.114)/(0.121+0.114)),
     "right":interp("cover_opening_bottom_3","cover_opening_bottom_4",(0.50-0.37)/(0.613-0.37))}
print("bottom edge est",{s:np.round(v,3) for s,v in bot.items()})
waist=dict(waist_pitch_joint=0.3,waist_yaw_joint=0.0,waist_roll_joint=0.0)
qc=dict(q0); qc.update(waist)
plans={}
for name,dy,dz in [("pre",-0.09,0.025),("in",0.05,0.025)]:
    t=dict(waist)
    for s in ["left","right"]:
        tg=np.array([xs[s], bot[s][1]+dy, bot[s][2]+dz])
        qc,ep,er=ik(qc,s,tg,Rref[s]); print(name,s,np.round(tg,3),"err %.3f %.3f"%(ep,er))
        t.update({j:qc[j] for j in ARM_JOINTS[s]})
    plans[name]=t
def report(o,tag):
    Lc=lm(o); print("==",tag,"t",o["sim_time"],"waist",round(o["joint_pos"]["waist_pitch_joint"],3))
    for k in ["cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_2","cover_opening_bottom_3","cover_opening_bottom_4","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_corner_foot_xneg","cover_corner_foot_xpos"]:
        print("  ",k,np.round(Lc[k],3),"d",np.round(Lc[k]-L0[k],3))
    for s in ["left","right"]: print("  ",s,"idx body",np.round(o["bodies"][f"{s}_index_DP"],3),"kin pad",np.round(pose(o["joint_pos"],s)[0],3),"thumb body",np.round(o["bodies"][f"{s}_thumb_DP"],3))
    print("  lag",o["right_finger_lag_rad"])
t=dict(plans["pre"]); 
for s in ["left","right"]: t.update(hand_posture(s,OPEN))
o=robot.move_joints(t,2.0,intent="bring open pinch hands just in front of the gaping foot opening, index just above the bottom layer edge",expect="little or no cloth contact; bedding stays")
report(o,"pre")
o=robot.move_joints(plans["in"],1.5,intent="slide index fingers into the opening just above the bottom layer, under the duvet's foot edge",expect="index slides between bottom layer and duvet; the duvet's foot edge comes between thumb and index; cover layers stay")
report(o,"in")
t={}
for s in ["left","right"]: t.update(hand_posture(s,CLOSED))
o=robot.move_joints(t,1.0,intent="close thumbs to pinch the duvet's foot edge",expect="duvet edge squeezed between thumb and index; bottom and top layers not pinched")
report(o,"closed")
qc=dict(o["joint_pos"]); t={}
for s in ["left","right"]:
    p,_=pose(qc,s); qc,ep,er=ik(qc,s,p+np.array([0,-0.02,0.07]),Rref[s]); t.update({j:qc[j] for j in ARM_JOINTS[s]})
o=robot.move_joints(t,1.0,intent="lift the pinched duvet edge 7 cm to check what is held",expect="duvet foot corners rise; cover bottom layer edge stays down")
report(o,"lift")

