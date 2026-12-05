from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import time, json
t0=time.time()
obs = robot.observe()
q0 = dict(obs["joint_pos"]); lim=kin.limits
cube = np.array(obs["perceived_objects"]["orange_cube"]["position"])
AJ = ARM_JOINTS["right"]; TJ=HAND_JOINTS["right"]["thumb"]
ph=np.radians(20)
Rdes = np.column_stack([[-np.sin(ph),0,-np.cos(ph)],[0,1,0],[np.cos(ph),0,-np.sin(ph)]])
def rotvec(Rm):
    c=np.clip((np.trace(Rm)-1)/2,-1,1); a=np.arccos(c)
    if a<1e-6: return np.zeros(3)
    if a>np.pi-1e-3:
        w=np.sqrt(np.maximum((np.diag(Rm)+1)/2,0)); return w*a
    w=np.array([Rm[2,1]-Rm[1,2],Rm[0,2]-Rm[2,0],Rm[1,0]-Rm[0,1]])/(2*np.sin(a)); return w*a
nat = {"right_wrist_pitch_joint":0.0,"right_wrist_yaw_joint":0.0,"right_shoulder_yaw_joint":0.0,"right_shoulder_roll_joint":-0.2}
def ik_pose(qi, pdes, Rd, iters=400):
    q=dict(qi)
    for it in range(iters):
        T=kin.fk(q,"right_hand_C_MC"); ep=pdes-T[:3,3]; er=rotvec(Rd@T[:3,:3].T)
        e=np.concatenate([ep,0.3*er])
        if np.linalg.norm(ep)<2e-4 and np.linalg.norm(er)<2e-3: break
        J=np.zeros((6,7))
        for k,j in enumerate(AJ):
            qq=dict(q); qq[j]+=1e-4; T2=kin.fk(qq,"right_hand_C_MC")
            J[:3,k]=(T2[:3,3]-T[:3,3])/1e-4; J[3:,k]=0.3*rotvec(T2[:3,:3]@T[:3,:3].T)/1e-4
        Jp=J.T@np.linalg.inv(J@J.T+1e-4*np.eye(6))
        dq=Jp@e
        # null-space pull toward natural posture
        z=np.array([ (nat[j]-q[j])*0.1 if j in nat else 0.0 for j in AJ])
        dq += (np.eye(7)-Jp@J)@z
        for k,j in enumerate(AJ):
            q[j]=float(np.clip(q[j]+np.clip(dq[k],-0.15,0.15), lim[j][0]+0.05, lim[j][1]-0.05))
    T=kin.fk(q,"right_hand_C_MC")
    return q, np.linalg.norm(pdes-T[:3,3]), np.linalg.norm(rotvec(Rd@T[:3,:3].T))
c_rel=np.array([0.0947,0.0,-0.1189])
base_grasp = cube - c_rel
print("cube", np.round(cube,4), "base_grasp", np.round(base_grasp,4))
best=None
for roll0 in [q0["right_wrist_roll_joint"]-np.pi, 0.0, q0["right_wrist_roll_joint"]]:
    qs=dict(q0); qs["right_wrist_roll_joint"]=roll0; qs["right_wrist_yaw_joint"]=0.0
    qs,ep,er=ik_pose(qs, base_grasp, Rdes)
    marg=min(min(qs[j]-lim[j][0], lim[j][1]-qs[j]) for j in AJ)
    print("seed roll", round(roll0,2), "err mm", round(ep*1000,2), "rot", round(er,4), "min margin", round(marg,3), {j.replace("right_","")[:12]:round(qs[j],3) for j in AJ})
    if er<0.01 and ep<0.002 and (best is None or marg>best[1]): best=(qs,marg)
qg=best[0]
sols={}
for name,dz in [("grasp",0.0),("pre",0.08),("lift2",0.02),("lift",0.13)]:
    qs,ep,er=ik_pose(qg, base_grasp+np.array([0,0,dz]), Rdes)
    sols[name]={j:qs[j] for j in AJ}
    marg=min(min(qs[j]-lim[j][0], lim[j][1]-qs[j]) for j in AJ)
    print(name, "err", round(ep*1000,2),"mm rot", round(er,4), "margin", round(marg,3), {j.replace("right_","")[:12]:round(qs[j],3) for j in AJ})
el = kin.position(dict(q0,**sols["grasp"]),"right_elbow_link",(0,0,0)); sh=kin.position(q0,"right_shoulder_pitch_link",(0,0,0))
print("elbow at grasp", np.round(el,3), "shoulder", np.round(sh,3))
fin_open={"right_index_MCP_FE":0.0,"right_index_MCP_AA":0.1,"right_index_PIP":0.3,"right_index_DIP":0.15,"right_middle_MCP_FE":0.0,"right_middle_MCP_AA":0.03,"right_middle_PIP":0.3,"right_middle_DIP":0.15,"right_ring_MCP_FE":0.0,"right_ring_MCP_AA":-0.03,"right_ring_PIP":0.3,"right_ring_DIP":0.15,"right_pinky_CMC":0.1,"right_pinky_MCP_FE":0.0,"right_pinky_MCP_AA":-0.1,"right_pinky_PIP":0.3,"right_pinky_DIP":0.15}
fin_final={k:v for k,v in fin_open.items()}
for f in ["index","middle","ring","pinky"]:
    fin_final[f"right_{f}_MCP_FE"]=0.4; fin_final[f"right_{f}_PIP"]=0.8
thumb_open={'right_thumb_CMC_FE': 1.629, 'right_thumb_CMC_AA': -0.199, 'right_thumb_MCP_FE': -0.119, 'right_thumb_MCP_AA': -0.199, 'right_thumb_IP': 1.23}
thumb_final={'right_thumb_CMC_FE':1.77,'right_thumb_CMC_AA':0.15,'right_thumb_MCP_FE':-0.37,'right_thumb_MCP_AA':-0.15,'right_thumb_IP':0.25}
lo=cube-0.025; hi=cube+0.025
def hand_points(qfull):
    pts=[]
    for f in ["index","middle","ring","pinky"]:
        for ln in ["PP","MP","DP"]: pts.append(kin.position(qfull,f"right_{f}_{ln}",(0,0,0)))
        pts.append(kin.position(qfull,f"right_{f}_DP",PAD_POINT[f])); pts.append(kin.position(qfull,f"right_{f}_DP",(0.022,0,0)))
    for ln in ["PP","DP"]: pts.append(kin.position(qfull,f"right_thumb_{ln}",(0,0,0)))
    pts.append(kin.position(qfull,"right_thumb_DP",PAD_POINT["thumb"])); pts.append(kin.position(qfull,"right_thumb_DP",(0.026,0,0)))
    pts.append(kin.position(qfull,"right_hand_C_MC",PALM_CENTER))
    return np.array(pts)
def boxdist(pts):
    d=np.maximum(np.maximum(lo-pts,pts-hi),0); return np.linalg.norm(d,axis=1)
for s in np.linspace(0,1,5):
    qq=dict(q0); qq.update(fin_open); qq.update(thumb_open)
    for j in AJ: qq[j]=sols["pre"][j]+(sols["grasp"][j]-sols["pre"][j])*s
    P=hand_points(qq); print("descent s=%.2f min box dist %.4f min z %.4f"%(s, boxdist(P).min(), P[:,2].min()))
for s in np.linspace(0,1,6):
    qq=dict(q0); qq.update(sols["grasp"])
    for j in fin_open: qq[j]=fin_open[j]+(fin_final[j]-fin_open[j])*s
    for j in TJ: qq[j]=thumb_open[j]+(thumb_final[j]-thumb_open[j])*s
    P=hand_points(qq)
    pads={f: (round(float(boxdist(np.array([kin.position(qq,f"right_{f}_DP",PAD_POINT[f])]))[0]),4), round(float(kin.position(qq,f"right_{f}_DP",PAD_POINT[f])[2]-1.035),4)) for f in FINGERS}
    print("close s=%.1f min dist %.4f pads %s"%(s,boxdist(P[:-1]).min(),pads))
# path from current to pre: check table clearance
mins=[]
for s in np.linspace(0,1,11):
    qq=dict(q0); qq.update({j:q0[j]+(fin_open.get(j,thumb_open.get(j,q0[j]))-q0[j])*s for j in list(fin_open)+list(thumb_open)})
    for j in AJ: qq[j]=q0[j]+(sols["pre"][j]-q0[j])*s
    P=hand_points(qq); over=P[(P[:,0]>-0.22)]
    mins.append(round(float(over[:,2].min()) if len(over) else 9,3))
print("transit min z over table per s:", mins)
print("PLAN", json.dumps({"sols":sols}))
print("time", round(time.time()-t0,1))

