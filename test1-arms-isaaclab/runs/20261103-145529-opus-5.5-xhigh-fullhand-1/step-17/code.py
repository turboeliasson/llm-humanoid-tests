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
def fk(q,l): return np.array(kin.fk(q,l),dtype=np.float64)
def rotvec(Rm):
    Rm=np.array(Rm,dtype=np.float64)
    v=np.array([Rm[2,1]-Rm[1,2],Rm[0,2]-Rm[2,0],Rm[1,0]-Rm[0,1]])/2
    s=np.linalg.norm(v); c=(np.trace(Rm)-1)/2
    a=np.arctan2(s,c)
    if s<1e-9: return np.zeros(3)
    return v/s*a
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
        for k,j in enumerate(AJ):
            q[j]=float(np.clip(q[j]+np.clip(dq[k],-0.15,0.15), lim[j][0]+0.05, lim[j][1]-0.05))
    T=fk(q,"right_hand_C_MC")
    return q, np.linalg.norm(pdes-T[:3,3]), np.linalg.norm(rotvec(Rd@T[:3,:3].T))
c_rel=np.array([0.0947,0.0,-0.1189])
base_grasp = cube - c_rel
print("cube", np.round(cube,4), "base_grasp", np.round(base_grasp,4))
cands=[]
for roll0 in [q0["right_wrist_roll_joint"]-np.pi, 0.0, q0["right_wrist_roll_joint"]]:
    qs=dict(q0); qs["right_wrist_roll_joint"]=roll0
    qs,ep,er=ik_pose(qs, base_grasp, Rdes)
    marg=min(min(qs[j]-lim[j][0], lim[j][1]-qs[j]) for j in AJ)
    print("seed", round(roll0,2), "err mm", round(ep*1000,2), "rot", round(er,4), "margin", round(marg,3), {j.replace("right_","")[:12]:round(qs[j],3) for j in AJ})
    if er<0.01 and ep<0.002: cands.append((marg,qs))
cands.sort(key=lambda c:-c[0]); qg=cands[0][1]
sols={}
for name,dz in [("grasp",0.0),("pre",0.08),("lift2",0.02),("lift",0.13)]:
    qs,ep,er=ik_pose(qg, base_grasp+np.array([0,0,dz]), Rdes)
    sols[name]={j:qs[j] for j in AJ}
    marg=min(min(qs[j]-lim[j][0], lim[j][1]-qs[j]) for j in AJ)
    print(name, "err", round(ep*1000,2),"mm rot", round(er,4), "margin", round(marg,3), {j.replace("right_","")[:12]:round(qs[j],3) for j in AJ})
qa=dict(q0); qa.update(sols["grasp"])
print("elbow", np.round(kin.position(qa,"right_elbow_link",(0,0,0)),3), "shoulder", np.round(kin.position(qa,"right_shoulder_roll_link",(0,0,0)),3))
fin_open={"right_index_MCP_FE":0.0,"right_index_MCP_AA":0.1,"right_index_PIP":0.3,"right_index_DIP":0.15,"right_middle_MCP_FE":0.0,"right_middle_MCP_AA":0.03,"right_middle_PIP":0.3,"right_middle_DIP":0.15,"right_ring_MCP_FE":0.0,"right_ring_MCP_AA":-0.03,"right_ring_PIP":0.3,"right_ring_DIP":0.15,"right_pinky_CMC":0.1,"right_pinky_MCP_FE":0.0,"right_pinky_MCP_AA":-0.1,"right_pinky_PIP":0.3,"right_pinky_DIP":0.15}
fin_final=dict(fin_open)
for f in ["index","middle","ring","pinky"]: fin_final[f"right_{f}_MCP_FE"]=0.4; fin_final[f"right_{f}_PIP"]=0.8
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
    pts.append(kin.position(qfull,"right_hand_C_MC",PALM_CENTER)); pts.append(kin.position(qfull,"right_wrist_yaw_link",(0,0,0)))
    return np.array(pts)
def boxdist(pts): return np.linalg.norm(np.maximum(np.maximum(lo-pts,pts-hi),0),axis=1)
ok=True
for s in np.linspace(0,1,5):
    qq=dict(q0); qq.update(fin_open); qq.update(thumb_open)
    for j in AJ: qq[j]=sols["pre"][j]+(sols["grasp"][j]-sols["pre"][j])*s
    P=hand_points(qq); bd=boxdist(P).min(); print("descent s=%.2f min box dist %.4f min z %.4f"%(s, bd, P[:,2].min()))
    if bd<0.012: ok=False
for s in np.linspace(0,1,6):
    qq=dict(q0); qq.update(sols["grasp"])
    for j in fin_open: qq[j]=fin_open[j]+(fin_final[j]-fin_open[j])*s
    for j in TJ: qq[j]=thumb_open[j]+(thumb_final[j]-thumb_open[j])*s
    P=hand_points(qq)
    pads={f: (round(float(boxdist(np.array([kin.position(qq,f"right_{f}_DP",PAD_POINT[f])]))[0]),4), round(float(kin.position(qq,f"right_{f}_DP",PAD_POINT[f])[2]-1.035),4)) for f in FINGERS}
    print("close s=%.1f pads(dist,h) %s"%(s,pads))
mins=[]
for s in np.linspace(0,1,11):
    qq=dict(q0)
    for j in list(fin_open)+list(thumb_open): qq[j]=q0[j]+({**fin_open,**thumb_open}[j]-q0[j])*s
    for j in AJ: qq[j]=q0[j]+(sols["pre"][j]-q0[j])*s
    P=hand_points(qq); over=P[(P[:,0]>-0.23)]
    mins.append(round(float(over[:,2].min()) if len(over) else 9,3))
print("transit min z over table:", mins)
if min(mins)<1.09: ok=False
print("PLAN", json.dumps(sols))
print("checks ok:", ok, "time", round(time.time()-t0,1))
if ok:
    tg=dict(sols["pre"]); tg.update(fin_open); tg.update(thumb_open)
    r=robot.move_joints(tg, 3.0, intent="move the open right hand (palm down, fingers spread/open, thumb swung into opposition) to a pre-grasp pose 8 cm above the grasp pose over the orange cube",
                        expect="arm swings forward and the forearm rolls so the palm faces down; nothing touches the table or the cube; cube stays still")
    print("watchdog", r.get("watchdog"))
    o=robot.observe()
    print("cube now", o["perceived_objects"]["orange_cube"]["position"])
    T=kin.fk(o["joint_pos"],"right_hand_C_MC"); print("hand base", np.round(T[:3,3],4), "target", np.round(base_grasp+[0,0,0.08],4))
    print("touch", o["right_hand_touch_N"], "arm err", o["arm_tracking_error_max_rad"])
    print("pads", {k:np.round(v,3).tolist() for k,v in finger_pads(o).items()})
    pf=palm_frame(o); print("palm", {k:np.round(v,3).tolist() for k,v in pf.items()})

