from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import time
t0=time.time()
obs = robot.observe()
q0 = dict(obs["joint_pos"]); lim=kin.limits
cube = np.array(obs["perceived_objects"]["orange_cube"]["position"])
AJ = ARM_JOINTS["right"]; TJ=HAND_JOINTS["right"]["thumb"]
ph=np.radians(20)
Rdes = np.column_stack([[-np.sin(ph),0,-np.cos(ph)],[0,1,0],[np.cos(ph),0,-np.sin(ph)]])
def rotvec(Rm):
    c=(np.trace(Rm)-1)/2; c=np.clip(c,-1,1); a=np.arccos(c)
    if a<1e-6: return np.zeros(3)
    w=np.array([Rm[2,1]-Rm[1,2],Rm[0,2]-Rm[2,0],Rm[1,0]-Rm[0,1]])/(2*np.sin(a)); return w*a
def ik_pose(qi, pdes, Rd, iters=300):
    q=dict(qi)
    for it in range(iters):
        T=kin.fk(q,"right_hand_C_MC"); ep=pdes-T[:3,3]; er=rotvec(Rd@T[:3,:3].T)
        e=np.concatenate([ep,0.3*er])
        if np.linalg.norm(ep)<2e-4 and np.linalg.norm(er)<2e-3: break
        J=np.zeros((6,7))
        for k,j in enumerate(AJ):
            qq=dict(q); qq[j]+=1e-4; T2=kin.fk(qq,"right_hand_C_MC")
            J[:3,k]=(T2[:3,3]-T[:3,3])/1e-4; J[3:,k]=0.3*rotvec(T2[:3,:3]@T[:3,:3].T)/1e-4
        dq=J.T@np.linalg.solve(J@J.T+1e-4*np.eye(6),e)
        for k,j in enumerate(AJ):
            q[j]=float(np.clip(q[j]+np.clip(dq[k],-0.2,0.2), lim[j][0]+0.05, lim[j][1]-0.05))
    T=kin.fk(q,"right_hand_C_MC")
    return q, np.linalg.norm(pdes-T[:3,3]), np.linalg.norm(rotvec(Rd@T[:3,:3].T))
# hand configs
thumb_final = dict(zip(TJ,[1.77,0.15,-0.37,-0.15,0.25]))
fin_final = {}
for f,aa in [("index",0.1),("middle",0.03),("ring",-0.03),("pinky",-0.1)]:
    js=HAND_JOINTS["right"][f]
    if f=="pinky": fin_final[js[0]]=0.1; js=js[1:]
    fin_final.update({js[0]:0.4, js[1]:aa, js[2]:0.8, js[3]:0.15})
fin_open = dict(fin_final)
for f in ["index","middle","ring","pinky"]:
    js=HAND_JOINTS["right"][f]; 
    if f=="pinky": js=js[1:]
    fin_open[js[0]]=0.0; fin_open[js[2]]=0.3; fin_open[js[3]]=0.15
# relative geometry using the current arm (only hand-frame matters) -> compute pads in desired orientation frame
T0=kin.fk(q0,"right_hand_C_MC"); R0=T0[:3,:3]; p0=T0[:3,3]
def rel(qh, link, off):
    qq=dict(q0); qq.update(qh); Tl=kin.fk(qq,link)
    ph_=R0.T@(Tl[:3,:3]@np.array(off)+Tl[:3,3]-p0); return Rdes@ph_, Rdes@(R0.T@Tl[:3,:3][:,1])
tp,tn = rel(thumb_final,"right_thumb_DP",PAD_POINT["thumb"])
mp,mn = rel(fin_final,"right_middle_DP",PAD_POINT["middle"])
print("thumb pad rel", np.round(tp,4), "n", np.round(tn,2), "| mid pad rel", np.round(mp,4), "n", np.round(mn,2))
c_rel = np.array([(tp[0]+mp[0])/2, 0.0, (tp[2]+mp[2])/2])
print("sep", round(mp[0]-tp[0],4), "c_rel", np.round(c_rel,4))
# thumb retract via jacobian: move pad -0.025 fwd, +0.008 up
def tpad_of(v):
    return rel(dict(zip(TJ,v)),"right_thumb_DP",PAD_POINT["thumb"])[0]
v=np.array([thumb_final[j] for j in TJ]); target=tpad_of(v)+np.array([-0.025,0,0.008])
for it in range(30):
    cur=tpad_of(v); e=target-cur
    if np.linalg.norm(e)<5e-4: break
    J=np.zeros((3,5))
    for k in range(5):
        vv=v.copy(); vv[k]+=1e-3; J[:,k]=(tpad_of(vv)-cur)/1e-3
    dv=J.T@np.linalg.solve(J@J.T+1e-4*np.eye(3),e)
    v=np.clip(v+np.clip(dv,-0.1,0.1),[lim[j][0]+0.15 for j in TJ],[lim[j][1]-0.15 for j in TJ])
thumb_open=dict(zip(TJ,[float(x) for x in v]))
print("thumb_open", {k:round(x,3) for k,x in thumb_open.items()}, "pad", np.round(tpad_of(v),4))
base_grasp = cube - c_rel
print("base_grasp", np.round(base_grasp,4))
sols={}
qs=dict(q0)
for name,dz in [("pre",0.08),("grasp",0.0),("lift2",0.02),("lift",0.13)]:
    qs,ep,er=ik_pose(qs, base_grasp+np.array([0,0,dz]), Rdes)
    sols[name]={j:qs[j] for j in AJ}
    print(name, "err", round(ep*1000,2),"mm", round(er,4), {j.replace("right_","")[:14]:round(qs[j],3) for j in AJ})
    for j in AJ:
        if qs[j]<lim[j][0]+0.15 or qs[j]>lim[j][1]-0.15: print("   LIMIT WARN", j, qs[j], lim[j])
# collision check: open hand at grasp pose and along descent
lo=cube-0.025; hi=cube+0.025
def hand_points(qfull):
    pts=[]
    for f in ["index","middle","ring","pinky"]:
        for ln in ["PP","MP","DP"]:
            pts.append(kin.position(qfull,f"right_{f}_{ln}",(0,0,0)))
        pts.append(kin.position(qfull,f"right_{f}_DP",PAD_POINT[f])); pts.append(kin.position(qfull,f"right_{f}_DP",(0.022,0,0)))
    for ln in ["PP","DP"]: pts.append(kin.position(qfull,f"right_thumb_{ln}",(0,0,0)))
    pts.append(kin.position(qfull,"right_thumb_DP",PAD_POINT["thumb"])); pts.append(kin.position(qfull,"right_thumb_DP",(0.026,0,0)))
    return np.array(pts)
def boxdist(pts):
    d=np.maximum(np.maximum(lo-pts,pts-hi),0); return np.linalg.norm(d,axis=1)
for s in np.linspace(0,1,6):
    qq=dict(q0); qq.update(fin_open); qq.update(thumb_open)
    for j in AJ: qq[j]=sols["pre"][j]+(sols["grasp"][j]-sols["pre"][j])*s
    P=hand_points(qq)
    print("descent s=%.1f min box dist %.4f min z %.4f"%(s, boxdist(P).min(), P[:,2].min()))
# closing path check
for s in np.linspace(0,1,6):
    qq=dict(q0); 
    for j in AJ: qq[j]=sols["grasp"][j]
    for j in fin_open: qq[j]=fin_open[j]+(fin_final[j]-fin_open[j])*s
    for j in TJ: qq[j]=thumb_open[j]+(thumb_final[j]-thumb_open[j])*s
    P=hand_points(qq); d=boxdist(P)
    pads={f: (round(boxdist(np.array([kin.position(qq,f"right_{f}_DP",PAD_POINT[f])]))[0],4), round(kin.position(qq,f"right_{f}_DP",PAD_POINT[f])[2]-1.035,4)) for f in FINGERS}
    print("close s=%.1f min dist %.4f pads(dist, height above table) %s"%(s,d.min(),pads))
import json
print("PLAN", json.dumps({"sols":sols,"fin_open":fin_open,"fin_final":fin_final,"thumb_open":thumb_open,"thumb_final":thumb_final,"c_rel":c_rel.tolist()}))
print("time", round(time.time()-t0,1))

