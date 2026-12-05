from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

np.set_printoptions(precision=3, suppress=True)
obs = robot.observe()
q0=dict(obs["joint_pos"]); lm0=obs["perceived_objects"]["bedding_landmarks"]
def ik_ax(q0, link, offset, p_t, axes, joints, w_rot=0.3, iters=300, margin=0.15):
    q=dict(q0)
    def err(q):
        T=kin.fk(q,link); R=T[:3,:3]; p=R@np.array(offset)+T[:3,3]
        return np.concatenate([p_t-p]+[w_rot*(np.array(v)-R[:,i]) for i,v in axes.items()])
    for it in range(iters):
        e=err(q)
        if np.linalg.norm(e)<1e-4: break
        J=np.zeros((len(e),len(joints)))
        for i,j in enumerate(joints):
            qq=dict(q); qq[j]+=1e-4; J[:,i]=(err(qq)-e)/1e-4
        dq=-np.linalg.solve(J.T@J+3e-3*np.eye(len(joints)),J.T@e); dq=np.clip(dq,-0.2,0.2)
        for i,j in enumerate(joints):
            lo,hi=kin.limits[j]; q[j]=float(np.clip(q[j]+dq[i],lo+margin,hi-margin))
    T=kin.fk(q,link); R=T[:3,:3]; p=R@np.array(offset)+T[:3,3]
    return q, np.linalg.norm(p_t-p)
# --- finger search in hand frame (right hand; mirror joints for left) ---
s="right"; T0=kin.fk(q0,f"{s}_hand_C_MC"); Ri=T0[:3,:3].T; o0=T0[:3,3]
def loc(qq,f): return Ri@(kin.position(qq,f"{s}_{f}_DP",PAD_POINT[f])-o0)
fist={f"{s}_{f}_{j}":v for f in ["middle","ring","pinky"] for j,v in [("MCP_FE",1.3),("PIP",1.5),("DIP",1.0)]}
qf=dict(q0); qf.update(fist)
mrp_depth=max(max(Ri@(kin.position(qf,f"{s}_{f}_{l}",(o,0,0))-o0))[0] if False else (Ri@(kin.position(qf,f"{s}_{f}_{l}",(o,0,0))-o0))[0] for f in ["middle","ring","pinky"] for l in ["PP","MP","DP"] for o in (0,0.02))
print("fist depth along palm normal", round(mrp_depth,3))
cands=[]
for cfe in [1.2,1.5,1.8]:
  for caa in [-0.2,0.0,0.2]:
    for mfe in [-0.3,0.1,0.5,0.9]:
      for ip in [0.0,0.5,1.0]:
        qq=dict(qf); qq.update({f"{s}_thumb_CMC_FE":cfe,f"{s}_thumb_CMC_AA":caa,f"{s}_thumb_MCP_FE":mfe,f"{s}_thumb_IP":ip})
        tp=loc(qq,"thumb")
        for im in [0.4,0.8,1.2]:
          for pip in [0.2,0.6,1.0]:
            q2=dict(qq); q2.update({f"{s}_index_MCP_FE":im,f"{s}_index_PIP":pip,f"{s}_index_DIP":0.2})
            ipd=loc(q2,"index"); d=np.linalg.norm(tp-ipd); depth=min(tp[0],ipd[0])
            cands.append((d,depth,cfe,caa,mfe,ip,im,pip,tp,ipd))
good=[c for c in cands if c[1]>mrp_depth+0.015]
closed=min(good,key=lambda c:c[0])
print("closed", [round(v,2) if not isinstance(v,np.ndarray) else np.round(v,3) for v in closed])
same=[c for c in good if c[2:6]==closed[2:6]]
opn=min(same,key=lambda c:abs(c[0]-0.05))
print("open", [round(v,2) if not isinstance(v,np.ndarray) else np.round(v,3) for v in opn])
def fcfg(c):
    d={}
    for sd in ["left","right"]:
        d.update({f"{sd}_thumb_CMC_FE":c[2],f"{sd}_thumb_CMC_AA":c[3],f"{sd}_thumb_MCP_FE":c[4],f"{sd}_thumb_IP":c[5],f"{sd}_index_MCP_FE":c[6],f"{sd}_index_PIP":c[7],f"{sd}_index_DIP":0.2})
        d.update({f"{sd}_{f}_{j}":v for f in ["middle","ring","pinky"] for j,v in [("MCP_FE",1.3),("PIP",1.5),("DIP",1.0)]})
    return d
F_open=fcfg(opn); F_closed=fcfg(closed)
depth=float(min(opn[8][0],opn[9][0]))
print("pinch depth", round(depth,3))
keys=["cover_opening_top_1","cover_opening_top_3","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_opening_bottom_1","cover_corner_head_xneg"]
def rep(o,tag):
    lm=o["perceived_objects"]["bedding_landmarks"]; wd=o.get("watchdog",{})
    print(tag,"stopped",wd.get("stopped"), {k[:22]:np.round(np.array(lm[k])-np.array(lm0[k]),3) for k in keys})
    return wd.get("stopped")
# M0 fist + M1 lift
fistall={f"{sd}_{f}_{j}":v for sd in ["left","right"] for f in ["middle","ring","pinky"] for j,v in [("MCP_FE",1.3),("PIP",1.5),("DIP",1.0)]}
o=robot.move_joints(fistall,1.0,intent="curl middle/ring/pinky into a fist to slip them out from under the cover's top layer",expect="fingers curl; the cover's top layer may drop slightly; nothing is dragged")
stop=rep(o,"M0")
qc=dict(o["joint_pos"]); tgt={}
for sd in ["left","right"]:
    p=kin.position(qc,f"{sd}_hand_C_MC",PALM_CENTER)+np.array([0,-0.05,0.10])
    qs,e=ik_ax(qc,f"{sd}_hand_C_MC",PALM_CENTER,p,{},ARM_JOINTS[sd]); print(sd,"lift err",round(e,3))
    for j in ARM_JOINTS[sd]: tgt[j]=qs[j]; qc[j]=qs[j]
if not stop:
    o=robot.move_joints(tgt,1.5,intent="lift both hands up and slightly back, clear of the bedding",expect="hands rise; cloth stays")
    stop=rep(o,"M1")
X={"right":0.45,"left":0.0}; Y=-1.28
def palm_tgt(z, qstart):
    tg={}; qq=dict(qstart)
    for sd in ["left","right"]:
        qs,e=ik_ax(qq,f"{sd}_hand_C_MC",PALM_CENTER,np.array([X[sd],Y,z]),{0:(0,0,-1),2:(0,1,0)},ARM_JOINTS[sd])
        print(sd,"palm z",z,"err",round(e,3))
        for j in ARM_JOINTS[sd]: tg[j]=qs[j]; qq[j]=qs[j]
    return tg,qq
if not stop:
    t2,qa=palm_tgt(0.82, dict(o["joint_pos"])); t2.update(F_open)
    o=robot.move_joints(t2,2.5,intent="turn both hands palm-down with an open thumb-index pinch, above the duvet's foot part that sticks out of the cover in front of the robot",expect="hands reorient in the air above the bedding; no cloth moves")
    stop=rep(o,"M2")
if not stop:
    t3,qb=palm_tgt(0.585+depth, qa)
    o=robot.move_joints(t3,1.5,intent="lower the open pinches until the fingertips touch the exposed duvet surface",expect="fingertips reach the duvet; the cloth is pressed slightly but does not slide")
    stop=rep(o,"M3")
print("lag", o["right_finger_lag_rad"])
q=o["joint_pos"]
for sd in ["left","right"]:
    print(sd,"thumb pad",kin.position(q,f"{sd}_thumb_DP",PAD_POINT["thumb"]),"index pad",kin.position(q,f"{sd}_index_DP",PAD_POINT["index"]))
print("F_closed", {k:round(v,2) for k,v in F_closed.items() if k.startswith("right") and ('thumb' in k or 'index' in k)})

